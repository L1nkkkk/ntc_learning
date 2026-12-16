"""Little-endian BC7 UNORM. Fixed headers and P bits, trainable endpoint and index codes."""
from functools import lru_cache

import ispc_texcomp as bc
import numpy as np
import texture2ddecoder
import torch

# D3D BC7 mode reference. Subsets, partition bits, RGB bits, alpha bits,
# number of fixed P bits, primary index bits, secondary index bits.
LAYOUT = ((3,4,4,0,6,3,0), (2,6,6,0,2,3,0), (3,6,5,0,0,2,0), (2,6,7,0,4,2,0),
          (1,0,5,6,0,2,3), (1,0,7,8,0,2,2), (1,0,7,7,2,4,0), (2,6,5,5,4,2,0))
WEIGHTS = {2:[0,21,43,64], 3:[0,9,18,27,37,46,55,64],
           4:[0,4,9,13,17,21,26,30,34,38,43,47,51,55,60,64]}
PROFILES = ('fast', 'rotate', 'basic', 'slow')


def encode(pixels, profile):
    if profile not in PROFILES or pixels.dtype != np.uint8 or pixels.shape != (len(pixels),len(pixels),4):
        raise ValueError('Expected square RGBA8 and known BC7 profile')
    preset = 'alpha_' + ('fast' if profile=='rotate' else profile)
    settings = bc.BC7EncSettings.from_profile(preset)
    if preset=='alpha_fast' and settings.mode45_channel0!=3:
        raise ValueError('Expected ISPC alpha_fast to start its mode 4/5 search at channel 3')
    if profile=='rotate':
        settings.mode45_channel0 = 0
    n = -len(pixels)%4
    pad = np.pad(pixels, ((0,n),(0,n),(0,0)), mode='edge')
    return bc.compress_blocks_bc7(bc.RGBASurface(pad.tobytes(),len(pad),len(pad)), settings)


def decode(blob, side):
    if len(blob) != 16*((side+3)//4)**2:
        raise ValueError('Invalid BC7 byte count')
    buf = texture2ddecoder.decode_bc7(blob,side,side)
    return np.frombuffer(buf,np.uint8).reshape(side,side,4)[:,:,[2,1,0,3]].copy()


def bits_of(blob):
    return np.unpackbits(np.frombuffer(blob,np.uint8).reshape(-1,16),axis=1,bitorder='little')


def modes(bits):
    if not bits[:,:8].any(1).all():
        raise ValueError('Reserved BC7 prefix')
    return bits[:,:8].argmax(1)


def layout(mode):
    subsets,part,rgb,alpha,p,first,second = LAYOUT[mode]
    start = mode+1+part+(3 if mode==4 else 2 if mode==5 else 0)
    widths = np.repeat([rgb]*3+([alpha] if alpha else []), 2*subsets)
    index = start+sum(widths)+p
    return start,widths,index


@lru_cache(maxsize=None)
def partition_table(mode):
    """Read the fixed partition and anchor tables with synthetic BC7 probes.

    A white endpoint pair marks one subset. A black/white pair with every index
    bit set produces white except at anchors (implicit zero high bit).
    No source texture or optimization target is used to infer the layout.
    """
    subsets,part,rgb,_,_,_,_ = LAYOUT[mode]
    if subsets == 1:
        return np.zeros((1,16),int), np.arange(16)[None,:]==0
    start,_,index = layout(mode)
    ids, anchors = [], []
    for label in range(1<<part):
        prefix = (1<<mode) | (label<<(mode+1))

        def probe(value):
            return decode(int(value).to_bytes(16,'little'),4)[:,:,0].reshape(-1)

        masks = np.stack([probe(prefix | (((1<<(2*rgb))-1)<<(start+2*s*rgb)))>128
                          for s in range(subsets)])
        black_white = sum(((1<<rgb)-1)<<(start+(2*s+1)*rgb) for s in range(subsets))
        anchor = probe(prefix | black_white | ((1<<128)-(1<<int(index)))) < 128
        if not (np.all(masks.sum(0)==1) and np.all((masks & anchor).sum(1)==1)):
            raise ValueError('Invalid BC7 partition table')
        ids.append(masks.argmax(0))
        anchors.append(anchor)
    return np.stack(ids),np.stack(anchors)


def read(bits, offset, width):
    return bits[:,offset:offset+width] @ (1<<np.arange(width))


def signatures(blob):
    """Per-block structural signatures for audit. Include P bits with endpoints."""
    bits = bits_of(blob)
    mode = modes(bits)
    header, endpoints, indices = (np.zeros_like(bits) for _ in range(3))
    rotation = np.full(len(mode),-1)
    for m in np.unique(mode):
        active = mode==m
        start,_,index = layout(int(m))
        header[active,:start] = bits[active,:start]
        endpoints[active,start:index] = bits[active,start:index]
        indices[active,index:] = bits[active,index:]
        if m in (4,5):
            rotation[active] = read(bits[active],int(m)+1,2)
    return (mode, rotation, *(np.packbits(x,axis=1) for x in (header,endpoints,indices)))


def fields(bits, mode, blocks, base):
    """Create a gather map from output texel/channel to two endpoints and one index."""
    subset_count,part,_,alpha,p,first,second = LAYOUT[mode]
    start,ep_width,index = layout(mode)
    n, ne = len(bits), 2*subset_count
    groups, anchor = partition_table(mode)
    labels = read(bits, mode+1, part)
    subset = groups[labels]
    anchor = anchor[labels]
    widths = [np.broadcast_to(ep_width,(n,len(ep_width))), first-anchor]
    if second:
        widths.append(second-anchor)
    widths = np.concatenate(widths,1)
    positions = start+widths.cumsum(1)-widths
    positions[:,len(ep_width):] += p
    if not np.all(positions[:,-1]+widths[:,-1]==128):
        raise ValueError('BC7 field width mismatch')
    # A slot is one trainable code. Look up its exact decoded integer, with a
    # separate linear surrogate slope used only for backpropagation.
    pbits = bits[:,index-p:index]
    if p == subset_count:
        pbits = pbits.repeat(2,axis=1)
    low = np.zeros_like(widths)
    if p:
        low[:,:len(ep_width)] = np.tile(pbits,(1,3+int(bool(alpha))))
    kind = np.zeros_like(widths)
    kind[:,:len(ep_width)] = ep_width+int(bool(p))
    kind[:,len(ep_width):len(ep_width)+16] = -first
    if second:
        kind[:,-16:] = -second
    row = np.arange(n)[:,None,None]*widths.shape[1] + base
    ch = np.tile(np.arange(4),(n,1))
    if second:
        rotate = (read(bits,mode+1,2)-1)%4
        ch[:,3] = rotate
        ch[np.arange(n),rotate] = 3
    ch = ch[:,None,:]
    ep = row+(ch % (3+int(bool(alpha))))*ne+subset[:,:,None]*2
    ix = row+len(ep_width)+np.arange(16)[None,:,None] + np.zeros_like(ch)
    if second:
        selector = bits[:,7,None,None] if mode==4 else 0
        ix += 16*((ch==3) ^ (selector==1))
    opaque = np.broadcast_to((ch==3) & (not alpha), ep.shape)
    pixel_map = np.stack((ep,ep+1,ix,opaque),-1)
    return (positions+blocks[:,None]*128,widths,kind,low),pixel_map


class Codes(torch.nn.Module):
    """One physical mip level. All eight modes, rotations, selectors and anchor limits."""
    def __init__(self, blob, device):
        super().__init__()
        self.bits = bits = bits_of(blob)
        mode = modes(bits)
        self.side = int(len(bits)**.5)*4
        if (self.side//4)**2 != len(bits):
            raise ValueError('Non-square block grid')
        maps = np.empty((len(bits),16,4,4),np.int64)
        parts, base = [], 0
        for m in np.unique(mode):
            blocks = np.flatnonzero(mode==m)
            part, maps[blocks] = fields(bits[blocks], int(m), blocks, base)
            parts.append(part)
            base += part[0].size
        loc,width,kind,low = [np.concatenate([a.ravel() for a in arrays]) for arrays in zip(*parts)]
        self.write = []
        initial = np.zeros(base,np.int64)
        for i in range(8):
            k = np.flatnonzero(width>i)
            offsets = loc[k]+i
            self.write.append((offsets,k))
            initial[k] |= bits.ravel()[offsets].astype(np.int64)<<i

        def tensor(a, dtype=torch.float32):
            return torch.as_tensor(a,dtype=dtype,device=device)

        self.codes = torch.nn.Parameter(tensor(initial))
        self.limit = tensor((1<<width)-1)
        self.lookup = tensor(maps[...,:3],torch.long)
        self.opaque = tensor(maps[...,3],torch.bool)
        # Lookup key 0..2 for indices, 3..7 for expanded endpoint precision.
        indexed = kind<0
        keys = np.where(indexed,-kind-2,kind-1)
        self.offset = tensor(keys*256,torch.long)
        self.slope = tensor(np.where(indexed,64/((1<<np.maximum(-kind,1))-1),1<<(8-width)))
        lut = np.zeros((8,256),np.int64)
        for prec,w in WEIGHTS.items():
            lut[prec-2,:len(w)] = w
        # Stored width for each endpoint is either precision or precision - 1.
        # Shift P bits into the low position before endpoint replication.
        self.factor = tensor(np.where(kind>width,2,1),torch.long)
        self.low = tensor(low,torch.long)
        for precision in range(4,9):
            x = np.arange(256)<<(8-precision)
            lut[precision-1] = x | (x>>precision)
        self.lut = tensor(lut.ravel())

    @torch.no_grad()
    def project(self):
        self.codes.copy_(self.codes.clamp_min(0).minimum(self.limit))

    def forward(self):
        q = self.codes.detach().round().long()
        exact = self.lut[self.offset + q*self.factor + self.low]
        values = exact+(self.codes-self.codes.detach())*self.slope
        a,b,w = values[self.lookup].unbind(-1)
        y = (a*(64-w)+b*w)/64
        pixels = ((y.detach()+.5).floor()+(y-y.detach())).masked_fill(self.opaque,255)
        n = self.side//4
        return pixels.reshape(n,n,4,4,4).transpose(1,2).reshape(self.side,self.side,4)

    @torch.no_grad()
    def pack(self):
        if not torch.isfinite(self.codes).all() or (self.codes<0).any() or (self.codes>self.limit).any():
            raise ValueError('BC7 code outside field')
        codes = self.codes.round().long().cpu().numpy()
        out = self.bits.ravel().copy()
        for i,(offsets,k) in enumerate(self.write):
            out[offsets] = (codes[k]>>i)&1
        blob = np.packbits(out,bitorder='little').tobytes()
        if not np.array_equal(self().cpu().numpy(),decode(blob,self.side)):
            raise ValueError('BC7 STE forward differs from independent bitstream decoder')
        return blob
