"""Only EXP-016 joint B0/shared and G2/rank2. Never retrain a missing reference."""
from hashlib import sha256

import torch

from bc7_018 import decode
from collect016 import float_levels, samples
from inputs019a import Archive, check, old, ref
from models016 import Head, Trainable, chains
from plan018 import ARCH


class References(Archive):
    def locate(self, path=None):
        root = path or old.WORK/'full'
        if (root/self.session[:16]).is_dir():
            root = root/self.session[:16]
        files = [root/name/arch/head/'joint'/file for name in self.materials
                 for arch,head in ARCH.items() for file in ('adapt.pt','refit.pt')]
        missing = [p for p in files if not p.is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)}/{len(files)} EXP-016 checkpoints missing. '
                                    f'First: {missing[0]}. Use --cache016 for session {self.session[:16]}')
        return root


@torch.no_grad()
def restore(archive, cache, mat, arch):
    name, kind = mat.name, ARCH[arch]
    base = ref.make_model(arch,mat.width,mat.num_channels)
    head = Head(kind,mat.num_channels)
    if archive is None:
        rng = torch.Generator().manual_seed(1804)
        for chain in chains(base,arch):
            for p in chain:
                p.uniform_(-.35,.35,generator=rng)
        for p in head.parameters():
            p.uniform_(-.12,.12,generator=rng)
        head.b.add_(.45)
        head.b[...,5].add_(.4)
        pre = head.deployed()
        head.b.add_(.01)
        return base,pre,head.deployed(),None
    meta = archive.materials[name]
    row = archive.models[name,arch,kind]
    src = meta['backbones'][arch]
    spec = dict(session=archive.session,material=name,arch=arch,tensor=meta['tensor_sha256'],
                head=kind,base_id=src['float_id'],bc7=src['frozen_payload'],fit=meta['fit_sha256'],
                stage='joint',initial_head=row['initial_head'])
    folder = cache/name/arch/kind/'joint'
    module = Trainable(base,arch,head,False)

    def load(file, expected):
        state = torch.load(folder/file,map_location='cpu',weights_only=True)
        check(state['complete'] is True and state['spec']==expected, f'Wrong checkpoint {folder/file}')
        module.load_state_dict(state['weights'],strict=True)

    load('adapt.pt',spec)
    adapted = module.copy_into(base)
    pre = module.head.deployed()
    check(old.grid_id(float_levels(adapted,arch))==row['pre_grid'], f'Float grid changed {folder}')
    load('refit.pt',dict(spec,payload=row['payload_hash'],before=ref.tensor_hash(pre.packed())))
    check(ref.tensor_hash(module.head.packed())==row['decoder_hash'], f'Wrong decoder {folder}')
    return adapted,pre,module.head.deployed(),ref.grid_hash(module.copy_into(base),arch)


def validate_fast(archive, mat, arch, payload, dims, expected):
    blocks = [ref.level_record(str(i),j,n,'bc7',payload[i,j]) for (i,j),n in dims.items()]
    if archive:
        row = archive.models[mat.name,arch,ARCH[arch]]
        check(old.grid_id(blocks)==row['payload_hash'] and
              blocks==archive.materials[mat.name]['payloads'][row['payload_hash']], 'BC7 bytes changed')
        pixels = (ref.uint8_to_feature_np(decode(payload[k],n)) for k,n in dims.items())
        check(sha256(b''.join(x.tobytes() for x in pixels)).hexdigest()==expected, 'Refit grids changed')


def stratified(side, seed):
    yy,xx = torch.meshgrid(torch.arange(side),torch.arange(side),indexing='ij')
    coords = torch.stack((xx,yy),-1).reshape(-1,2)
    jitter = torch.rand(coords.shape,generator=torch.Generator().manual_seed(seed))
    return (coords+jitter)/side


@torch.no_grad()
def prepare(mat, opts, archive):
    prev = archive.materials[mat.name] if archive else None
    meta,fit,_,uv,truth = samples(mat,archive.run['protocol'] if archive else old.protocol(True),prev)
    info = {k:meta[k] for k in ('channels','tensor_sha256','maps','test_sha256','fit_sha256')}
    info['maps'] = {k:list(v) for k,v in info['maps'].items()}
    if prev:
        check(all(prev[k]==v for k,v in info.items()), 'EXP-016 material or UV mismatch')
    check(mat.width==mat.height==opts['side'] and len(uv)==opts['probes'],'Unexpected dimensions')
    gt = [ref.raw_to_physical_tensor(x,mat) for x in ref.build_physical_gt_mip_chain(mat,device=uv.device)]
    used = set(map(tuple,torch.cat((fit,uv)).cpu().tolist()))
    data = []
    for prefix in ('train','select'):
        seed = ref.protocol_uv_seed(mat.name,opts[prefix+'_seed'],'exp018-'+prefix)
        points = stratified(opts[prefix+'_side'],seed)
        seen = set(map(tuple,points.tolist()))
        check(len(seen)==len(points) and not used.intersection(seen),'UV leakage')
        used.update(seen)
        info[prefix+'_sha256'] = ref.tensor_hash(points)
        info[prefix+'_seed'] = seed
        points = points.to(uv.device)
        target = torch.stack([ref.sample_gt_lod(gt,points,i*.5,mat) for i in range(11)])
        data.append((points,target))
    return info,uv,truth,*data
