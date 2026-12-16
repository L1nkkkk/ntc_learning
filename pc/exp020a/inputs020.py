"""Link tests to EXP-018 by code-independent material, UV, weight and per-level hashes."""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from bc7_018 import encode
from inputs018 import check, old, ref, restore
from models016 import Head, expected_params
from plan018 import ARCH, sizes
from records018 import DEST as ARCHIVE, WORK as LOCAL


def unpack_head(weights,arch,c,device):
    check(len(weights)==2*expected_params(ARCH[arch],c),'Wrong FP16 byte count')
    h = Head(ARCH[arch],c)
    v = torch.from_numpy(np.frombuffer(weights,'<f2').astype('f4'))
    check(torch.isfinite(v).all(),'Invalid decoder weights')
    torch.nn.utils.vector_to_parameters(v,h.parameters())
    check(h.packed().numpy().tobytes()==weights,'FP16 order changed')
    return h.requires_grad_(False).eval().to(device)


def partition(blob,dims):
    pos = 0
    out = {}
    for k,n in dims.items():
        end = pos+16*((n+3)//4)**2
        check(end<=len(blob),'Incomplete BC7 file')
        out[k] = blob[pos:end]
        pos=end
    check(pos==len(blob),'Unexpected trailing BC7 data')
    return out


class Source:
    def __init__(self):
        manifest = ref.json_read(ARCHIVE/'manifest.json')
        check(manifest['experiment']=='EXP-018' and manifest['smoke'] is False,'Invalid archive')
        for file in ('run.json','models.csv','levels.csv','quality.csv'):
            check(ref.checksum(ARCHIVE/file)==manifest['sha256'][file],f'Changed EXP-018 {file}')
        self.meta = ref.json_read(ARCHIVE/'run.json')
        # inputs018.prepare uses the EXP-016 sampling protocol and input fingerprints.
        self.run = ref.json_read(old.DEST/'run.json')
        self.materials = self.run['materials']
        self.models,self.levels,self.psnr = {},{},{}
        for table in ('models','levels','quality'):
            with (ARCHIVE/(table+'.csv')).open(encoding='utf8',newline='') as f:
                for r in csv.DictReader(f):
                    if r['stage']!='fit_pick':
                        continue
                    k = r['material'],r['arch']
                    if table=='models':
                        self.models[k] = r
                    elif table=='levels':
                        self.levels[*k,int(r['chain']),int(r['level'])] = r['sha256']
                    else:
                        self.psnr[*k,float(r['lod'])] = float(r['psnr'])
        check((len(self.models),len(self.levels),len(self.psnr))==(6,78,246),'Incomplete fit_pick archive')

    def check_inputs(self,name,info):
        parent = self.meta['materials'][name]
        check(info=={k:v for k,v in parent.items() if k!='invocations'},f'{name} EXP-018 UV or source mismatch')

    def read(self,folder,name,arch):
        path = folder/name/arch/'fit_pick'
        blob = path.with_suffix('.bc7').read_bytes()
        raw = path.with_suffix('.fp16').read_bytes()
        payload = partition(blob,sizes(arch,256))
        check(sha256(raw).hexdigest()==self.models[name,arch]['decoder_hash'],f'Wrong {path}.fp16')
        for k,b in payload.items():
            check(sha256(b).hexdigest()==self.levels[name,arch,*k],f'Wrong {path}.bc7 {k}')
        return payload,raw

    def locate(self,root=None):
        root = Path(root) if root else LOCAL/'full'
        failures = []
        for folder in [root,*sorted(p for p in root.glob('*') if p.is_dir())]:
            try:
                for name,arch in self.models:
                    self.read(folder,name,arch)
                return folder
            except (FileNotFoundError,ValueError) as e:
                failures.append(str(e))
        raise FileNotFoundError('Need 6 matching EXP-018 fit_pick.bc7 + .fp16 pairs. '
            'Use --cache018 <full or session>. '+ ' | '.join(failures[:5]))


def inherited(archive,cache,mat,arch):
    if archive is not None:
        payload,raw = archive.read(cache,mat.name,arch)
        return payload,unpack_head(raw,arch,mat.num_channels,'cuda')
    # Synthetic only, no experiment checkpoints or formal records.
    model,_,h,_ = restore(None,None,mat,arch)
    pyr = ref.pyramids(model)
    return {(i,j):encode(pyr[i][j],'fast') for i,j in sizes(arch,mat.width)},h
