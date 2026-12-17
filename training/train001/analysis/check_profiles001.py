"""Data-independent check of the two BC7 candidates. Different inputs can change the outcome."""
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'pc/exp018'))
from bc7_018 import encode


def counts():
    rng = np.random.default_rng(1701)
    rgba = rng.integers(0,256,(256,256,4),dtype=np.uint8)
    latent = np.clip(rng.normal(127.5,22,rgba.shape),0,255).astype('u1')
    opaque = rgba.copy()
    opaque[:,:,3] = 255
    for name,pixels in [('uniform_rgba',rgba),('near_midgray',latent),('opaque',opaque)]:
        rotate,basic = (np.frombuffer(encode(pixels,k),'u1').reshape(-1,16) for k in ('rotate','basic'))
        yield name,len(rotate),int(np.any(rotate!=basic,axis=1).sum())


if __name__=='__main__':
    print('ispc_texcomp',version('ispc_texcomp'),'numpy',np.__version__)
    for name,total,different in counts():
        print(f'{name} {different}/{total} blocks differ')
