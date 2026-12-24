"""Supervised CUDA pilot. The parent never inherits a failed stream capture."""
from pathlib import Path
from types import SimpleNamespace
import os
import subprocess
import sys
import tempfile
import traceback

import torch
import protocol as pr
import pilot
from engine import ImplicitCaptureError

REASON = 'cudaErrorStreamCaptureImplicit'


def isolated(s,synthetic=False):
    """Execute the hardware test or the entire throughput pilot in a fresh CUDA context."""
    s.path.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=s.path) as tmp:
        folder = Path(tmp).resolve()
        request = dict(smoke=s.smoke,synthetic=synthetic,key=s.key,
                       assets=None if synthetic else str(pr.pc.old.assets25.ASSETS))
        pr.save(folder/'input.json',request)
        cmd = [sys.executable,'-u',str(Path(__file__).resolve()),str(folder)]
        # The worker is synchronous. Process failures and numerical mismatches are fatal.
        result = subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                env=dict(os.environ,PYTHONIOENCODING='utf-8'))
        if result.stdout:
            print(result.stdout.decode('utf-8',errors='replace'),end='',flush=True)
        result.check_returncode()
        out = pr.read(folder/'result.json')
        if 'rejection' in out:
            blob = (folder/'capture.log').read_bytes()
            pr.require(out==dict(rejection=rejection(blob)),'Invalid capture failure receipt')
            pr.p9.prev.atomic(s.path/'graph_rejected.log',blob)
        return out


def rejection(blob):
    return dict(status='rejected',reason=REASON,code=906,log=pr.sha(blob))


def trial(request,folder):
    pr.require(torch.cuda.is_available(),'CUDA unavailable in pilot process')
    torch.backends.cuda.matmul.allow_tf32 = False
    p = pr.recipe(request['smoke'])
    s = SimpleNamespace(p=p,cfg=p['lf2'],smoke=request['smoke'],device='cuda',path=folder,
                        Joint=pr.p9.Joint,key=request['key'])
    if request['synthetic']:
        x = torch.rand(128,128,9,generator=torch.Generator().manual_seed(228))
        x[...,8] = 1.
        mat = pr.fit.m.material('synthetic',x.numpy())
        # An unsupported graph cannot suppress failure of the corresponding eager path.
        return dict(eager=pilot.audit(s,mat,'flat',check_update=True),
                    graph=pilot.audit(s,mat,'graph',check_update=True))
    pr.pc.old.assets25.ASSETS = Path(request['assets'])
    return dict(pilot=pilot.run_modes(s))


def worker(folder):
    request = pr.read(folder/'input.json')
    try:
        out = trial(request,folder)
    except ImplicitCaptureError:
        blob = traceback.format_exc().encode('utf-8')
        (folder/'capture.log').write_bytes(blob)
        out = dict(rejection=rejection(blob))
    pr.save(folder/'result.json',out)


if __name__=='__main__':
    worker(Path(sys.argv[1]))
