"""Validate the staging set or fetch remote LFS images into a fresh local store."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess

ROOT = Path(__file__).resolve().parents[3]
PREFIX = 'pc/exp025/data/'
DEST = ROOT/PREFIX


def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args])


def require(test, why):
    if not test:
        raise ValueError(why)


def content():
    manifest = json.loads((DEST/'manifest.json').read_text('utf8'))
    pics = manifest['pictures']
    require(len(pics)==30 and not manifest['run']['smoke'], 'Need 30 formal pictures')
    return {PREFIX+n for n in ('manifest.json','CREDITS.md','raw.json',*pics)},pics


def check_pointers(ref,pics):
    for name,oid in pics.items():
        size = (DEST/name).stat().st_size
        expected = f'version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {size}\n'
        require(git('show',ref+':'+PREFIX+name)==expected.encode('ascii'), 'LFS pointer mismatch '+name)


def staged():
    paths,pics = content()
    changes = git('diff','--cached','--name-only','-z').decode().strip('\0').split('\0')
    require(set(changes)==paths,'Stage exactly the 33 EXP-025 files')
    require(not git('diff','--name-only','--',PREFIX), 'Unstaged changes to data')
    check_pointers('',pics)
    print('STAGED 33 files, 30 matching LFS pointers')


def remote():
    paths,pics = content()
    rev = git('rev-parse','refs/remotes/origin/pc').decode().strip()
    names = git('ls-tree','-r','--name-only',rev,'--',PREFIX).decode().splitlines()
    require(set(names)==paths,'Wrong remote inventory')
    require(not git('diff','--name-only',rev,'--',PREFIX), 'Remote archive differs from local files')
    check_pointers(rev,pics)
    # A separate empty LFS store prevents an existing local object from hiding a failed upload.
    work = ROOT/'pc/runs/exp025'
    work.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=work) as tmp:
        storage = Path(tmp).resolve()
        # Scope the override to this checkout. A local standalone-file test remote
        # otherwise inherits the same empty storage path from git -c.
        config = storage/'storage.config'
        git('config','--file',str(config),'lfs.storage',storage.as_posix())
        gitdir = Path(git('rev-parse','--absolute-git-dir').decode().strip()).as_posix()
        opt = 'includeIf.gitdir/i:'+gitdir+'.path='+config.as_posix()
        require(git('-c',opt,'config','--get','lfs.storage').decode().strip()==storage.as_posix(),
                'Cannot isolate the LFS store')
        git('-c',opt,'lfs','fetch','--include='+PREFIX+'screenshots/**',
            '--exclude=','origin',rev)
        for name,oid in pics.items():
            obj = storage/'objects'/oid[:2]/oid[2:4]/oid
            require(obj.is_file() and sha256(obj.read_bytes()).hexdigest()==oid,'LFS download mismatch '+name)
    print('REMOTE VERIFIED',rev,'files=33 LFS=30')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['staged','remote'])
    (staged if parser.parse_args().action=='staged' else remote)()
