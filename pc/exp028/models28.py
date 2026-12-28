"""One immutable input and four real neural models per glTF material."""
from pathlib import Path
import time

import torch
import zstandard as zstd
from plan28 import (ARMS, B, BYTES, DIRECT, LEVELS, TARGETS, atomic, buffer,
                    digest, encode25, file_hash, inputs27, m, p, progress, read, require,
                    save, sha, source)
import codec28 as q


def sealed(path,key,build):
    if path.exists():
        doc = read(path)
    else:
        row = build()
        doc = dict(key=key,record=row,receipt=digest([key,row]))
        save(path,doc)
    require(doc['key']==key and doc['receipt']==digest([key,doc['record']]),'Bad checkpoint '+str(path))
    return doc['record']


def compress(raw):
    results = {}
    for n in LEVELS:
        z = zstd.ZstdCompressor(level=n,threads=0).compress(raw)
        require(zstd.ZstdDecompressor().decompress(z)==raw,'Zstandard round trip')
        results[str(n)] = dict(bytes=len(z),sha=sha(z))
    return dict(bytes=len(raw),sha=sha(raw),zstd=results)


def load_images(items):
    parts = []
    for img in items:
        data = Path(img['file']).read_bytes()
        require(sha(data)==img['sha256'] and len(data)==img['size'],'Image changed '+img['name'])
        parts.append(data)
    return b''.join(parts)


def discover(extra):
    try:
        return inputs27.discover(extra,'lf2')[1]
    except ValueError as exc:
        if 'Missing complete models' not in str(exc):
            raise
        progress('Complete pinned LF2 set unavailable. Train all missing controls in this session.')
        return {}


def train_one(s,name,arm,mat,levels,folder,tail,cache):
    k = p.key(0,name,arm)
    start = time.perf_counter()
    if k in cache:
        origin = cache[k]
        require(inputs27.identify(origin,arm)==inputs27.PINS['cohorts']['lf2'][k],'Non-LF2 model')
        require(read(origin/'model.json')['source']==sha(mat.tensor.tobytes()),'LF2 input changed')
        for f in (['chain0.bc7','weights.fp16']+(['chain1.bc7'] if arm==B else [])):
            atomic(folder/f,(origin/f).read_bytes())
        record = dict(origin='lf2-pinned')
    else:
        if s.device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        j,trace = q.train(s,mat,arm,folder)
        blob,h,diag = q.deploy(s,j,arm,levels)
        atomic(folder/'weights.fp16',h.packed().numpy().tobytes())
        for i in range(1+int(arm==B)):
            atomic(folder/f'chain{i}.bc7',b''.join(blob[t] for t in j.dims if t[0]==i))
        record = dict(origin='trained',trace=trace,codec=diag,
                      peak=torch.cuda.max_memory_allocated() if s.device=='cuda' else None)
    bits = (folder/'weights.fp16').read_bytes()
    pack = buffer(arm,bits)
    atomic(folder/'uniform.f32',pack)
    chains = [(folder/f'chain{i}.bc7').read_bytes() for i in range(1+int(arm==B))]
    data = b''.join(chains)
    record.update(chains=[[sha(z),len(z)] for z in chains],id=sha(data+bits),weights=sha(bits),ubo=sha(pack),ubo_bytes=len(pack),
                  seconds_this_attempt=time.perf_counter()-start,storage=compress(data+bits+tail))
    return record


def prepared(s,name,cache):
    path = s.path/'models'/name
    side = s.p['side']
    mat,levels = source(name,side)
    src = sha(mat.tensor.tobytes())
    key = digest([s.key,name,src])
    progress(f'Preparing 3x BC7 + RGBA16F controls for {name}')
    def controls():
        return dict(reference=m.reference_files(path/'reference',mat,levels,0),
                    tail=m.reference_files(path/'tail',mat,levels,6),
                    bc7=encode25.direct(path/'bc7',levels))
    items = sealed(path/'controls.json',key,controls)
    tail = load_images(items['tail'])
    load_images(items['reference'])
    direct = load_images(items[DIRECT])
    base = dict(index=TARGETS[name],name=name,resolution=side,normal_scale=1,metallic=1,roughness=1)
    specs = {t:dict(base,images=items[t]) for t in (DIRECT,'reference')}
    results = {DIRECT:dict(id=sha(direct),chains=[[x["sha256"],x["size"]] for x in items[DIRECT]],
                           storage=sealed(path/'bc7.json',key,lambda:compress(direct)))}
    require(results[DIRECT]['storage']['sha']==sha(direct),'Control hash')
    for arm in ARMS:
        folder = path/arm
        folder.mkdir(exist_ok=True)
        progress(f'{name}/{arm} verify or resume')
        row = sealed(folder/'receipt.json',digest([key,arm]),lambda:train_one(
            s,name,arm,mat,levels,folder,tail,cache))
        files = m.model_files(folder,'B0' if arm==B else 'G2',side)
        fp = Path(files['weights']).read_bytes()
        raw = b''.join(Path(i['file']).read_bytes() for i in files['chains'])+fp
        packed = folder/'uniform.f32'
        require(row['id']==sha(raw) and row['weights']==sha(fp) and row['storage']['sha']==sha(raw+tail)
                and packed.read_bytes()==buffer(arm,fp) and file_hash(packed)==row['ubo'],'Bad deployment')
        specs[arm] = dict(base,chains=files['chains'],packed=packed.as_posix(),images=items['tail'])
        results[arm] = row
        s.pause()
    if not s.smoke:
        require({k:v['storage']['bytes'] for k,v in results.items()}==BYTES,'Unexpected 1K budget')
    return specs,dict(source=src,slot=TARGETS[name],reference=[i['sha256'] for i in items['reference']],
                      tail=sha(tail),tail_files=[[i["sha256"],i["size"]] for i in items["tail"]],models=results)


def dataset(s,cache,after):
    bank,rows = {},{}
    for i,name in enumerate(s.p['targets']):
        s.mark(f'Material {i+1}/{len(s.p["targets"])} {name}')
        specs,row = prepared(s,name,cache)
        for arm,spec in specs.items():
            bank.setdefault(arm,[]).append(spec)
        rows[name] = row
        if s.device=='cuda':
            torch.cuda.empty_cache()
        after(name,specs,row)
        s.pause()
    return bank,rows
