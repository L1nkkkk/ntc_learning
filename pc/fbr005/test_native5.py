"""Offline checks, including negative controls. Real GPU checks are in the standalone smoke."""
from collections import Counter
from copy import deepcopy
import json

import numpy as np
import pytest

import native5 as q


@pytest.mark.parametrize("arm,cols", [("pure",5), ("ramp05",9)])
def test_ubo_and_staging(tmp_path, arm, cols):
    w = (np.arange(9*cols)/19).astype("<f2").reshape(9,cols)
    blob = bytes(q.L.chain) + w.tobytes()
    packed = q.pack(blob,arm)
    mat = np.frombuffer(packed,"<f4").reshape(-1,4)
    assert len(packed) == q.UBO[arm]
    assert np.array_equal(mat[:-3].reshape(9,cols-1),w[:,:-1])
    assert np.array_equal(mat[-3:].ravel(),np.pad(w[:,-1],(0,3)))
    item = q.staged(tmp_path,"floor",arm,blob)
    assert item["images"] == [] and len(item["chains"]) == 1
    assert item["chains"][0]["mips"] == 11 and item["index"] == 9
    assert (tmp_path/"uniform.f32").read_bytes() == packed
    if arm == q.RAMP:
        assert q.n.bench.pack(w.tobytes()) == packed
    with pytest.raises(ValueError):
        q.pack(blob[:-2],arm)


def test_shader_consumes_only_active_inputs():
    for arm in q.ARMS:
        for src in (q.shader(arm), q.shader(arm,384), q.shader(arm,384,True)):
            assert q.decoder(arm) in src and "tex_c" not in src
            assert src.count("textureLod(") == (1 if arm == q.PURE else 2)
            if arm == q.PURE:
                assert "weights[12]" in src and "dot(weights[j],z)" in src and "h4" not in src
            else:
                assert "weights[21]" in src and "clamp(l+1.0,4.0,6.0)" in src
                assert "m4-clamp((l-1.0)*0.5,0.0,1.0)*b4" in src
                near,far = src.split("}else{",1)
                assert "if(l<6.0)" in near and "min(l,5.0)" in near
                assert "textureLod(" not in far and "dot(weights[2*j+1],b4)" in far
        assert "n/max(length(n)" not in q.shader(arm,384,True,True)
    for arm in (q.B0,q.DIRECT,q.FIXED):
        ref = q.n.NEW if arm == q.FIXED else arm
        assert q.shader(arm,384) == q.n.bench.kernel(ref,384,False)
        assert q.shader(arm) == q.n.bench.spatial(ref)


def test_probe_shapes_and_mixed_indices():
    for far in (True,False):
        for smoke in (True,False):
            uv,lods,mix,points = q.probes(far,smoke)
            n = (256 if smoke else 4096)+128
            assert points.shape == (n*(len(lods)+1),4)
            assert len(points)%128 == 0 and points.dtype == np.float32
            assert np.array_equal(points[-n:,:2],uv)
            assert np.array_equal(points[-n:,2],lods[mix])
            if far:
                assert len(lods)==91 and np.array_equal(lods[:81], np.arange(81)/8)
                assert set(lods[81:]) == {j+s/4096 for j in (1,3,4,5,6) for s in (-1,1)}
            else:
                assert np.array_equal(lods,np.arange(41)/8)


def test_optional_controls_and_balanced_order(tmp_path):
    assert q.f6_files(None) == q.f6_files(tmp_path) == {}
    assert len(q.f6_refs()) == 21
    assert q.f6_refs()["floor"][0].startswith("ccf94822")
    for absent in ([],[q.B0],[q.FIXED],[q.B0,q.FIXED]):
        controls = dict(skipped={k:list(q.n.NAMES) for k in absent},
                        rebuilt={k:{} for k in q.n.NAMES})
        tags = q._tags(controls,False)
        assert set(tags) == {q.DIRECT,q.B0,q.FIXED,*q.ARMS,q.DUP} - set(absent)
        for rows in (q.orders(tags), q._plan(tags,True,False)["orders"],
                     q._plan(tags,False,False)["orders"]):
            assert all(len(set(Counter(col).values()))==1 for col in zip(*rows))
            pairs=Counter((a,b) for row in rows for a,b in zip(row,row[1:]))
            assert len(pairs)==len(rows[0])*(len(rows[0])-1)
            assert len(set(pairs.values()))==1
        assert q.DUP not in q._scene_plan(tags,"images")[0]["order"]
        assert q.REF not in q._scene_plan(tags,0)[0]["order"]
        assert q._scene_plan(tags,0)[0]["size"] == [2560,1440]
        assert q._scene_plan(tags,"images")[0]["size"] == [1440,810]
    assert q._scene_plan([*q.ARMS,q.DUP],0,True)[0]["size"] == [256,144]


def test_native_receipts_reject_partial_or_mixed_records():
    tags = [*q.ARMS,q.DUP]
    plan = q._plan(tags,True,True)
    count = plan["count"]
    labels = [*tags,"pure_raw","ramp05_raw"]
    rec = dict(**plan, smoke=True, archive=q.n.bench.RAW28, engine=q.n.fbr_gpu.ENGINE,
               gpu="fixture", method="forward_plus", driver="vulkan", telemetry=dict(before=[],after=[]),
               random_uv_sha=q._noise(True), skipped={}, arms={}, timings=[
                   [i,j,a,1] for i,row in enumerate(plan["orders"])
                   for j in range(1,len(plan["patterns"])+1) for a in row])
    for label in labels:
        arm = q.actual(label.removesuffix("_raw"))
        sha = q.SHA(q.shader(arm,count,True,label.endswith("_raw")).encode())
        arr = [[0,0,0] for _ in plan["levels"]]
        rec["arms"][label] = dict(shader_sha=sha,spirv=sha,values_sha=sha,uniform_bytes=q.UBO[arm],
                                   packed_sha="b"*64,mixed=0,errors=arr,wrap=arr,normal=[1.,1.])
    rec = json.loads(json.dumps(rec))
    q.verify_rd(rec,tags,"floor",True,True)
    for damage in (
        lambda x:x["timings"].pop(),
        lambda x:x["arms"]["pure_raw"]["errors"][80].__setitem__(0,1.0),
        lambda x:x["arms"]["ramp05"]["wrap"][87].__setitem__(1,0.1),
        lambda x:x["arms"].pop("pure_raw"),
        lambda x:x["arms"][q.DUP].update(values_sha="c"*64),
    ):
        other = deepcopy(rec)
        damage(other)
        with pytest.raises(ValueError):
            q.verify_rd(other,tags,"floor",True,True)
    with pytest.raises(ValueError):
        q.verify_rd(rec,tags,"floor",True,False)


def test_history_optional_degradation(tmp_path, monkeypatch):
    """Missing B0 weights, tail or either chain cannot suppress new-model timing."""
    archive = deepcopy(q.n._archive())
    old = archive["materials"]["floor"]
    for tag in (q.REF,q.DIRECT,"tail"):
        pins = []
        ext = ".bc7" if tag == q.DIRECT else ".half"
        for channel in q.n.CHANNELS:
            data = (tag+channel).encode("ascii")
            q.atomic(tmp_path/tag/(channel+ext),data)
            pins.append([q.SHA(data),len(data)])
        if tag == q.REF:
            old["reference"] = [digest for digest,_ in pins]
        elif tag == "tail":
            old["tail_files"] = pins
        else:
            old["models"][q.DIRECT]["chains"] = pins
    b = tmp_path/q.B0
    names = ("chain0.bc7","chain1.bc7","weights.fp16","uniform.f32")
    fp = []
    for name in names:
        data = name.encode("ascii")
        q.atomic(b/name,data)
        fp.append([q.SHA(data),len(data)])
    old["models"][q.B0].update(chains=fp[:2],weights=fp[2][0],ubo=fp[3][0])
    monkeypatch.setattr(q.n,"_archive",lambda:archive)
    def available():
        items,rebuilt = q._old("floor",tmp_path,tmp_path/"new",None)
        assert not rebuilt
        return set(items)
    assert available() == {q.DIRECT,q.REF,q.B0}
    for f in [b/k for k in names] + [tmp_path/"tail/tex_c.half"]:
        saved = f.read_bytes()
        f.rename(f.with_suffix(".old"))
        assert available() == {q.DIRECT,q.REF}
        f.write_bytes(b"changed bytes")
        assert available() == {q.DIRECT,q.REF}
        f.write_bytes(saved)


def test_smoke_scene_bindings_and_real_capture_checks():
    # Use known-good Windows camera and texture metadata as a fixture only.
    import gzip
    r = json.loads(gzip.decompress((q.BENCH/"images.json.gz").read_bytes()))
    tags = [q.DIRECT,q.B0,q.FIXED,*q.ARMS,q.DUP]
    label_map = {q.REF:q.REF, q.B0:q.B0, q.DIRECT:q.DIRECT, q.PURE:q.n.BASE,
                 q.RAMP:q.n.NEW,q.FIXED:q.n.NEW}
    r.update(q._scene_plan(tags,"images")[0])
    for key in ("samples","sse_rgb8","bindings","changed"):
        r[key] = {k:deepcopy(r[key][v]) for k,v in label_map.items()}
    r["memory"] = r["memory"][:12]
    records = {k:dict(main={"arms":{}}) for k in q.n.NAMES}
    for arm,row in r["bindings"].items():
        row["shader"] = q.SHA(q.shader(arm).encode())
        if arm not in (q.REF,q.DIRECT):
            for name,meta in row["materials"].items():
                meta["uniform_bytes"] = q.UBO[arm]
                records[name]["main"]["arms"][arm] = dict(packed_sha=meta["packed_sha"])
    assert len(q.verify_scene(r,tags,"images",records)) == 36
    for mutation in (
        lambda z:z["bindings"][q.PURE]["materials"]["floor"].update(uniform_bytes=336),
        lambda z:z["bindings"][q.RAMP]["materials"]["slot24"].update(packed_sha="a"*64),
        lambda z:z.update(cameras={}),
    ):
        wrong = deepcopy(r)
        mutation(wrong)
        with pytest.raises(ValueError):
            q.verify_scene(wrong,tags,"images",records)
