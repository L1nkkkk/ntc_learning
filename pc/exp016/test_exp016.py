"""CPU regression tests. No dataset, GPU, network or prior checkpoints needed."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_exp016  # set the repository import paths
import run_exp015 as ref
from ntc_lab.exp009_tasks0_1 import _make_tiny_material
from models016 import (HEADS, Head, Trainable, expected_params,
                       fit_head, linear_fit, ols, variants)
from records016 import SCENES, protocol
from collect016 import backbone, endpoints, float_levels
from gl016 import CHANNELS, SLOTS, parameter_block


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(1)
    torch.manual_seed(17)


def test_plan():
    configs = list(variants())
    assert len(configs) == len(set(configs)) == 38
    assert sum(s=="frozen" for _,_,s in configs) == 20
    assert {k[:2] for k in configs if k[2]=="locked"} == {k[:2] for k in configs if k[2]=="joint"}
    opts = protocol(False)
    assert len(opts["lods"]) == 41 and opts["adapt"]["max_train_mip"] == 5
    assert 3*len(SCENES)*20*opts["timing"]["repeats"] == 3960


def test_deployment():
    for c in (9,10):
        for names in HEADS.values():
            for name in names:
                h = Head(name,c)
                assert h.packed().numel() == expected_params(name,c)
                assert h.deployed().packed().dtype == torch.float16
    assert [2*expected_params(k,9) for k in ("shared","group_mean","rank1","rank2","direct6")] == [162,486,642,744,972]


def test_independent_ubo_bindings_for_paired_programs():
    assert CHANNELS == (9, 10)
    assert set(SLOTS) == {f"{arch}/{name}" for arch, name, stage in variants() if stage == "frozen"}
    assert sorted(SLOTS.values()) == list(range(20))
    # The 9-channel synthetic material alone did not expose these large Metal heads.
    assert expected_params("mlp32", 9) == 585
    assert expected_params("rank4", 10) == 516
    assert expected_params("direct6", 10) == 540


@torch.no_grad()
def test_std140_vec4_order_and_padding():
    for channels in CHANNELS:
        for label in SLOTS:
            h = Head(label.split("/")[1], channels)
            for p in h.parameters():
                p.normal_()
            raw = h.packed().float().numpy()
            data = parameter_block(h)
            assert len(data) == ((len(raw)+3)//4)*16
            words = np.frombuffer(data, np.float32).reshape(-1, 4)
            idx = np.arange(len(raw))
            np.testing.assert_array_equal(words[idx >> 2, idx & 3], raw)
            assert not words.ravel()[len(raw):].any()
    h = Head("mlp32_lod", 10)
    h.out[-1] = float("nan")
    with pytest.raises(ValueError, match="Bad parameter"):
        parameter_block(h)


def test_rank_and_nullspace():
    x = torch.randn(400,8)
    y = x @ torch.randn(8,2) @ torch.randn(2,10) + .3
    a,b,c = ols(x,y,rank=2)
    torch.testing.assert_close(x.double() @ a.T @ b.T+c, y.double(), atol=5e-6, rtol=1e-5)
    x.fill_(.2)
    x[:,0] += 1e-6*torch.randn(len(x))
    w,b = ols(x,y)
    assert w.abs().max() == 0
    torch.testing.assert_close(b,y.double().mean(0))


@pytest.mark.parametrize("arch",["B0","G2"])
def test_reference_and_grid_gradients(arch):
    m = ref.make_model(arch,32,9)
    uv = torch.rand(192,2)
    head = Head("shared",9)
    with torch.no_grad():
        head.W[0].copy_(m.W)
        head.b[0].copy_(m.b)
    trained = Trainable(m,arch,head,True)
    for lod in ref.LODS:
        pred = trained.decode_continuous_lod_raw(uv,lod,eff_grids=trained._effective_grids())
        torch.testing.assert_close(pred,m.decode_continuous_lod_raw(uv,lod),atol=2e-6,rtol=1e-5)
    x = endpoints(m,arch,uv).detach()
    y = torch.randn((6,len(uv),9))
    reader = linear_fit("direct6",x,y)
    for joint in (True,False):
        trained = Trainable(m,arch,reader,joint)
        kwargs = dict(eff_grids=trained._effective_grids())
        raw = trained.decode_continuous_lod_raw(uv,1.25,**kwargs)
        torch.testing.assert_close(raw, .75*reader(x[1],1)+.25*reader(x[2],2))
        raw.square().mean().backward()
        assert trained.head.W.grad.abs().max()>0
        assert any(p.grad is not None and p.grad.abs().max()>0 for p in trained.grids) == joint


def test_effect_of_lod_and_rank():
    x = torch.randn(3,96,8).repeat_interleave(2,0)
    mean = torch.randn(3,96,9)
    change = x[::2] @ torch.randn(8,2) @ torch.randn(2,9)
    y = torch.stack([mean-change*.5,mean+change*.5],1).flatten(0,1)
    for name in ("group_mean","rank1","rank2","direct6"):
        h = linear_fit(name,x,y)
        diffs = torch.stack([h(x[i+1],i+1)-h(x[i],i) for i in (0,2,4)])
        if name=="group_mean":
            assert diffs.count_nonzero()==0
        if name in ("rank2","direct6"):
            torch.testing.assert_close(diffs,change,atol=1e-5,rtol=1e-5)
        if name=="rank1":
            assert (diffs-change).abs().mean()>.01


def test_g2_difference_gradients():
    # Loss on a single intra-group difference should reach the differential head.
    x = torch.randn(3,96,8).repeat_interleave(2,0)
    y = torch.randn(6,96,9)
    for name in ("shared","group_mean","rank1","rank2","global_delta","direct6"):
        h = linear_fit(name,x,y)
        residual = (h(x[1],1)-h(x[0],0)) - (y[1]-y[0]) * .9
        residual.square().mean().backward()
        changed = any(p.grad is not None and p.grad.abs().max()>1e-7 for p in h.parameters())
        assert changed == (name not in ("shared","group_mean"))
        if h.rank:
            assert h.W.grad.abs().max() == 0 and h.B.grad.abs().max() > 1e-7


def test_checkpoint_requires_matching_float_grids(tmp_path, monkeypatch):
    monkeypatch.setattr(ref,"WORK",tmp_path)
    material = _make_tiny_material()
    m = ref.make_model("G2",32,9)
    old = tmp_path / "full/checkpoints" / material.name / "G2/float.pt"
    old.parent.mkdir(parents=True)
    spec = dict(material=material.name, arch="G2")
    torch.save(dict(spec=spec, complete=True, weights=m.state_dict()), old)
    prior = dict(levels={"G2/float":float_levels(m,"G2")})
    def load():
        return backbone(material, "G2", protocol(True), prior, tmp_path/"new", spec)
    called = []
    monkeypatch.setattr(ref,"train_stage",lambda *args: called.append(True))
    assert load()[1] == "exp015" and not called
    prior["levels"]["G2/float"][0]["sha256"] = "0"*64
    assert load()[1] == "reconstructed" and len(called) == 1
    assert old.is_file()


def test_mlp_input_control_and_resumption(tmp_path):
    x = torch.randn(3,64,8).repeat_interleave(2,0)
    y = torch.rand(6,64,10)
    opts = protocol(True)["mlp"]
    heads = [fit_head(n,x,y,opts,tmp_path/(n+".pt"),n)
             for n in ("mlp16","mlp16_const","mlp16_lod")]
    for h in heads[:2]:
        torch.testing.assert_close(h(x[0],0),h(x[0],1))
    assert (heads[2](x[0],0)-heads[2](x[0],1)).abs().max()>0
    assert heads[1].packed().numel()==heads[2].packed().numel()
    loaded = fit_head("mlp16_lod",x,y,opts,tmp_path/"mlp16_lod.pt","mlp16_lod")
    assert torch.equal(loaded.packed(),heads[2].packed())
    with pytest.raises(ValueError, match="Incompatible"):
        fit_head("mlp16_lod",x,y,opts,tmp_path/"mlp16_lod.pt","different")


def test_resume_and_frozen_control(tmp_path,monkeypatch):
    material = _make_tiny_material()
    m = ref.make_model("G2",32,9)
    x = endpoints(m,"G2",torch.rand(128,2)).detach()
    h = linear_fit("rank2",x,torch.rand(6,128,9))
    opts = protocol(True)["adapt"]
    a, b = (Trainable(m,"G2",h,True) for _ in range(2))
    def pause(msg):
        if "saved 1/" in msg:
            raise KeyboardInterrupt
    with monkeypatch.context() as mp:
        mp.setattr(ref,"progress",pause)
        with pytest.raises(KeyboardInterrupt):
            ref.train_stage(a,material,tmp_path/"resume","adapt",{},opts)
    a = Trainable(m,"G2",h,True)
    ref.train_stage(a,material,tmp_path/"resume","adapt",{},opts)
    ref.train_stage(b,material,tmp_path/"fresh","adapt",{},opts)
    assert ref.fingerprint(a)==ref.fingerprint(b)
    assert float_levels(a.copy_into(m),"G2") != float_levels(m,"G2")
    locked = Trainable(m,"G2",h,False)
    ref.train_stage(locked,material,tmp_path/"locked","adapt",{},opts)
    assert float_levels(locked.copy_into(m),"G2") == float_levels(m,"G2")


def test_background_settings():
    run_exp016.configure()
    assert run_exp016.jobs.ROOT == Path(__file__).resolve().parent
    assert run_exp016.jobs.CURRENT == run_exp016.ROOT/"pc/runs/exp016/job/current.json"
