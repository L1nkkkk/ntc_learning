"""Independent checks for EXP-013. Run with the isolated CPU environment."""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

try:
    import numba  # noqa: F401
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("install requirements-exp013.txt for the cache simulator") from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ntc_lab import exp013_data, exp013_fit, exp013_trace
from ntc_lab.exp013_cache import (
    FORMATS, PROFILES, Profile, blocks, line_stream, replay, screen, simulate, surfaces,
)


def pixel(x, y, w, h, scene):
    pat, lod, k = scene
    u, v = (x+.5)/w, (y+.5)/h
    if pat == 1:
        lod = 5*u
    if pat in (2, 3):
        lod = 1.5 if (x//(8 if pat == 2 else 1)) % 4 < k else .5
    if pat == 4:
        z = ((x+w*y)*747796405+2891336453) % 2**32
        z = ((z ^ (z >> (4+z//2**28))) * 277803737) % 2**32
        z ^= z >> 22
        u, v = ((z % 65536)+.5)/65536, (z//65536+.5)/65536
    return u, v, lod


def slow_groups(side, w, h, dual, fmt, scene):
    # Literal four-tap repeat sampler with separate texture identities.
    bw,bh,_ = FORMATS[fmt]
    result = []
    for gy in range(0,h,8):
        for gx in range(0,w,8):
            group = {}
            for y in range(gy,gy+8):
                for x in range(gx,gx+8):
                    u, v, lod = pixel(x,y,w,h,scene)
                    if dual:
                        layers = []
                        for tex in (0,1):
                            t = max(0.,lod-tex)
                            for layer in range(math.floor(t),math.ceil(t)+1):
                                layers.append((tex, layer+tex))
                    else:
                        levels = sorted({math.floor(lod/2)*2, (math.ceil(lod)//2)*2})
                        layers = [(0,base+offset) for base in levels for offset in (0,1)]
                    for tex, level in layers:
                        n = side >> level
                        x0, y0 = math.floor(u*n-.5), math.floor(v*n-.5)
                        for j in (y0, y0+1):
                            for i in (x0, x0+1):
                                group[tex,level,(i % n)//bw,(j % n)//bh] = None
            result.append(list(group))
    return result


class TraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_info = exp013_trace.inputs()

    def test_reference_every_scene_mip_texture_repeat_and_partial_blocks(self):
        sizes = (("astc6x6",32), ("astc8x5",64), ("rgba8",32))
        for scene in self.run_info["protocol"]["scenes"].values():
            for fmt, side in sizes:
                for dual in (False, True):
                    expected = slow_groups(side,32,16,dual,fmt,scene)
                    stats, (ids, offsets, *_) = blocks(side,32,16,dual,fmt,scene)
                    for i, wanted in enumerate(expected):
                        got = []
                        for code in ids[offsets[i]:offsets[i+1]].tolist():
                            tex, level = divmod(code >> 24, side.bit_length())
                            got.append((tex, level, code & 4095, (code >> 12) & 4095))
                        self.assertEqual(wanted, got)
                    self.assertEqual(stats["unique_blocks"],len(set().union(*map(set,expected))))

    def test_shader_uv_32_bit_hash(self):
        for i in (0,1,1920,2**20,2560*1440-1):
            x,y = i%2560,i//2560
            self.assertEqual(pixel(x,y,2560,1440,(4,.5,0)),screen(x,y,2560,1440,4,.5,0))

    def test_archive_payloads_and_footprints(self):
        for fmt, single, dual in (("astc6x6",40096,50608), ("bc7_reencoded",87408,109280),
                                  ("rgba8",349524,436904)):
            for d, size in ((True,dual),(False,single)):
                self.assertEqual(surfaces(256,d,fmt)[1]*FORMATS[fmt][2],size)
        exp013_trace.preflight(self.run_info)

    def test_mixed_vs_coherent(self):
        for k in (1,2,3):
            a,b = [blocks(256,64,32,False,"astc6x6",(p,0.,k))[0] for p in (2,3)]
            self.assertEqual(a["bilinear"],b["bilinear"])
            self.assertEqual(a["cross_pixels"], b["cross_pixels"])
            self.assertEqual(a["mixed_groups"],0)
            self.assertEqual(b["mixed_groups"],b["groups"])

    def test_bc7_astc4x4_same_geometry(self):
        for dual in (False, True):
            a,b = [list(simulate(256,64,32,dual,f,(4,.5,0))) for f in ("astc4x4","bc7_reencoded")]
            self.assertEqual(a,b)

    def test_address_aliasing_and_tiled_layout(self):
        for name in ("ref","line128","morton8"):
            spec = PROFILES[name]
            _,trace = blocks(256,32,16,True,"astc8x5",(4,.5,0))
            keys, offsets, meta, _, _, unit = trace
            lines, ends, _ = line_stream(trace,spec)
            for g in range(len(offsets)-1):
                out = {}
                for code in keys[offsets[g]:offsets[g+1]].tolist():
                    slot,y,x = code>>24, (code>>12)&4095, code&4095
                    nx, _, _, base, base_tile = meta[slot]
                    if name == "morton8":
                        morton = sum(((val>>k)&1) << (2*k+j)
                                     for j,val in enumerate((x,y)) for k in range(3))
                        block = base_tile+64*((y//8)*math.ceil(nx/8)+x//8)+morton
                    else:
                        block = base+y*nx+x
                    out[block*unit//spec.line] = None
                self.assertEqual(lines[ends[g]:ends[g+1]].tolist(),list(out))

    def test_lru_and_private_caches(self):
        def run(seq, spec):
            stream = np.array(seq,np.int32), np.arange(len(seq)+1,dtype=np.int32), len(set(seq))
            return replay(stream,spec)
        # All three lines address one two-way L1 set. A hit refreshes 0 and evicts 8.
        a = run([0,8,0,16,8], Profile(l1_kib=1,l2_kib=8,slices=1,ways=2))
        self.assertEqual((a["cold_l1_miss"],a["cold_l2_miss"]),(4,3))
        self.assertEqual(a["warm_dram_read_bytes"],0)
        b = run([3,3,3,3], Profile(slices=2))
        self.assertEqual((b["cold_l1_miss"],b["cold_l2_miss"]),(2,1))
        self.assertEqual(b["warm_l1_miss"],0)
        self.assertIsNone(b["warm_l2_hit_rate"])
        c = run([0,16,0,16], Profile(l1_kib=1,l2_kib=1,slices=1,ways=1))
        self.assertEqual(c["warm_dram_read_bytes"],256)

    def test_sealed_segments_pause_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            case = (256,64,32,"mixed_25","astc6x6")
            a,reused = exp013_trace.segment(case,self.run_info,path,False)
            self.assertFalse(reused)
            with mock.patch.object(exp013_trace,"generate",side_effect=AssertionError("unexpected recompute")):
                b,reused = exp013_trace.segment(case,self.run_info,path,False)
            self.assertTrue(reused)
            self.assertEqual(a,b)
            file = next(path.glob("*.json"))
            file.write_text(file.read_text().replace('"groups": 32','"groups": 31'))
            with self.assertRaisesRegex(ValueError,"Corrupt"):
                exp013_trace.segment(case,self.run_info,path,False)
            with mock.patch.dict(os.environ,{"NTC_EXP011B_PAUSE_FILE":str(file)}):
                with self.assertRaises(KeyboardInterrupt):
                    exp013_trace.progress("pause test")

    def test_archived_paired_targets(self):
        measured = exp013_fit.observed()
        self.assertEqual(len(measured["decode"]),64)
        key = (4096,1920,1080,"random_uv","rgba8")
        self.assertAlmostEqual(measured["working_set"][key]["G2"],.66440228,places=6)
        keys = sorted(measured["decode"])
        for method, label, mask in exp013_fit.folds(keys):
            self.assertGreater(mask.sum(),0)
            self.assertTrue((~mask).any())
            if method == "family":
                self.assertTrue(all(exp013_fit.FAMILIES[k[3]] != label for i,k in enumerate(keys) if not mask[i]))

    def test_holdouts_do_not_leak_and_verify_rejects_smoke(self):
        # No expensive trace generation here. Exercise fitting on small valid proxy inputs.
        labs = exp013_data.labels(self.run_info, True)
        rows = []
        for s,w,h,n,f in exp013_trace.cases(self.run_info,True):
            for prof in PROFILES:
                for a in ("G2","B0"):
                    rows.append(dict(side=s,width=w,height=h,scene=n,format=f,profile=prof,
                                     arch=a,pixels=1000,groups=20,cross_groups=10,cross_pixels=100,
                                     bilinear=3000,group_lines=300,warm_l1_miss=90,
                                     warm_l2_miss=8 if s == 4096 else 0))
                if f == "bc7_reencoded":
                    rows.extend(dict(r,format="astc4x4") for r in rows[-2:])
        changed = copy.deepcopy(labs)
        for k in changed["decode"]:
            if k[3]=="random_uv":
                changed["decode"][k]["G2"] = 3.
        test1, forecasts, fits = exp013_fit.fit(rows,labs)
        self.assertEqual(len(forecasts),6440)
        self.assertEqual(len(test1),5404)
        self.assertTrue(fits["ref"]["external_effect_unidentified"])
        self.assertTrue(all(r["unmodeled_dram"] == int(r["side"] == 4096) for r in forecasts))
        test2 = exp013_fit.fit(rows,changed)[0]
        mask = [i for i,r in enumerate(test1) if r["split"]=="family" and r["held_out"]=="random"
                and r["variant"]=="G2"]
        self.assertTrue(mask)
        for i in mask:
            self.assertEqual(test1[i]["traffic_pct"],test2[i]["traffic_pct"])
            self.assertNotEqual(test1[i]["measured_pct"],test2[i]["measured_pct"])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            meta = dict(protocol=exp013_data.protocol(True))
            exp013_data.package(root,meta,{n:[{"a":1}] for n in exp013_data.TABLES})
            with self.assertRaisesRegex(ValueError,"smoke"):
                exp013_data.verify(root)
            (root/"traffic.csv").write_text("modified")
            with self.assertRaisesRegex(ValueError,"checksum"):
                exp013_data.verify(root,smoke=True)


if __name__ == "__main__":
    unittest.main()
