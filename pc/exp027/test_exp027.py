"""CPU guards, including the deployed Chain arithmetic and mixed-lane test."""
from pathlib import Path
import json
import tempfile
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_exp027 as run
from run_exp027 import sh, db, t, p
import chain27 as c
import rank_edges as edges


class LRO(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(127)
        self.bits = rng.uniform(-.5,.5,410).astype('<f2').tobytes()
        self.h = edges.unpack(self.bits)
        self.features = rng.normal(size=(6,128,4))
        self.G = edges.moments(edges.inputs(self.features))

    def test_chain_after_half_storage(self):
        for r in (2,3):
            blob, h, packed = c.project(self.h,self.G,r)
            self.assertEqual(len(blob),744 if r==2 else 778)
            self.assertEqual(packed.nbytes,2640 if r==2 else 2672)
            x = edges.endpoint(edges.inputs(self.features),h)
            # Read actual serialized vec4 offsets for all three intervals, including both limits.
            q = packed.reshape(-1,4)
            k = 126
            for i, rank in enumerate((2,r,2),1):
                w = q[i*21:i*21+18].reshape(9,8)
                b = q[i*21+18:i*21+21].ravel()[:9]
                a = q[k:k+2*rank].reshape(rank,8)
                v = q[k+2*rank:k+2*rank+9]
                k += 2*rank+9
                lo, mid, hi = self.features[i-1:i+2]
                for u in (0,.125,.5,.875,1):
                    z = np.column_stack((mid,lo*(1-u)+hi*u))
                    zr = np.column_stack((mid,hi))
                    y = z@w.T+b+u*((zr@a.T)@v[:,:rank].T+v[:,rank])
                    np.testing.assert_allclose(y,x[i]*(1-u)+u*x[i+1],atol=1.e-6)
            self.assertEqual(len(q),k)
            with self.assertRaises(ValueError):
                c.restore(blob[:-2],r)

    def test_reference_layout(self):
        unpermuted = sh.old.pack(sh.X,self.bits)
        np.testing.assert_array_equal(c.reorder(c.reorder(unpermuted)),unpermuted)
        for i in range(6):
            data = unpermuted[i*84:(i+1)*84]
            np.testing.assert_allclose(self.h[i,:,:8],data[:72].reshape(9,8))
            np.testing.assert_allclose(self.h[i,:,8],data[72:81])

    def test_compact_pair_math(self):
        # V5 uses a base projection on the mix and a signed projection on the difference.
        v = np.frombuffer(self.bits,'<f2').astype('f8')
        y = edges.endpoint(edges.inputs(self.features),self.h)
        for i in (1,3):
            g = (i-1)//2
            a = v[324:356].reshape(2,2,8)[g]
            b = v[356:392].reshape(2,9,2)[g]
            d = v[392:].reshape(2,9)[g]
            w = v[:288].reshape(4,9,8)[g+1]
            bias = v[288:324].reshape(4,9)[g+1]
            lo,mid,hi = self.features[i-1:i+2]
            for u in (0,.1,.5,.9,1):
                m = np.column_stack(((1-u)*lo+u*hi,mid))
                signed = np.column_stack((.5*(u*hi-(1-u)*lo),(u-.5)*mid))
                result = m@w.T+bias+(signed@a.T)@b.T+(u-.5)*d
                np.testing.assert_allclose(result,(1-u)*y[i]+u*y[i+1],atol=1.e-6)

    def test_shader_bindings(self):
        packed = {i:c.project(self.h,self.G,i)[2] for i in (2,3)}
        bufs = sh.buffers(bytes(162),self.bits,packed)
        for a in sh.VARIANTS:
            src = sh.compute(a,128,128)
            self.assertNotIn('y[9]',src if a not in (sh.X,sh.B) else '')
            self.assertEqual(src.count('uniform sampler2D'),3 if a=='bc7' else 2 if a==sh.B else 1)
            if a!='bc7':
                self.assertIn('weights['+str(len(bufs[a])//16)+'];',src)
            self.assertIn('if(mode==18)',src)
        self.assertIn('subgroupMin(pending?i:7)',sh.compute('C2_wave',128,128))
        self.assertIn('switch(i)',sh.spatial('C2_static'))
        self.assertIn('weights[165]',sh.spatial('C2_static'))
        self.assertEqual(sh.spatial('bc7'),sh.old.spatial('bc7'))

    def test_mixed_clobber(self):
        uv = np.zeros((128,2))
        pts, idx = t.probes(uv)
        out = np.zeros((len(pts),9))
        out[41*len(idx)+1,2]=.25
        with self.assertRaisesRegex(ValueError,'mixed'):
            t.check_output('C2_wave',out,idx,{},None)

    def test_balanced_viewport(self):
        seq = t.order(t.VIEW,8,27002)
        for col in zip(*seq):
            for tag in t.VIEW:
                self.assertEqual(col.count(tag),2)
        self.assertEqual(len(t.PATTERNS),18)

    def test_no_splicing_and_byte_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ids = {'lf2':{},'exp026':{}}
            for j, arm in enumerate((sh.B,sh.X)):
                k = '0/floor/'+arm
                d = folder/k
                d.mkdir(parents=True)
                (d/'weights.fp16').write_bytes(bytes(162) if arm==sh.B else self.bits)
                (d/'chain0.bc7').write_bytes(bytes(16))
                if arm==sh.B:
                    (d/'chain1.bc7').write_bytes(bytes(16))
                ident = db.identify(d,arm)
                (d/'model.json').write_text(json.dumps(dict(id=ident)))
                for i,cohort in enumerate(ids):
                    ids[cohort][k] = ident if i==j else 'mismatch'
            with patch.object(db,'roots',return_value=[folder]), patch.dict(db.PINS,cohorts=ids):
                with self.assertRaises(ValueError):
                    db.discover([],'auto')
                ids['lf2'][k] = ident
                self.assertEqual(db.discover([],'auto')[0],'lf2')
                (d/'chain0.bc7').write_bytes(bytes(17))
                with self.assertRaises(ValueError):
                    db.discover([],'auto')

    def test_historical_ids(self):
        table = db.PINS['cohorts']
        self.assertEqual(len(table['lf2']),8)
        self.assertEqual(table['lf2'].keys(),table['exp026'].keys())
        self.assertEqual(len(set(table['lf2'].values())|set(table['exp026'].values())),16)
        run.check_controls(db.PINS['controls'])
        self.assertFalse(any(run.difference(db.PINS['controls']).values()))

    def test_counters(self):
        self.assertEqual(run.counters(None)['status'],'not_collected')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'counter.json'
            rows = [dict(tool='test',version='1',gpu='5060 Ti',tag=t,pattern='ramp',metric='DRAM',
                         unit='bytes',value=1,capture='isolated') for t in sh.BASE]
            path.write_text(json.dumps(rows))
            self.assertEqual(run.counters(path)['status'],'separate_capture')
            path.write_text(json.dumps(rows[:2]))
            with self.assertRaises(ValueError):
                run.counters(path)

    def test_worker_lock_is_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            with run.single_worker(Path(tmp)):
                with self.assertRaisesRegex(RuntimeError,'active'):
                    with run.single_worker(Path(tmp)):
                        self.fail('second process should not enter')
            with run.single_worker(Path(tmp)):
                pass

    def test_archive_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            meta = dict(experiment='EXP-027',protocol=run.protocol(True))
            raw = {'test':1}
            content = p.digest(raw)
            run.save(d/'manifest.json',dict(meta,raw=content,receipt=p.digest([meta,content])))
            run.save(d/'raw.json',raw)
            with self.assertRaisesRegex(ValueError,'protocol changed'):
                run.verify(d,False)
            run.save(d/'raw.json',{'test':2})
            with self.assertRaisesRegex(ValueError,'archive hash'):
                run.verify(d,True)

    def test_data_rejects_bad_timing_or_port(self):
        meta = {'protocol':run.protocol(True)}
        n = meta['protocol']['probes']*42+1536
        rows = [dict(mode=m,rank=k,uniform_core_max_abs=0,rms_all41=0)
                for m in ('hold_left','hold_right','fit_both') for k in (1,2,3,4,8)]
        screen = dict(edges={k:dict(candidates=rows) for k in ('01','23','45')},
                      chain={'2':dict(fp16=744,bytes=2640,core_error=0,ubo='r2'),
                             '3':dict(fp16=778,bytes=2672,core_error=0,ubo='r3')})
        dims = {'bc7':0,'b0_full':336,'V3':1216,'V4':1216,'V5':832,'C3_static':2672}
        arms = {}
        for tag in sh.VARIANTS:
            arms[tag] = dict(uniform_bytes=dims.get(tag,2640 if tag in sh.CHAIN else 2432),
                shader_sha=run.sha(sh.compute(tag,n,128).encode()),seam_p99=[0]*6,mixed_max=0,
                quality=[[0.]*5 for j in range(41)],port_ok=True,static=dict(half_types=1),
                packed_sha='r3' if tag=='C3_static' else 'r2')
        timings = [[0,j,a,1] for j in range(1,19) for a in t.order(sh.VARIANTS,1,27001)[0]]
        d = dict(screen=screen,gpu_test=dict(driver='vulkan',method='forward_plus',
                 count=n,arms=arms,skipped={},timings=timings))
        run.verify_rd(d,meta)
        timings[5][3] = 0
        with self.assertRaisesRegex(ValueError,'timestamps'):
            run.verify_rd(d,meta)
        timings[5][3] = 1
        arms['C2_dynamic']['quality'][8][0]=.009
        with self.assertRaisesRegex(ValueError,'port'):
            run.verify_rd(d,meta)

    def test_protocol(self):
        spec = run.protocol(False)
        self.assertEqual(spec['probes'],4096)
        self.assertEqual(spec['viewport']['frames'],300)
        self.assertEqual(spec['compute']['width'],2560)
        self.assertFalse(spec['smoke'])
        self.assertNotEqual(spec,run.protocol(True))


if __name__=='__main__':
    unittest.main()
