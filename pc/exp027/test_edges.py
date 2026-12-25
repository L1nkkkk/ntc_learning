"""Run: python -m unittest -v test_edges  (NumPy only)."""
import unittest
import numpy as np
import rank_edges as re

class Screening(unittest.TestCase):
    def setUp(self):
        rng=self.rng=np.random.default_rng(19)
        self.h=re.unpack((.17*rng.normal(size=410)).astype('<f2').tobytes())
        self.ff=[rng.normal(size=(256,4)) for j in range(6)]
        self.x=re.inputs(self.ff)
        self.G=re.moments(self.x)

    def test_shared_permutation(self):
        self.assertLess(re.uniform_core_error(self.ff,self.h),1e-12)

    def test_center_pair_affected(self):
        approx,_,_=re.approx(self.h,2,2,'hold_left',self.G)
        self.assertTrue(np.allclose(self.h[[0,1,2,5]],approx[[0,1,2,5]]))
        self.assertTrue(np.allclose(approx[4]-self.h[4],approx[3]-self.h[3]))
        self.assertGreater(np.linalg.norm(approx[3]-self.h[3]),.01)
        self.assertLessEqual(np.linalg.matrix_rank((approx[3]-approx[2])[:,:8],tol=1e-9),2)

    def test_all_breaks_and_independent_loss(self):
        for edge in re.EDGES:
            for rank in (1,2,3,4,8):
                errs=[]
                for mode in ('hold_left','hold_right','fit_both'):
                    cand,_,theory=re.approx(self.h,edge,rank,mode,self.G)
                    diff=re.endpoint(self.x,cand)-re.endpoint(self.x,self.h)
                    actual=np.mean([np.mean(re.interpolate(diff,k)**2) for k in range(41)])
                    self.assertAlmostEqual(actual,theory,places=11)
                    errs.append(actual)
                    if rank==8:
                        self.assertLess(np.max(abs(self.h-cand)),1e-10)
                self.assertLessEqual(errs[-1],min(errs[:2])+1e-12)

    def test_deficient_input(self):
        ff=[np.zeros_like(a) for a in self.ff]
        for a in ff:
            a[:,:2]=1
            a[:,2]=self.rng.normal(size=len(a))
        G=re.moments(re.inputs(ff))
        for i in re.EDGES:
            for mode in ('hold_left','hold_right','fit_both'):
                out,_,_=re.approx(self.h,i,8,mode,G)
                self.assertLess(np.max(abs(out-self.h)),1e-10)

    def test_nonmatching_footprint(self):
        # Only the F2 contribution in z2 changes. z1=(F0,F1), z2=(F2,F1).
        fa=self.ff
        fb=[self.rng.normal(size=f.shape) for f in fa]
        avg=[(a+b)*.5 for a,b in zip(fa,fb)]
        hybrid=avg.copy()
        hybrid[2]=self.rng.normal(size=fa[2].shape)
        y=lambda z:re.interpolate(re.endpoint(re.inputs(z),self.h),12)
        self.assertTrue(np.allclose(y(avg),(y(fa)+y(fb))/2))
        self.assertTrue(np.allclose(y(hybrid)-y(avg),.5*(hybrid[2]-avg[2])@self.h[2,:,:4].T))

if __name__=='__main__':
    unittest.main()
