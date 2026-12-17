import unittest
import numpy as np
import pe_precision_check as f


class TailCheck(unittest.TestCase):
    def test_separate_design_and_random_signs(self):
        rng=np.random.default_rng(317)
        n=117
        c=np.c_[np.ones(n),rng.normal(size=(n,5))]
        d=np.arange(n)%3==1
        g=np.arange(n)//2
        x,z,y=rng.normal(size=(3,n))
        u=x*z
        w=np.c_[c,c*d[:,None],x,d,x*d,z,z*d,u*(1-d)]
        op=f.hp.operator(w,u*d,y,g)
        nf=int(g.max()+1)
        full=op,np.arange(nf),1.75
        small=f.compress(full,np.unique(g[d]))
        s=rng.choice([-1,1],size=(270,nf))
        np.testing.assert_allclose(f.hp.draw_t(op,s),f.hp.draw_t(small[0],s[:,small[1]]),atol=1.e-10)
        seed=12182
        a=f.sample(small,6700,seed)
        r=np.random.default_rng(seed)
        raw=[2*r.integers(0,2,(k,len(small[1])),dtype=np.int8)-1 for k in (4096,2604)]
        self.assertEqual(a,sum(abs(f.hp.draw_t(small[0],np.vstack(raw)))>=1.75))

    def test_intervals_include_boundaries(self):
        x=np.array([0,4,10])
        a,b=f.limits(x,10,.01)
        self.assertEqual(a[0],0)
        self.assertEqual(b[-1],1)
        rows={str(j):dict(hits=int(h),draws=10) for j,h in enumerate(x)}
        r=f.summarize(rows,"0",17,99999,5)
        self.assertLess(r["single_mc"][0],r["wild"])
        self.assertGreater(r["single_mc"][1],r["wild"])
        self.assertEqual(r["definite"],1)
