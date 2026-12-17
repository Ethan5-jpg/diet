import unittest
import pe_wild as w
import pe_scope as s
import pe_stats as st
import numpy as np


class Tests(unittest.TestCase):
    def test_null_draws(self):
        rng=np.random.default_rng(929876)
        n=143
        g=np.arange(n)//2
        x,z,y=rng.normal(size=(3,n))
        d=rng.integers(0,2,n)
        c=np.c_[np.ones(n),rng.normal(size=n)]
        weights=2*rng.integers(0,2,size=(500,g.max()+1))-1
        weights[0]=1
        obs,samples=w.run(c,x,d,z,y,g,weights)
        a,b,_=st.design(c,x,d,z)
        u=st.residual(np.c_[a,b],y)
        self.assertAlmostEqual(abs(obs["t"]),samples[0])
        for j in (1,5,388,499):
            v=st.single(c,x,d,z,u*weights[j,g],g)[0]["gap"]
            self.assertAlmostEqual(abs(v["beta"]/v["se"]),samples[j])

    def test_overlapping_grids(self):
        h={"a":{"x":{"p":.01},"y":{"p":.01}},"b":{"x":{"p":.03}}}
        ans=s.pool(h,[.45,.80])
        self.assertAlmostEqual(ans["a.x"]["grid"],.03)
        self.assertAlmostEqual(ans["a.y"]["expanded"],.05)
        self.assertAlmostEqual(ans["b.x"]["expanded"],.09)
