import unittest
import numpy as np
import gdecompose as d


class TestComponents(unittest.TestCase):
    def test_projection(self):
        rng=np.random.default_rng(97)
        src=rng.normal(size=(520,8))
        q=rng.normal(size=(100,8))
        y=rng.normal(size=(520,3))
        src[:10,2]=np.nan
        q[-7:,1]=np.nan
        t=d.ridge(src,y,q)[:,:,0]
        blocks=d.group_indices(["bread","cereal","bread3","cereal1","cereal2","cereal3","cereal4","fruit"])
        c=np.c_[np.ones(len(q)),rng.normal(size=len(q))]
        m=rng.normal(size=(len(q),2))
        x=d.p.io.dosage(t.sum(1))
        outcome=x*m[:,1]+.25*rng.normal(size=len(q))
        b=d.f.fit(c,x,m,np.arange(len(q)),outcome)
        for j,k in enumerate(("E","B")):
            parts=d.decompose(c,m,outcome,t,j,blocks)
            self.assertAlmostEqual(sum(r["part"] for r in parts.values()),b[k]["beta"])
