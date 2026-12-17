import unittest
import numpy as np
import pe_spec_rank as a


class Ranking(unittest.TestCase):
    def test_joint_ranks(self):
        rng=np.random.default_rng(9161)
        n=115
        c=np.c_[np.ones(n),rng.normal(size=(n,7))]
        c=np.c_[c,c[:,1]]
        x=rng.normal(size=n)
        d=(rng.random(n)>.5).astype(float)
        z=rng.normal(size=(n,11+3*a.sp.NEAR))
        g=np.arange(n)//2
        y=rng.normal(size=n)*.1-z[:,10]*x*d
        names={k:i for i,k in enumerate(a.p.LABELS)}
        names["triad"]=10
        r,q=a.deletions(c,x,d,z,y,g,names,11)
        for j in range(11):
            v=a.st.single(c,x,d,z[:,j],y,g)[0]["gap"]
            np.testing.assert_allclose(q[j],[v["beta"],v["beta"]/v["se"]])
        self.assertEqual(r["triad"]["range"],[1,1.,1])
        self.assertEqual(r["rectale"]["all_weaker"],len(np.unique(g)))
