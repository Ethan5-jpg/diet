import unittest
import numpy as np
import pe_lag as lag


class Lag(unittest.TestCase):
    def test_lag(self):
        rng=np.random.default_rng(7842)
        n=480
        base=np.c_[np.ones(n),rng.normal(size=n)]
        g=np.arange(n)//2
        x=rng.normal(size=(n,4,2))
        m=rng.normal(size=(n,4,2))
        m[:,2,1]+=x[:,1,0]*.7
        m[:,1,1]+=x[:,2,1]*m[:,3,0]*1.5
        x[:5,2,0]=np.nan
        d=rng.integers(0,2,n)
        w=lag.analyze(base,base,x,m,g,g>30,d)
        self.assertEqual([len(q) for q in w.values()],[96,24,24])
        self.assertGreater(w["track"]["all_fiber.adolescentis.remote"]["beta"],.4)
        a=w["interaction"]["hot_weight.rectale.bromii"]
        self.assertLess(a["holm"],.001)
        self.assertEqual(a["n"],n-5)
        for k in ("fiber.triad.","all_fiber.adolescentis."):
            a,b,c=[w["track"][k+i]["beta"] for i in ("remote","reverse","contrast")]
            self.assertAlmostEqual(a-b,c)
