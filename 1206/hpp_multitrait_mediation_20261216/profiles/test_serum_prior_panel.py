import unittest
import serum_prior_panel as p
import numpy as np


class PriorPanel(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(190)
        self.z=rng.normal(size=(125,2))
        self.z[:,1]+=.4*self.z[:,0]
        self.c=np.column_stack([np.ones(125),rng.normal(size=(125,3))])
        self.y=rng.normal(size=(125,2,3))
        self.pc=rng.normal(size=(125,10))
        self.g=np.arange(125)

    def test_axes(self):
        x=np.random.default_rng(45).normal(size=(133,22))
        z,a=p.axes(x,x)
        v,b=p.axes(x,x*3)
        self.assertEqual(z.shape,(133,10))
        np.testing.assert_allclose(a,b)
        np.testing.assert_allclose(a,np.cumsum(z.var(0))/x.var(0).sum())
        self.assertFalse(np.allclose(z,v))

    def test_additivity(self):
        w=p.estimates(self.c,self.z,self.y,self.pc)
        for mode in p.MODES:
            for key in ("outcome","both"):
                vals=[w[mode+"."+key+"."+k] for k in p.NAMES]
                self.assertAlmostEqual(sum(vals[:-1]),vals[-1])
        self.assertAlmostEqual(w["none.both.sum"],w["none.outcome.sum"])

    def test_prior_component(self):
        # A prognostic component cancels in the earlier total.
        y=self.y.copy()
        h=self.z[:,1]
        y[:,0,0]=h+self.pc[:,0]
        y[:,0,1]=-y[:,0,0]+self.y[:,0,1]
        y[:,1,0]=y[:,0,0]
        r=p.estimates(self.c,self.z,y,self.pc)
        self.assertGreater(r["total.outcome.tag"],.05)
        self.assertAlmostEqual(r["class.outcome.tag"],0.,places=9)

    def test_boot(self):
        meta=p.run(self.c,self.z,self.y,self.pc,self.g,35)
        vals=lambda k:meta[k]["value"]
        self.assertAlmostEqual(vals("pc10_minus_total.outcome"),
                               vals("pc10.outcome.sum")-vals("total.outcome.sum"))


if __name__=="__main__":
    unittest.main()
