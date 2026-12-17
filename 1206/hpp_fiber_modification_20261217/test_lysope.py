import unittest
import numpy as np
import lysope_detail as l
import lysope_refit as b
import json


class Candidate(unittest.TestCase):
    def test_transforms(self):
        rng=np.random.default_rng(4)
        v=rng.normal(size=(220,2))
        self.assertNotIn("log",l.targets(v))
        targets=l.targets(np.exp(v))
        for y in targets.values():
            self.assertAlmostEqual(y[:,1].std(ddof=1),1.)
        np.testing.assert_allclose(targets["log"],l.targets(v)["standard"])

    def test_component_product(self):
        rng=np.random.default_rng(507)
        n=450
        v=l.zscore(rng.normal(size=(n,4)))
        x,_,_,z=v.T
        c=np.c_[np.ones(n),rng.normal(size=n)]
        y=.07*x-2*x*z+.1*z+rng.normal(size=n)*.2
        values=b.calculate(c,v,np.c_[rng.normal(size=n),y])
        self.assertAlmostEqual(values["follow.product"],-2.,delta=.05)
        self.assertAlmostEqual(values["follow.mediated_int"],
                               values["follow.a"]*values["follow.product"])
        y[1]=500.
        fit=l.huber(c,x,z,y)
        self.assertTrue(fit["converged"])
        self.assertAlmostEqual(fit["beta"],-2.,delta=.05)
        json.dumps(values,allow_nan=False)


if __name__=="__main__":
    unittest.main()
