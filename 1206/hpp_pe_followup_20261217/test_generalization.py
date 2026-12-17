import unittest
from unittest.mock import patch
import pe_generalization as cv
import numpy as np
import pe_variation as weekly


class Generalization(unittest.TestCase):
    def test_selection(self):
        rng=np.random.default_rng(4403)
        n=172
        c=np.c_[np.ones(n),rng.normal(size=n)]
        d=rng.integers(0,2,n)
        g=np.arange(n)//2
        x=rng.normal(size=n)
        z=rng.normal(size=n)
        y=x*z*d+rng.normal(size=n)*.01
        foods={"a":x,"b":rng.normal(size=n)}
        axes={"m":rng.normal(size=n),"triad":z}
        tr=cv.cv.folds(g,445)!=0
        examples,first=cv.select(c,foods,axes,d,y,g,tr,"a")
        _,second=cv.select(c,foods,axes,d,np.where(tr,y,1.e5*rng.normal(size=n)),g,tr,"a")
        self.assertEqual(first,second)
        baseline=cv.transfer(c,x,x,z,d,tr)
        for a,b in baseline.values():
            self.assertTrue(np.allclose(a,examples["triad"][0]))
            self.assertTrue(np.allclose(b,examples["triad"][1]))
        with patch.object(cv.sc,"SEEDS",[303]),patch.object(cv.ps,"DRAWS",31):
            results=cv.run(c,d,y,g,foods,axes,"a")
        self.assertEqual(sum(results["selection"]["select_pair"].values()),5)
        self.assertEqual(results["rows"]["triad.1.0"]["evaluations"],n)

    def test_alternative(self):
        rng=np.random.default_rng(4404)
        n=330
        d=rng.integers(0,2,n)
        x,z,w,u=rng.normal(size=(4,n))
        w+=d
        y=x*z*(d-.6*w)+.02*u
        h=weekly.weekly(np.ones((n,1)),x,d,z,y,w,np.arange(n))
        self.assertAlmostEqual(h["history_adjusted"]["beta"],1.,delta=.01)
        self.assertAlmostEqual(h["weekly_adjusted"]["beta"],-.6,delta=.01)
