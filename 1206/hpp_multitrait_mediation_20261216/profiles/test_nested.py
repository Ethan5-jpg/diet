import unittest
from itertools import permutations
import numpy as np
import nested as n


class TestNested(unittest.TestCase):
    def test_all_2880_orderings(self):
        r=np.random.default_rng(145)
        t=r.normal(size=(16,16,2))
        values=np.zeros((4,2))
        totals=np.zeros((5,2))
        for outer in permutations(range(5)):
            for inner in permutations(range(4)):
                i,j=0,0
                for k in outer:
                    start=t[i,j]
                    if k==4:
                        for b in inner:
                            next_j=j|(1<<b)
                            values[b]+=t[i,j]-t[i,next_j]
                            j=next_j
                    else:
                        i|=1<<k
                    totals[k]+=start-t[i,j]
        x,y=n.nested(t)
        np.testing.assert_allclose(x,values/2880,atol=1.e-10)
        np.testing.assert_allclose(y,totals/2880,atol=1.e-10)

    def test_sign_and_completeness(self):
        z=np.array([-1.,1.,2.,-4.])
        x=np.array([sum(z[k] for k in range(4) if i&(1<<k)) for i in range(16)])
        t=np.ones((16,16))*x
        a,b=n.nested(t)
        np.testing.assert_allclose(a,-z)
        np.testing.assert_allclose(b[:4],0.)
        self.assertAlmostEqual(b[-1],-z.sum())
        with self.assertRaisesRegex(ValueError,"incomplete"):
            n.nested(t[:-1])
        out,b=n.contrasts(t)
        self.assertAlmostEqual(out["fiber_vs_carb"],2.)
        self.assertAlmostEqual(out["last_fiber"],1.)
