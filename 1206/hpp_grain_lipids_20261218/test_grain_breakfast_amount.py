import numpy as np
import unittest
import grain_breakfast_amount as m


class AmountTest(unittest.TestCase):
    def test_two_parts(self):
        v=np.r_[np.zeros(50),np.arange(1.,38.)]
        q,x=m.component(v)
        self.assertLess(abs(q@x),1.e-9)
        self.assertAlmostEqual(x[v>0].std(ddof=1),1.)
        self.assertAlmostEqual(q.max()-q.min(),1.)
        self.assertTrue(np.all(x[v==0]==0.))
