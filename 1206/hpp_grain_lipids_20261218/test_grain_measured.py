import unittest
import numpy as np
import grain_measured as m


class MeasuredTest(unittest.TestCase):
    def test_common_signal(self):
        rng=np.random.default_rng(115)
        x=rng.normal(size=(220,2))
        x[:,1]=.7*x[:,0]+x[:,1]
        y=np.c_[x[:,0],x[:,1]]+.2*rng.normal(size=(220,2))
        r=m.checkset(np.ones((220,1)),y,np.arange(220)//2,x[:,[1]],x[:,[0]],["key"])["key"]
        self.assertEqual(r["nf"],110)
        self.assertGreater(r["taxa"]["E"]["observed_given_pred"]["beta"],.9)
        self.assertLess(abs(r["taxa"]["E"]["pred_given_observed"]["beta"]),.1)
        self.assertLess(r["taxa"]["B"]["difference"]["beta"],0)
        self.assertGreater(r["taxa"]["E"]["difference"]["ci"][0],0)
