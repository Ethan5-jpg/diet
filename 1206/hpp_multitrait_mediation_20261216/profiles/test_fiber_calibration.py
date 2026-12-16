import unittest
import fiber_calibration as cal
import numpy as np


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(92)
        self.x=rng.normal(size=(450,24))
        self.y=self.x[:,0]+self.x[:,1]+2*self.x[:,12]+.2*rng.normal(size=450)

    def test_residual(self):
        x=self.x
        y=cal.calibrate(x,self.y,x)
        self.assertLess(abs(y[:,4].mean()),1.e-10)
        self.assertTrue(np.allclose(x[:,:4].T@y[:,4],0))
        self.assertGreater(np.std(y[:,4]),.1)
        shifted=cal.calibrate(x,self.y+2,x)
        self.assertTrue(np.allclose(shifted[:,:4],y[:,:4]+2))
        self.assertTrue(np.allclose(shifted[:,4],y[:,4]))

    def test_gain(self):
        x,y=self.x,self.y
        u=cal.calibrate(x[:230],y[:230],x[230:])
        stats=cal.metrics(y[230:],u,x[230:])
        self.assertGreater(stats["gain_seven"],0)
        self.assertGreater(stats["partial"],.85)
        self.assertAlmostEqual(stats["gain_four"],stats["panel"]-stats["four"])
        self.assertTrue(np.allclose(u[:10],cal.calibrate(x[:230],y[:230],x[230:240])))

    def test_draws(self):
        x,y=self.x,self.y
        args=[(x[:250],y[:250],np.arange(250)//2),(x[250:],y[250:],np.arange(200))]
        stats=cal.bootstrap(*args,draws=39)
        self.assertEqual(stats,cal.bootstrap(*args,draws=39))
        self.assertLessEqual(stats["gain_tg"]["limits"][0],stats["gain_tg"]["ci"][0])
        self.assertGreaterEqual(stats["gain_four"]["limits"][1],stats["gain_four"]["ci"][1])
