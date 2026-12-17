import unittest
import numpy as np
import paired_diet as pdiet


class Survey(unittest.TestCase):
    def test_no_leakage(self):
        r=np.random.default_rng(8209)
        x=r.normal(size=(110,2,9))
        x[:,:,0]=np.nan
        y=x[:,:,2]+.1*r.normal(size=(110,2))
        z=r.normal(size=(11,2,9))
        a,b=pdiet.learners(x,y,z)
        a2,b2=pdiet.learners(x,y,np.concatenate([z,1.e8*z]))
        np.testing.assert_allclose(a,a2[:11])
        np.testing.assert_allclose(b,b2[:11])
        self.assertGreater(np.corrcoef(b,z[:,1,2]-z[:,0,2])[0,1],.92)

    def test_missing_pair(self):
        x=np.arange(45,dtype=float)
        y=x+np.cos(x)
        y[::5]=np.nan
        g=np.arange(len(x))
        out=pdiet.agreement(x,y,g)
        self.assertEqual(out["n"],36)
        self.assertGreater(out["r"],.99)


if __name__=="__main__":
    unittest.main()
