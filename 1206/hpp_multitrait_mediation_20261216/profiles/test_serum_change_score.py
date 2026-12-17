import unittest
import serum_change_score as p
import numpy as np


class ChangeProjection(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(138)
        self.g=np.repeat(np.arange(80),2)
        self.gt=np.arange(95)
        self.x,self.y=rng.lognormal(size=(2,len(self.g),14))
        self.z=rng.lognormal(size=(len(self.gt),14))
        logs,obs=p.transform(self.x,self.y,self.z)
        signal=(logs[0,:160]-logs[1,:160])[:,None]
        c=np.column_stack([np.ones(160),rng.normal(size=(160,2))])
        self.train=logs,obs,c,rng.normal(size=(160,4)),signal
        self.test=rng.normal(size=(95,4))
        self.designs={"scheduled":np.ones((95,1))}

    def test_swap(self):
        log,obs=p.transform(self.y,self.x,self.z)
        np.testing.assert_allclose(log[:,:160],-self.train[0][:,:160])
        np.testing.assert_allclose(log[:,160:],self.train[0][:,160:])
        np.testing.assert_allclose(obs,self.train[1])

    def test_no_test_label_leak(self):
        fit,held=np.arange(120),np.arange(120,160)
        a,n=p.project(self.train,fit,held,"cochange")
        self.train[-1][held]=1000.
        self.train[-2][held]=1000.
        r,k=p.project(self.train,fit,held,"cochange")
        self.assertEqual(n,k)
        np.testing.assert_allclose(a,r)

    def test_cross_validation(self):
        results=p.validation(self.train,self.g)
        for key in p.DIETS:
            self.assertGreater(min(results[key]),.8)
            self.assertEqual(len(results[key]),10)

    def test_family_refit(self):
        rows=p.refit(self.train,self.g,self.test,self.designs,self.gt,15)
        for key in p.DIETS:
            prefix=key+".scheduled."
            f=lambda term:rows[prefix+term]["value"]
            self.assertAlmostEqual(f("change"),f("follow")-f("prior"))
            self.assertAlmostEqual(f("follow"),f("a")*f("b"))


if __name__=="__main__":
    unittest.main()
