import unittest
import serum_transport as p
import numpy as np


class AssayComparison(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(48)
        def panel(n):
            c=np.column_stack([np.ones(n),rng.normal(size=n)])
            z=rng.normal(size=(n,2))
            z[:,1]+=.4*z[:,0]
            l=rng.normal(size=n)+z[:,1]
            return np.arange(n),[c,np.column_stack([c,rng.normal(size=(n,2))])],z,l
        self.panels=[panel(121),panel(150)]
        self.train=(rng.normal(size=(96,9)),rng.normal(size=96),np.arange(96))
        self.y=rng.normal(size=121)
        self.w=rng.normal(size=(150,9))

    def test_order(self):
        g,c,z,l=self.panels[0]
        pa=p.estimate(c[0],z,l,self.y)
        self.assertAlmostEqual(pa["all"],pa["strict"])
        l[:20]=np.nan
        pb=p.estimate(c[0],z,l,self.y)
        self.assertAlmostEqual(pb["all"],pa["all"])
        ref=p.estimate(c[0][20:],z[20:],l[20:],self.y[20:])
        for k in ("strict","both","outcome"):
            self.assertAlmostEqual(ref[k],pb[k])

    def test_intermediate(self):
        _,c,z,l=self.panels[0]
        r=p.estimate(c[0],z,l,self.y)
        x,u,y,w=p.zscore(p.clipped(np.column_stack([z,self.y,l]))).T
        d=np.column_stack([c[0],x,w])
        a=np.linalg.lstsq(d,u,rcond=None)[0][-2]
        b=np.linalg.lstsq(np.column_stack([d,u]),y,rcond=None)[0][-1]
        self.assertAlmostEqual(r["both"],a*b)
        self.assertAlmostEqual(r["outcome"],r["a"]*b)

    def test_calibration_only_affects_surrogate(self):
        args=[self.train,self.panels,self.y,self.w]
        idx=[np.arange(n) for n in (96,121,150)]
        tab=p.calc(*args,idx)
        idx[0]=idx[0][::2]
        other=p.calc(*args,idx)
        for k in tab:
            if k.startswith("measured"):
                self.assertEqual(tab[k],other[k])
        self.assertNotAlmostEqual(tab["nmr.basic.all"],other["nmr.basic.all"])

    def test_reproducible(self):
        args=[self.train,self.panels,self.y,self.w,31]
        stats,both=p.run(*args)
        self.assertEqual((stats,both),p.run(*args))
        self.assertEqual(len(both),len(p.SPECS)*len(p.TARGETS))
        for k,n in both.items():
            self.assertLessEqual(n,min(stats[key+"."+k]["positive"] for key in p.NAMES))


if __name__=="__main__":
    unittest.main()
