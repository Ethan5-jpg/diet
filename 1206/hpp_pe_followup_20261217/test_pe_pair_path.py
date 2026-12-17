import unittest
import numpy as np
import pe_pair_path as f


class MediationCheck(unittest.TestCase):
    def test_combined_measure_and_zero_marginal_modification(self):
        rng=np.random.default_rng(363410)
        n=210
        raw=rng.exponential(.003,(n,3))
        z=f.compress(np.log1p(np.c_[raw.sum(1),raw]/.0001))
        np.testing.assert_allclose(z[:,0],np.log1p(raw[:,[0,2]].sum(1)/.0001))
        x=rng.normal(size=(n,1))
        d=rng.integers(0,2,n).astype(float)
        c=np.c_[np.ones(n),rng.normal(size=n)]
        u=rng.normal(size=n)
        a=np.c_[c,d,x,x*d[:,None]]
        m=.4*x+(u-a@np.linalg.lstsq(a,u,rcond=None)[0])[:,None]
        y=-.3*m[:,0]+.5*x[:,0]+2*d
        for v in (x,np.c_[x,rng.normal(size=(n,2))]):
            h=f.fits(c,d,v,m,c,d,v,m,y)
            self.assertAlmostEqual(h["b"],-.3)
            self.assertAlmostEqual(h["mod"],0.)
            if v.shape[1]==1:
                self.assertAlmostEqual(h["gap"],0.)
                self.assertAlmostEqual(h["common"],-.12)
                self.assertAlmostEqual(h["average"],-.12)

    def test_external_and_internal(self):
        rng=np.random.default_rng(1341)
        def data(n):
            d=rng.integers(0,2,n).astype(float)
            raw=rng.exponential(.005,size=(n,3))
            c=np.c_[np.ones(n),rng.normal(size=(n,3))]
            return dict(x=rng.normal(size=(n,3)),q=rng.normal(size=(n,6)),
                m=np.log1p(np.c_[raw.sum(1),raw]/.0001),d=d,g=np.arange(n)//2,
                c=c,common=c,y=rng.normal(size=(n,2)),y36=rng.normal(size=(n,2)))
        rows=f.evaluate(data(250),data(120),rng)
        self.assertEqual(len(rows),128)
        for k in f.SCENARIOS:
            self.assertAlmostEqual(rows[k+".PE.diff.mod"],rows[k+".PE.RE.mod"]-rows[k+".PE.T.mod"])
