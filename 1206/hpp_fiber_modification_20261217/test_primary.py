import unittest
import interaction_stats as st
import panels as pa
import primary
import numpy as np


class TestProduct(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(521)
        g=np.arange(264)//2
        c=np.column_stack([np.ones(len(g)),r.normal(size=len(g))])
        x,m=r.normal(size=(2,len(g)))
        y=.2*x-.3*m+.55*x*m+c[:,1]+r.normal(size=len(g))+.35*r.normal(size=132)[g]
        self.args=c,x,m,y,g

    def test_direct_ols(self):
        c,x,m,y,g=self.args
        d=np.column_stack([c,x,m,x*m])
        a=np.linalg.inv(d.T@d)
        b=a@d.T@y
        e=y-d@b
        z=np.stack([d[g==i].T@e[g==i] for i in range(132)])
        cov=(a@(z.T@z)@a)*132/131*263/259
        res=st.product(c,x,m,y,g)
        self.assertAlmostEqual(res["beta"],b[-1],11)
        self.assertAlmostEqual(res["se"],np.sqrt(cov[-1,-1]),11)
        self.assertAlmostEqual(res["high"]["beta"]-res["low"]["beta"],res["slope_gap"])
        r=y-d[:,:-1]@np.linalg.lstsq(d[:,:-1],y,rcond=None)[0]
        self.assertAlmostEqual(res["partial_r2"],1-e@e/(r@r))
        self.assertGreater(res["ci"][0],0.)

    def test_score_and_reference(self):
        c,x,m,y,g=self.args
        r=st.product(c,x,m,y,g,draws=199)
        z=st.product(np.c_[c,c],x+1,m-2,y,g,draws=199)
        self.assertAlmostEqual(r["beta"],z["beta"])
        self.assertAlmostEqual(r["low"]["beta"],z["low"]["beta"])
        self.assertEqual(r["score_p"],z["score_p"])

    def test_alias(self):
        c,x,m,y,g=self.args
        with self.assertRaises(ValueError):
            st.product(c,x,x,y,g)

    def test_pair_and_family(self):
        c,x,m,y,g=self.args
        a=pa.Panel("serum",g,dict(basic=c,full=np.c_[c,c]),np.c_[x,m,y,np.sin(x+m)],np.c_[m+.1*x*y,y],
                   np.c_[m+.1*x*y],g)
        # Replace an exact endpoint copy before checking full joint models.
        a.raw[:,2]=y+.8*x*m+np.sin(m)
        old=primary.DRAWS
        try:
            primary.DRAWS=29
            res=primary.run_one(a)
        finally:
            primary.DRAWS=old
        self.assertEqual(len(res["rows"]["linear"]["score"]),4)
        self.assertEqual(res["nf"],132)
        with self.assertRaises(ValueError):
            primary.review({"serum":res})


if __name__=="__main__":
    unittest.main()
