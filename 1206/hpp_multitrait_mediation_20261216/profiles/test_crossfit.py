import unittest
from contextlib import redirect_stdout
from io import StringIO
import crossfit as c
from test_sweep import cohort
import numpy as np
import pandas as pd


class Cross(unittest.TestCase):
    def test_training_folds(self):
        gen=np.random.default_rng(151)
        d,_=cohort(510,551)
        d["cv_fold"]=(np.arange(len(d))//2)%5
        a=gen.lognormal(size=(len(d),39))
        a/=a.sum(1,keepdims=True)
        d.loc[[2,3],"sodium"]=np.nan
        z,info=c.oof(d,a,"upf",91)
        self.assertEqual(sum(r["test"] for r in info),len(d))
        self.assertEqual(sum(r["train"] for r in info),4*(len(d)-2))
        test=d.cv_fold.eq(1)
        d.loc[test,"upf"]+=20.
        r,_=c.oof(d,a,"upf",91)
        np.testing.assert_allclose(z[test],r[test],atol=1.e-12)
        self.assertGreater(abs(z[~test]-r[~test]).max(),1.e-4)
        d.loc[0,"cv_fold"]=3
        with self.assertRaisesRegex(ValueError,"family folds"):
            c.oof(d,a,"upf",91)

    def test_matrix(self):
        gen=np.random.default_rng(591)
        v=gen.normal(size=(320,len(c.TARGETS),len(c.m.CORE)))
        r=c.comparisons(v)
        expected=np.stack([c.comparisons(k) for k in v])
        np.testing.assert_allclose(r,expected)
        np.testing.assert_allclose(r[:,-2,0],v[:,2,1]-v[:,3,2])
        np.testing.assert_allclose(r[:,-1,1],v[:,3,1]+v[:,2,2])
        q=c.orthogonal(np.column_stack([np.ones(320),gen.normal(size=(320,4))]))
        w=c.zscore(gen.normal(size=(320,10)))
        x,z,y=w[:,0],w[:,1:5],w[:,5:]
        p,u=c.cross(q,x,z,y)
        for j in range(4):
            b,e=c.a.associations(q,np.column_stack([x,z[:,j],y]))
            np.testing.assert_allclose(p[:,:,j],b,atol=1.e-10)
            np.testing.assert_allclose(u[:,:,:,j],e,atol=1.e-10)

    def test_targets(self):
        gen=np.random.default_rng(171)
        d,_=cohort(650,141)
        t,_=cohort(407,93)
        t["role"]="reserved"
        raw=lambda n:pd.DataFrame(gen.normal(size=(n,14)),columns=["lipid:"+str(j) for j in range(14)])
        y,yy=raw(len(d)),raw(len(t))
        yy.iloc[0,0:5]=np.nan
        scores=lambda n:{x:gen.normal(size=(n,4)) for x in c.m.DIETS}
        targets,f,meta=c.refit(d,y,yy,scores(len(d)))
        self.assertEqual(meta["training"],len(d))
        self.assertEqual(meta["lipids"],14)
        self.assertTrue(np.isnan(targets["fiber"][0]).all())
        with redirect_stdout(StringIO()):
            result=c.run("reserved",t,scores(len(t)),targets,f,608)
        self.assertEqual(result["n"],len(t)-1)
        self.assertEqual(result["tests"],28)
        self.assertGreater(result["critical"],1.96)
