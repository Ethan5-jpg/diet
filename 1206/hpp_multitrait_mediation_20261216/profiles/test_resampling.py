from unittest import TestCase
import resampling as r
import numpy as np
from test_sweep import cohort


class Relearning(TestCase):
    def test_projections(self):
        n=510
        d,_=cohort(n,144)
        gen=np.random.default_rng(17)
        d["cv_fold"]=(np.arange(n)//2)%5
        ab=gen.lognormal(size=(n+55,39))
        ab[ab<.09]=0
        ab=ab/ab.sum(1,keepdims=True)
        c=r.confounders(d,np.ones(n,bool))
        obs=(ab[:n]>0).astype(np.float32).T
        logs=np.log(ab+r.EPS).T
        values=d[r.X].to_numpy(float)
        control=d[r.NAMES].to_numpy(float)
        tr,te=np.arange(n),np.arange(n,n+55)
        a,k=r.ridge(logs,obs,c,values,tr,te)
        b,count=r.ridge(logs,obs,c,values,tr,te,control)
        for i,x in enumerate(r.X):
            sel,w,_=r.m.train(d,ab[:n],x,186,directions=1)
            self.assertEqual(k,count)
            self.assertEqual(len(sel),k)
            direct=r.m.clr(ab[te],sel)@w[:,:4]
            np.testing.assert_allclose(b[:,i],direct,atol=1.e-9)
            np.testing.assert_allclose(r.zscore(a[:,i]),r.zscore(direct[:,0]),atol=1.e-9)
        y=gen.normal(size=(n,14))
        yy=gen.normal(size=(len(te),14))
        y[0]=np.nan
        yy[3]=np.nan
        u=(logs,obs,c,values,control,d.cv_fold.to_numpy(),np.ones(n,bool),np.ones(n,bool),
           y,yy,d[r.s.FOLD].to_numpy(float))
        original,z,k=r.full_train(u,tr)
        self.assertTrue(np.isnan(original[3][3]).all())
        self.assertEqual(np.isfinite(original[3]).sum(),108)
        np.testing.assert_allclose(a,original[0])
        ids=r.resample(np.arange(n)//2,gen)
        fold=d.cv_fold.to_numpy()[ids]
        _,v,_=r.full_train(u,ids)
        values[d.cv_fold==3,0]+=100
        _,w,_=r.full_train(u,ids)
        np.testing.assert_allclose(w[fold==3],v[fold==3],atol=1.e-10)
        self.assertGreater(np.max(np.abs(w-v)),1.e-3)

    def test_pairing(self):
        n=501
        gen=np.random.default_rng(165)
        c=np.column_stack([np.ones(n),gen.normal(size=(n,4))])
        x,z,y=gen.normal(size=n),gen.normal(size=(n,4)),gen.normal(size=(n,2))
        v=r.products(c,x,z,y)
        for i in range(2):
            a,b=r.m.parallel(r.orthogonal(c),r.zscore(r.clipped(x)),r.zscore(r.clipped(z)),
                             r.zscore(r.clipped(y[:,i])))
            np.testing.assert_allclose(a[2],v[:,i])
        valid=np.ones(n,bool)
        data=(c,x,y[:,0],y[:,1],valid)
        o=r.eval_time(data,z,np.arange(n))
        v,sc=r.tp.clocks(r.pd.DataFrame({"past_tg":y[:,0],"future_tg":y[:,1]}),"tg")
        rows=r.tp.fit(c,r.zscore(r.clipped(x)),r.zscore(r.clipped(z[:,1])),v,np.arange(n),sc)
        for k in o:
            self.assertAlmostEqual(rows[r.tp.STAGES.index(k)][0][2],o[k])

    def test_uneven_overlap(self):
        n=830
        gen=np.random.default_rng(85)
        c=np.column_stack([np.ones(n),gen.normal(size=(n,4)),np.arange(n)%2])
        def m(k):
            return gen.normal(size=(n,k))
        flags={"same": (np.arange(n)%2==0)|(np.arange(n)<12),
               "primary":np.ones(n,bool),"history":np.ones(n,bool)}
        v=(c,c,m(3),m(2),m(2),m(1)[:,0],flags)
        q=(m(2),m(2),m(8).reshape(n,2,4),m(2))
        self.assertIn("fiber_difference",r.eval_overlap(v,q,np.arange(n)))
        self.assertNotIn("fiber_difference",r.eval_role(v,q,np.arange(1,n,2)))
        self.assertTrue(np.isfinite(list(r.eval_overlap(v,q,np.arange(n)).values())).all())
