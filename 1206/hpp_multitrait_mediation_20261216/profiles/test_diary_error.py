from unittest import TestCase
import numpy as np
import pandas as pd
import diary_error as u
from test_contrast_boot import synthetic
from paths import zscore,orthogonal


class ErrorSensitivity(TestCase):
    def test_correlated_measurement_errors(self):
        r=np.random.default_rng(314)
        n=50000
        def error():
            a,b=r.normal(size=(2,n))
            return np.column_stack([a,.65*a+.7*b])
        food=r.normal(size=(n,2))
        m=.18*food[:,0]+.55*food[:,1]+r.normal(size=n)
        end=zscore(np.column_stack([m,.35*m+r.normal(size=n),-.2*m+r.normal(size=n)]))
        q=orthogonal(np.ones((n,1)))
        true,corrected,rel=u.moment(q,food,food,end)
        np.testing.assert_allclose(true,corrected)
        np.testing.assert_allclose(rel,1.)
        a,b=food+error(),food+error()
        obs,adj,ratio=u.moment(q,a,b,end)
        self.assertGreater(np.linalg.norm(obs-true),.07)
        np.testing.assert_allclose(adj,true,atol=.021)
        np.testing.assert_allclose(u.moment(q,b,a,end)[1],adj)
        self.assertTrue((ratio<.8).all())

    def test_nonpositive_covariance_not_silently_repaired(self):
        r=np.random.default_rng(3772)
        q=orthogonal(np.ones((500,1)))
        noise=r.normal(size=(500,2))
        point=u.moment(q,noise,-noise+r.normal(size=(500,2))*.2,zscore(r.normal(size=(500,3))))
        self.assertTrue(np.isnan(point[1]).all())
        self.assertTrue((point[2]<0).all())

    def test_diary_order_and_units(self):
        d=pd.DataFrame({"days":[5,6,7]})
        t=pd.DataFrame({u.PID:np.repeat(np.arange(3),d.days.to_numpy()),
                        "date":np.arange(18),"UPF_lower_pp":np.arange(18,dtype=float),
                        "UPF_upper_pp":np.arange(18,dtype=float)+2,"density":np.arange(18,dtype=float)})
        z=u.blocks(d,t)
        self.assertTrue(np.isnan(z[0]).all())
        np.testing.assert_allclose(z[2,0,0,:,0],[12.,16.])
        np.testing.assert_allclose(z[2,1,1,:,0],[15.,16.])
        np.testing.assert_allclose(z[2,1,1,:,1],[-13.,-14.])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            u.blocks(d,pd.concat([t,t]))

    def test_replay_and_family_draws(self):
        tr,d,ab,raw=synthetic()
        data=u.cb.bundle(tr,d,ab,raw)
        a,hold,take=u.co.ct.projections(data,d)
        r=np.random.default_rng(725)
        x=d[u.cb.FIELDS].to_numpy()
        diary=np.stack([x[:,[i,2]]*[1.,-1.] for i in (0,1)],axis=1)
        diary=diary[:,None,:,None,:]+r.normal(size=(len(d),2,2,2,2))*.2
        diary[::11]=np.nan
        point,diag,meta=u.draw(data,diary,0)
        h=pd.DataFrame({"tg":r.normal(size=len(d)),"glu":r.normal(size=len(d))},index=d.index)
        ref={k:u.co.analyze(d,(a,hold,take),h,k,None,123,reps=99) for k in u.s.EVAL}
        u.replay(point,meta,{"results":ref})
        self.assertGreater(meta["reserved"][0],meta["reserved"][1])
        self.assertEqual(len(diag),8)
        first=np.stack(list(u.draw(data,diary,35)[0].values()))
        np.testing.assert_array_equal(first,np.stack(list(u.draw(data,diary,35)[0].values())))
        cube=np.stack(list(point.values()))+r.normal(size=(250,20,2,3))*.02
        reliability=np.tile(np.stack(list(diag.values())),(250,1,1))
        out=u.summary(point,diag,cube,reliability)
        self.assertEqual(out["contrasts"],60)
        cube[:4,0,1,2]=np.nan
        self.assertNotIn("results",u.summary(point,diag,cube,reliability))
