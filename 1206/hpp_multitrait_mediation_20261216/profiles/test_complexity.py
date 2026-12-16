from unittest import TestCase
import numpy as np
import complexity as a
from test_sweep import cohort


class Complexity(TestCase):
    def test_ridge_trace(self):
        rng=np.random.default_rng(714)
        z=rng.normal(size=(530,31))
        z[:,11]=z[:,10]
        G=z.T@z/len(z)
        eig=np.maximum(0,np.linalg.eigvalsh(G))
        goal=6.
        k=a.penalty(eig,goal)
        self.assertGreater(k,1.)
        self.assertAlmostEqual(np.trace(np.linalg.solve(G+k*np.eye(len(G)),G)),goal)
        with self.assertRaisesRegex(ValueError,"feasible"):
            a.penalty(eig,31.)

    def test_projection_and_bounds(self):
        rng=np.random.default_rng(129)
        d,_=cohort(960,7)
        d.loc[500:,"role"]="outside"
        n=len(d)
        c=np.column_stack([np.ones(n),rng.normal(size=(n,3))])
        v=rng.normal(size=(n,24))
        w=rng.normal(size=(n,9))
        x=rng.normal(size=n)
        m=v[:,0]+x+rng.normal(size=n)
        z=np.column_stack([x,rng.normal(size=n),m])
        sub=[rng.choice(24,9,replace=False) for _ in range(8)]
        weights=a.calibration(d.iloc[:500],v[:500],w[:500],c[:500],z[:500],sub)
        p,q=weights[-1]
        self.assertAlmostEqual(p["matched"],q["matched"])
        self.assertEqual(q["penalty"],1.)
        self.assertEqual(weights[2].shape,(24,8))
        data={k:z[500:] for k in a.BOUNDS}
        r=a.run_role(d.iloc[500:],v[500:],w[500:],c[500:],data,
                     {k:weights for k in a.BOUNDS},339,reps=399)
        self.assertEqual(r["contrasts"],16)
        self.assertEqual(len(a.combine({k:r for k in a.s.EVAL})),16)
        for u in r["rows"].values():
            self.assertTrue(u["bounds"][0]<=u["gap"]<=u["bounds"][1])
        for u in r["random"].values():
            self.assertTrue(0<=u["positive"]<=len(sub))

    def test_cross_fitting(self):
        d,_=cohort(900,894)
        d["cv_fold"]=np.arange(len(d))//2%5
        d.loc[600:,"role"]="reserved"
        v=np.random.default_rng(123).lognormal(size=(len(d),14))
        v/=v.sum(1,keepdims=True)
        def run():
            return a.fit_score(d.iloc[:600],d.iloc[600:],v[:600],v[600:],"upf")
        x,y=run()
        d.loc[0,"upf"]+=10
        z,w=run()
        np.testing.assert_array_equal(x[:2,2],z[:2,2])
        self.assertTrue((y[:,2]!=w[:,2]).any())
        d.loc[0,a.FAM]=d.loc[800,a.FAM]
        with self.assertRaisesRegex(ValueError,"split"):
            run()
