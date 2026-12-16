from unittest import TestCase
import numpy as np
import patterns as p
from test_sweep import cohort
from paths import orthogonal,zscore
from joint import multi_fit


class Patterns(TestCase):
    def test_invariance_and_independent_regression(self):
        rng=np.random.default_rng(429)
        c=np.column_stack([np.ones(500),rng.normal(size=(500,5))])
        v=zscore(rng.normal(size=(500,5)))
        g=np.arange(len(c))//2
        res,inf=p.axes(c,v,g)
        u=np.column_stack([c,v])
        ref=multi_fit((u.T@u)[None,:,:],c.shape[1])
        est=res["separate"]
        np.testing.assert_allclose(est["ab"],ref["via"][0,...,0])
        np.testing.assert_allclose(est["joint"],ref["joint"][0,:,0])
        np.testing.assert_allclose(inf.sum(0),[0.,0.],atol=1.e-9)

    def test_influence_against_case_weight(self):
        rng=np.random.default_rng(32)
        n=550
        c=np.column_stack([np.ones(n),rng.normal(size=(n,4))])
        v=zscore(rng.normal(size=(n,5)))
        g=np.arange(n)//2
        def run(delta):
            sw=np.ones((n,1))
            sw[3]=np.sqrt(1+delta)
            d=v*sw
            return p.project(orthogonal(c*sw),d[:,:2],d[:,2:4],d[:,4],g)
        z,u=run(0.)
        a,b=run(.0001)[0],run(-.0001)[0]
        diff=(np.array(a["joint"])-np.array(b["joint"]))/.0002
        np.testing.assert_allclose(u[3],diff,atol=1.e-9)

    def test_multiplicity_and_contrasts(self):
        results={}
        for j,k in enumerate(p.s.EVAL):
            d,_=cohort(770,518+j)
            d["role"]=k
            f=d.upf_ordinary-d.fiber_ordinary
            rng=np.random.default_rng(73+j)
            y={t:(f.to_numpy()+rng.normal(size=len(d)),None) for t in p.TARGETS}
            results[k]=p.fit(d,y,88,reps=199)
        r=p.combine(results)
        self.assertEqual(r["tests"],144)
        self.assertEqual(len(r["paths"]),96)
        self.assertTrue(all(v["holm"]>=v["p"] for v in r["joint"].values()))
        z=results[p.s.EVAL[0]]["rows"]["heart/basic"]["absolute_gap"]
        self.assertTrue(z["bounds"][0]<=z["estimate"]<=z["bounds"][1])
