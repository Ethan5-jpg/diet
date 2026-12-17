import unittest
import numpy as np
import grain_repeated_paths as a


class RepeatedTest(unittest.TestCase):
    def test_partial_correlations(self):
        rng=np.random.default_rng(914)
        n=197
        m=rng.normal(size=(n,3))
        x=rng.normal(size=(n,3))
        x[:,1]+=x[:,0]
        y=x@rng.normal(size=(3,3))+m
        x-=x.mean(0)
        y-=y.mean(0)
        _,part=a.correlations(x,y)
        for j in range(3):
            q=a.p.orthogonal(np.delete(x,j,axis=1))
            z=np.c_[x[:,j],y]
            v=z-q@(q.T@z)
            np.testing.assert_allclose(part[j],np.corrcoef(v.T)[0,1:])

    def test_reverse_and_primary(self):
        rng=np.random.default_rng(662)
        n=130
        c=np.c_[np.ones(n),rng.normal(size=(n,9))]
        m=rng.normal(size=(n,2))
        late=rng.normal(size=(n,2))
        y=rng.normal(size=(n,2))
        y[:,1]+=.74*m[:,0]
        late[:,1]-=.66*y[:,0]
        for binary in (True,False):
            x=rng.normal(size=n)+.25*m[:,0]
            if binary:
                x=(x>0).astype(float)
            ref=a.med.paths(c,x,m,y,binary)
            rev=a.med.paths(c,x,late,y,binary)
            v=dict(zip(a.METRICS,a.estimate(c,x,m,late,y,binary)))
            for j,k in enumerate(a.g.SPECIES):
                for field,target in (("a_early","a"),("b_early","b"),("product","ab"),("ab_change","delta")):
                    self.assertAlmostEqual(v[field][j],ref[k+"."+target])
                self.assertAlmostEqual(v["post_product"][j],rev[k+".ab"])
            self.assertGreater(v["r_forward"][0],.4)
            self.assertLess(v["r_reverse"][1],-.3)
            self.assertAlmostEqual(v["product_difference"][1],ref["B.ab"]-rev["B.ab"])
            swap=dict(zip(a.METRICS,a.estimate(c,x,m[:,::-1],late[:,::-1],y,binary)))
            for metric in a.METRICS:
                np.testing.assert_allclose(swap[metric],v[metric][::-1],atol=1.e-10)

    def test_shared_bands(self):
        rng=np.random.default_rng(891)
        point=rng.normal(size=(8,len(a.METRICS),2))
        sims=point+rng.normal(size=(199,len(point),len(a.METRICS),2))
        crit,bands=a.simultaneous(point,sims)
        self.assertGreater(crit,2)
        self.assertEqual(len(bands),3)
        inside=np.ones(len(sims),bool)
        for k,(lo,hi) in ((k,(w[:,:,0],w[:,:,1])) for k,w in bands.items()):
            values=sims[:,:,a.METRICS.index(k)]
            inside&=((values>=lo)&(values<=hi)).all((1,2))
        self.assertAlmostEqual(np.mean(inside),.95,delta=.01)
