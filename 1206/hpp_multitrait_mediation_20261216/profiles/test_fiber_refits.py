import unittest
import fiber_refits as b
import numpy as np
from paths import zscore,clipped,orthogonal,many
from unittest.mock import patch


class Refits(unittest.TestCase):
    def test_multiple_outcomes(self):
        rng=np.random.default_rng(621)
        n=380
        c=np.column_stack([np.ones(n),rng.normal(size=(n,3))])
        x=rng.normal(size=n)
        m=x+rng.normal(size=n)
        y=np.column_stack([.5*m,-.4*m,m+2])+rng.normal(size=(n,3))
        g=np.arange(n)//2
        v=np.column_stack([x,m])
        expected=many(orthogonal(c),*zscore(clipped(v)).T,y,g)["ab"]
        self.assertTrue(np.allclose(b.fit(c,v,y),expected))

    def test_row_lookup_and_duplicate_draw(self):
        rng=np.random.default_rng(22)
        n=201
        data=rng.normal(size=(n,2))
        data[:,1]+=.5*data[:,0]
        ids=rng.permutation(n)[:150]
        ix=np.full(n,-1)
        ix[ids]=np.arange(len(ids))
        c=np.ones((len(ids),1))
        y=(data[ids,1]+rng.normal(size=len(ids)))[:,None]
        task=(ix,c,y,{"probe":float(b.fit(c,data[ids],y)[0])})
        gg=np.arange(n)//2
        env=((),gg,gg,data,[task])
        with patch.object(b.r,"ridge",return_value=(data[:,[1]],20)):
            pt,num=b.draw(env,0)
            a,_=b.draw(env,7)
            same,_=b.draw(env,7)
            self.assertEqual(num,20)
            self.assertEqual(a,same)
            self.assertNotEqual(a,pt)

    def test_direction_counts(self):
        v=b.summarize({"k":.2},np.array([[-1],[0],[.2],[.5]]))
        self.assertEqual([v["k"][i] for i in ("positive","negative")],[2,1])
        with self.assertRaises(ValueError):
            b.summarize({"k":.2},np.array([[np.nan]]))
