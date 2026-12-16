from unittest import TestCase
import transport as a
import numpy as np
from test_sweep import cohort
from paths import path

def example():
    tr,y=cohort(701,83)
    weights=a.s.learn(tr,y)
    d,z=cohort(1240,615)
    d["role"]=np.where(np.arange(len(d))<600,"reserved","outside")
    return d,z,weights


class Exchange(TestCase):
    def test_reference_fits(self):
        d,y,w=example()
        out=a.screen(d,y,w)
        self.assertEqual(len(out),240)
        u=out["body/fiber/ordinary/basic"]
        self.assertLess(u["holm"],.05)
        self.assertTrue(all(v["p"]==1 for v in out.values() if not v["available"]))
        self.assertFalse(out["anth/fiber/ordinary/extended"]["available"])
        keys,limits,b,n=w["body","fiber"]
        z,f=a.s.scale_apply(y[list(keys)].to_numpy(),limits)
        flags=d.role.eq("reserved").to_numpy()
        tr=a.prepare(d,z,f,~flags,"fiber","ordinary","basic","body")
        for i,v in enumerate([b,*tr[-2].T]):
            t=d.loc[flags].assign(outcome=z[flags]@v)
            est=path(t,"fiber","fiber_ordinary","outcome")
            self.assertAlmostEqual(u["reserved"]["ab"][i],est["ab"])
            self.assertAlmostEqual(u["reserved"]["p"][i],est["joint"])

    def test_reversal_and_overlap(self):
        d,y,w=example()
        y.loc[d.role.eq("outside"),["body:one","body:two"]]*=-1
        z=a.screen(d,y,w,slots=[("body","fiber","ordinary","basic")])
        self.assertEqual(z["body/fiber/ordinary/basic"]["p"],1.)
        d.loc[9,a.FAM]=d.loc[910,a.FAM]
        with self.assertRaisesRegex(ValueError,"split"):
            a.screen(d,y,w)

    def test_independent_training(self):
        d,y,w=example()
        keys,limits,b,n=w["body","fiber"]
        z,f=a.s.scale_apply(y[list(keys)].to_numpy(),limits)
        flags=d.role.eq("reserved").to_numpy()
        v=a.prepare(d,z,f,flags,"fiber","ordinary","basic","body")
        z[~flags]*=200.
        u=a.prepare(d,z,f,flags,"fiber","ordinary","basic","body")
        np.testing.assert_array_equal(u[-2],v[-2])
        with self.assertRaisesRegex(ValueError,"shared"):
            a.exchange(v,u,b)
        self.assertIsNone(a.exchange(None,u,b))
        self.assertIsNone(a.test(u,np.zeros_like(u[-2]),b))

    def test_direction_against_ols(self):
        rng=np.random.default_rng(51)
        c=rng.standard_normal((650,3))
        x,m=rng.standard_normal((2,650))
        y=rng.standard_normal((650,6))
        v=a.fit(y,x,m,c)
        est=np.linalg.lstsq(np.column_stack([c,x,m]),y,rcond=None)[0]
        np.testing.assert_allclose(v[:,0],est[-1])
        self.assertEqual(v.shape,(6,2))
