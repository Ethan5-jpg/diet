from unittest import TestCase
import numpy as np
import contrast_boot as u
from test_sweep import cohort


def synthetic():
    n=1620
    d,_=cohort(n,3465)
    d["cv_fold"]=(np.arange(n)//2)%5
    d.loc[800:1199,"role"]="reserved"
    d.loc[1200:,"role"]="outside"
    rng=np.random.default_rng(654)
    d["upf_high"]=d.upf+rng.uniform(size=n)
    ab=rng.lognormal(size=(n,16))
    ab/=ab.sum(1,keepdims=True)
    raw=[rng.normal(size=(n,j)) for j in [12,7]]
    raw[0][::7,3]=np.nan
    return d.iloc[:800],d.iloc[800:],ab,raw


class FullContrast(TestCase):
    def test_projection_against_separate_fits(self):
        tr,d,ab,raw=synthetic()
        inputs=u.bundle(tr,d,ab,raw)
        v,n=u.fit_microbe(*inputs[0],np.arange(len(tr)))
        for j,k in enumerate(u.c.BOUNDS):
            z=u.c.fit_score(tr,d,ab[:len(tr)],ab[len(tr):],k)
            np.testing.assert_allclose(v[:,j],np.vstack(z),atol=1.e-8)
        a=u.transform(raw[0],np.arange(len(tr)))
        idx,lim=u.s.scale_fit(raw[0][:len(tr)])
        np.testing.assert_allclose(a,u.s.scale_apply(raw[0],lim)[0])

    def test_full_replay_and_paired_gaps(self):
        tr,d,ab,raw=synthetic()
        data=u.bundle(tr,d,ab,raw)
        point,_=u.draw(data,0)
        one,_=u.draw(data,12)
        two,_=u.draw(data,12)
        np.testing.assert_array_equal(np.stack(list(one.values())),np.stack(list(two.values())))
        self.assertEqual(len(point),16)
        v=np.stack(list(point.values()))
        cube=v+np.random.default_rng(34).normal(size=(900,16,2))*.03
        z=u.collect(point,cube)
        self.assertEqual(z["comparisons"],32)
        self.assertEqual(len(z["both"]),8)
        for k,u0 in z["both"].items():
            self.assertLessEqual(u0,min(z["results"][role+"/"+k]["positive"] for role in u.s.EVAL))

    def test_frozen_fold(self):
        tr,d,ab,raw=synthetic()
        z=u.bundle(tr,d,ab,raw)
        v,_=u.fit_microbe(*z[0],np.arange(len(tr)))
        z[0][-1][:2,0]*=100
        w,_=u.fit_microbe(*z[0],np.arange(len(tr)))
        np.testing.assert_array_equal(v[:2,:,2],w[:2,:,2])
        with self.assertRaisesRegex(ValueError,"separation"):
            u.bundle(tr,d.assign(**{u.FAM:0}),ab,raw)
