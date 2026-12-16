from unittest import TestCase
import numpy as np
from test_sweep import cohort
import balanced as b


def synthetic():
    n=1600
    d,_=cohort(n,385)
    d["cv_fold"]=(np.arange(n)//2)%5
    d.loc[800:1199,"role"]="outside"
    d.loc[1200:,"role"]="reserved"
    rng=np.random.default_rng(5839)
    ab=rng.lognormal(size=(n,17))
    ab/=ab.sum(1,keepdims=True)
    panels={tag:(rng.standard_normal((n,5+i)),np.ones(n)) for i,tag in enumerate((*b.TAGS,"cgm"))}
    panels["body"][1][400:404]=.4
    return d,ab,panels


class Balanced(TestCase):
    def test_common_people_and_replay(self):
        d,ab,panels=synthetic()
        data,count,_=b.bundle(d,ab,panels)
        self.assertEqual(count["body"]["discovery"],796)
        ref=b.sample(data,0)
        self.assertEqual(len(ref),12)
        for u in ref.values():
            np.testing.assert_allclose(u["ab"],u["a"]*np.array(u["b"]))
        self.assertEqual(b.sample(data,5),b.sample(data,5))
        self.assertNotEqual(b.sample(data,5),b.sample(data,6))
        with self.assertRaisesRegex(ValueError,"projection replay"):
            b.sample(data,0,(np.zeros((800,2)),np.zeros((800,2))))

    def test_paired_scaling_and_intervals(self):
        d,ab,panels=synthetic()
        data,_,_=b.bundle(d,ab,panels)
        r=b.sample(data,0)
        u=np.array([v["ab"] for v in r.values()])
        v=u+np.random.default_rng(418).normal(size=(2000,12,2))*.03
        v[:,0,0]+=v[:,0,1]
        z=b.summarize(r,v)
        self.assertEqual(z["contrasts"],24)
        self.assertEqual(len(z["paired_replication"]),12)
        for i,t in enumerate(z["rows"].values()):
            self.assertLessEqual(t["projected"][0],t["gap"])
            self.assertGreaterEqual(t["projected"][1],t["gap"])
            self.assertAlmostEqual(t["positive"],np.mean(abs(v[:,i,0])>abs(v[:,i,1])))

    def test_leak_guards(self):
        d,ab,panels=synthetic()
        d.loc[0,b.FAM]=d.loc[1420,b.FAM]
        with self.assertRaisesRegex(ValueError,"family split"):
            b.bundle(d,ab,panels)
        d,ab,panels=synthetic()
        d.loc[0,"cv_fold"]=2
        with self.assertRaisesRegex(ValueError,"folds"):
            b.bundle(d,ab,panels)
