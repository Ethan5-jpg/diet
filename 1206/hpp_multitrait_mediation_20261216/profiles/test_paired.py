from unittest import TestCase
import numpy as np
import paired as p
from test_sweep import cohort


class Paired(TestCase):
    def test_panel_uses_identical_draws(self):
        d,y=cohort(412,11)
        r=np.random.default_rng(524)
        v=r.normal(size=(len(d),5))
        data={k:v.copy() for k in p.s.X_NAMES}
        frac=np.ones((len(d),3))
        cube,names,est=p.models(d,frac,data,114,draws=110)
        a=p.summarize(cube,names,est)
        self.assertEqual(a["comparisons"],240)
        d["upf_constrained"]=d["upf_ordinary"]
        z,_,_=p.models(d,frac,data,4,draws=15)
        for i in [4,5]:
            np.testing.assert_array_equal(z[:,i,:],z[:,i+2,:])

    def test_known_ordering_and_signed_bounds(self):
        r=np.random.default_rng(533)
        point=np.array([-.4,.1,.25,.15,.04])
        cube=r.normal(0,.004,size=(1200,12,5))+point
        cube[0]=point
        names=["_".join(j) for j in p.FITS]
        est=[dict(ab=point.tolist()) for name in names]
        q=p.summarize(cube,names,est)
        edges=p.common_edges({k:q for k in p.s.EVAL})
        self.assertIn([names[0],"lipid_profile","meanCGM"],edges)
        self.assertNotIn([names[0],"meanCGM","lipid_profile"],edges)
        self.assertEqual(len(edges),120)
