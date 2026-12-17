import unittest
import serum_coupling as p
import numpy as np


class PairedAssays(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(447)
        self.c=np.column_stack([np.ones(120),rng.normal(size=(120,5))])
        self.data=rng.normal(size=(120,5))
        self.g=np.repeat(np.arange(95),[2]*25+[1]*70)

    def test_time_order(self):
        z=p.b.residual(self.c,self.data[:,1:])
        a=p.decompose(z)
        b=p.decompose(z[:,[1,0,3,2]])
        for name in ("between","within","shift_cov","mean_cov","average_cov"):
            self.assertAlmostEqual(a[name],b[name])
        self.assertAlmostEqual(a["average_cov"],a["shift_cov"]+a["mean_cov"])
        self.assertAlmostEqual(a["forward_minus_reverse"],-b["forward_minus_reverse"])
        self.assertAlmostEqual(a["forward"],b["reverse"])

    def test_offset(self):
        z=np.arange(30).reshape(15,2)
        v=p.harmonize(z,"unclipped")
        np.testing.assert_allclose(p.harmonize(z*2+[10,14],"unclipped"),v)
        np.testing.assert_array_equal(z,np.arange(30).reshape(15,2))
        with self.assertRaises(ValueError):
            p.harmonize(z*0,"basic")

    def test_shared_level_independent_changes(self):
        rng=np.random.default_rng(101)
        shared,u,v=rng.normal(size=(3,3000))
        z=np.column_stack([shared,shared+u,shared,shared+v])
        a=p.decompose(z-z.mean(axis=0))
        self.assertGreater(a["between"],.75)
        self.assertLess(abs(a["within"]),.05)

    def test_boot(self):
        for key in p.SPECS:
            a=p.run(self.c,self.data,self.g,key,draws=48)
            for name in p.MAIN:
                self.assertLessEqual(a[name]["sim"][0],a[name]["limits"][0])
                self.assertGreaterEqual(a[name]["sim"][1],a[name]["limits"][2])
            self.assertEqual(len(a),19)


if __name__=="__main__":
    unittest.main()
