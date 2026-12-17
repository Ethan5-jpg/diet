import unittest
import serum_multiplicity as p


class Corrections(unittest.TestCase):
    def setUp(self):
        self.data={k:{"test":{"holm":.01}} for k in p.FAMILIES}
        self.data["omnibus"]={"level":[{"holm_max":.004,"holm_sum":.02}]}
        self.data["sensitivity"]={"a.b":{"holm_grid":.0001}}
        self.data["other"]={"elsewhere":{"p":.1}}

    def test_factors(self):
        rows=p.collect(self.data,41)
        self.assertEqual(len(rows),len(p.FAMILIES))
        self.assertEqual(rows["sensitivity"][0]["path"],["a.b","holm_grid"])
        self.assertAlmostEqual(rows["sensitivity"][0]["serum"],.0001*len(p.FAMILIES))
        self.assertAlmostEqual(rows["forward"][0]["expanded"],.01*(41+len(p.FAMILIES)))
        self.assertEqual(len(rows["omnibus"]),2)
        self.assertEqual(rows["omnibus"][1]["expanded"],1.)

    def test_omission(self):
        self.data["other"]["holm"]=.1
        with self.assertRaises(ValueError):
            p.collect(self.data,41)
        self.data.pop("other")
        self.data["forward"]={}
        with self.assertRaises(ValueError):
            p.collect(self.data,41)

    def test_corruption(self):
        for value in (-1,1.1,None,True,float("inf"),float("nan")):
            with self.assertRaises(ValueError):
                list(p.entries({"holm":value}))
        with self.assertRaises(ValueError):
            list(p.entries({"raw_holm":.5}))

    def test_enumerated_sources(self):
        names=[job.script[len(p.PREFIX):] for job in p.verify.JOBS
               if job.script.startswith(p.PREFIX)]
        self.assertTrue(set(p.FAMILIES)<=set(names))
        self.assertIn(p.LABEL,[job.script for job in p.verify.JOBS])


if __name__=="__main__":
    unittest.main()
