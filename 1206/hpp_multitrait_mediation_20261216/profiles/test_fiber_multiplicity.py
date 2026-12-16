import unittest
import fiber_multiplicity as m


class MultiplicityTests(unittest.TestCase):
    def test_budget(self):
        names=[j.script[6:] for j in m.verify.JOBS if j.script.startswith("fiber_")]
        names=names[:names.index("multiplicity")]
        budget=m.batches(names)
        self.assertEqual(budget["brackets"],8)
        self.assertEqual(budget["markers"],4)
        self.assertEqual(sum(budget.values()),41)
        self.assertEqual(len(budget),37)

    def test_preserve_lists(self):
        data={"sample":[{"name.a":{"holm":[.03,.02]}},{"path_holm":.01,"rank_holm":1.,"bh":.9}]}
        rows=list(m.entries(data))
        self.assertEqual(len(rows),4)
        self.assertEqual(rows[0],(("sample",0,"name.a","holm",0),.03))
        self.assertEqual(rows[2],(("sample",1,"path_holm"),.01))
        for v in [True,2.,-1.,float("nan"),float("inf"),"0.4"]:
            with self.assertRaises(ValueError):
                list(m.entries({"holm":v}))

    def test_guard(self):
        data={k:{} for k in m.SKIP}
        data.update(brackets={"path_holm":.001},markers={"rank_holm":.01},lag={"holm":[.001,1.]})
        batches,n,rows=m.inspect(data)
        self.assertEqual(n,13)
        self.assertEqual(rows["lag"]["tests"][1]["across"],1.)
        self.assertAlmostEqual(rows["lag"]["minimum"],.013)
        self.assertGreater(m.bound("constraints",0.,n),0.)
        data["refits"]["holm"]=1.
        with self.assertRaises(ValueError):
            m.inspect(data)
