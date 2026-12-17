import unittest
import repeat_analysis as r
import ast


class Driver(unittest.TestCase):
    def test_sequence(self):
        self.assertEqual(r.sequence(["history_panel"])[-3:],
                         ["lysope_detail","lysope_specificity","history_panel"])
        self.assertEqual(r.sequence(["dxa_resample"]),["schedule_check","primary","dxa_resample"])
        for name in r.sequence([]):
            f=r.io.HERE/(name+".py")
            if name in ("dxa_resample","serum_resample"):
                f=r.io.HERE/"refit_joint.py"
            saved=[q for q in ast.walk(ast.parse(f.read_text("utf8"))) if isinstance(q,ast.Call)
                   and isinstance(q.func,ast.Attribute) and q.func.attr=="save"]
            self.assertEqual(len(saved),1,name)
            x=saved[0]
            target=ast.literal_eval(x.args[3]) if len(x.args)>3 else []
            self.assertEqual(set(target),set(r.DEP[name]),name)

    def test_numbers(self):
        self.assertEqual(r.distance({"sd":[2.,True,6]},{"sd":[2.,True,6]}),0.)
        self.assertGreater(r.distance(2.,2.+1.e-11),0.)
        with self.assertRaises(Exception):
            r.distance(1.,1.0001)
        with self.assertRaises(Exception):
            r.distance([True],[1])


if __name__=="__main__":
    unittest.main()
