import unittest
import gbase as g
import gfood as f
import pandas as pd


class Food(unittest.TestCase):
    def test_label_and_mask(self):
        s=f.clean(pd.Series(["  Sourdough RyE","Müesli with oats","goat milk",None,"Pita rye"]))
        a=f.matches(s)
        self.assertEqual(a.rye.tolist(),[True,False,False,False,True])
        self.assertTrue(a.granola.iloc[1] and a.oat.iloc[1])
        self.assertFalse(a.oat.iloc[2] or a.iloc[3].any())
        self.assertEqual(g.count([1]*9),"<10")
        self.assertEqual(g.count([True]*10),10)

    def test_fiber_shares(self):
        x=pd.DataFrame({g.PID:list(range(10))*2,"group":"bread","value":[1.]*10+[3.]*10,
                        "full":["rye bread"]*10+["white bun"]*10})
        z=f.profile(x,"full",10)["bread"]
        self.assertEqual(z["density"],4.)
        self.assertEqual(z["terms"]["rye"],[10,25.])
