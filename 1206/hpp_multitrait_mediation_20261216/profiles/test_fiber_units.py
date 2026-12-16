import unittest
import fiber_units as u
from inventory import PID
import pandas as pd
import numpy as np


class FiberUnits(unittest.TestCase):
    def test_weighting(self):
        frame=pd.DataFrame({PID:[7]*3,"date":[1,2,3],"energy_kcal":[1000,2000,3000],
                            "fiber_g":[10,40,90],"density":[10,20,30]})
        t=pd.DataFrame({"fiber":[20],"kcal":[2000],"days":[3]},index=[7])
        x=u.derive(t,frame)
        self.assertAlmostEqual(x.daily.iloc[0],20)
        self.assertAlmostEqual(x.grams.iloc[0],140/3)
        self.assertAlmostEqual(x.weighted.iloc[0],140/6)
        frame.loc[1,"date"]=3
        with self.assertRaises(ValueError):
            u.derive(t,frame)

    def test_require_all_signs(self):
        a={k:{"fat":{"ab":-.15,"joint":.0001}} for k in u.UNITS}
        out={"one":{"results":a}}
        self.assertAlmostEqual(u.combine(out)[0]["p"],.0001)
        a["grams"]["fat"]["ab"]=.11
        self.assertEqual(u.combine(out)[0]["holm"],1.)
