import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pe_conditional as q
from test_item_indirect import cohort


class Conditional(unittest.TestCase):
    def test_indirect(self):
        rng=np.random.default_rng(740757)
        source,target=cohort(468,rng),cohort(132,rng)
        target["q"][:5,0]=np.nan
        d=pd.DataFrame(dict(fiber=source["x"]))
        food=pd.DataFrame(source["q"])
        target_food=pd.DataFrame(target["q"])
        g=pd.Series(source["g"])
        r=SimpleNamespace(parts=(d,food,np.ones(len(d),bool),0,0,g),
            t=target_food,c=target["c"],d=target["d"])
        ref=q.tr.evaluate(source,target)
        with patch.object(q.p.ex,"predictors",side_effect=lambda a:a),patch.object(
              q.boot,"survey_fit",return_value=target["x"]):
            fit=q.evaluate(r,source,target)
            a=fit()
            self.assertEqual(len(a),120)
            self.assertEqual(set(a),set(fit(rng)))
        for k in ("cooked","calibrated"):
            for marker in q.AXES:
                for arm in ("stable","changed","gap"):
                    prefix="external."+k+"."+marker+"."+arm+"."
                    b=k+".full."+marker+"."+arm+"."
                    lo,hi=a[prefix+"low"],a[prefix+"high"]
                    self.assertAlmostEqual((lo+hi)/2,ref[b+"mid"])
                    self.assertAlmostEqual(hi-lo,ref[b+"mod"])
