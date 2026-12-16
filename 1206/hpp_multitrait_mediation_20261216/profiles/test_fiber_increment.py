import unittest
import fiber_increment as inc
import numpy as np


class ForecastTests(unittest.TestCase):
    def test_group_metrics_and_order(self):
        rng=np.random.default_rng(9)
        y=rng.normal(size=(340,2))
        names=list(inc.MODELS)
        pred=y[:,:,None]+rng.normal(size=(340,2,len(names)))
        pred[:,:,1]=y+(.1*rng.normal(size=y.shape))
        g=np.arange(len(y))//2
        roles=np.array(inc.s.EVAL)[np.arange(170)%2]
        z=inc.statistics(g,y,pred)
        result,crit=inc.comparison(names,z,roles,draws=999)
        self.assertGreater(crit,1.96)
        for i,label in enumerate(inc.OUTCOMES):
            out=result[label]
            err=pred[:,i,:]-y[:,i,None]
            self.assertTrue(np.allclose(out["mae"],abs(err).mean(0)))
            self.assertTrue(np.allclose(out["r2"],100*(1-(err**2).mean(0)/y[:,i].var())))
            self.assertGreater(out["gains"]["gut_vs_base"]["simultaneous"][0],0.)

    def test_held_out_outcomes_do_not_change_fits(self):
        rng=np.random.default_rng(22)
        x=rng.uniform(size=(400,7))
        y=rng.normal(size=400)
        train=np.arange(400)<310
        a=inc.fc.penalized(x,y,train,inc.PENALTY)
        y[~train]*=1e8
        self.assertTrue(np.allclose(a,inc.fc.penalized(x,y,train,inc.PENALTY)))
