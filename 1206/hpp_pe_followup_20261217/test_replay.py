import unittest
import pe_replay as replay


class Replay(unittest.TestCase):
    def test_selection(self):
        dep={"c":("b","a"),"d":("a",),"b":("a",),"a":()}
        self.assertEqual(replay.sequence(dep,["c"]),["a","b","c"])
        self.assertEqual(set(replay.sequence(dep,[])),set(dep))
        with self.assertRaises(Exception):
            replay.sequence(dep,["x"])
        with self.assertRaises(Exception):
            replay.sequence({"c":("x",)},[])

    def test_pipeline(self):
        dep=replay.steps()
        order=replay.sequence(dep,[])
        self.assertEqual(set(order),set(dep))
        self.assertEqual(order[0],"pe_windows")
        for name,parents in dep.items():
            self.assertTrue(set(parents)<=set(order[:order.index(name)]))
        self.assertIn("pe_taxa",replay.sequence(dep,["pe_signature"]))
        self.assertNotIn("pe_reference",replay.sequence(dep,["pe_switch"]))
