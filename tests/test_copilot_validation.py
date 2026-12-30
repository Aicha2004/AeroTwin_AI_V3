import json
import unittest
from copilot import render_selection

class EvidenceGuardTests(unittest.TestCase):
    def setUp(self):
        self.facts={'f0':'Engine: estimated RUL 121.7 cycles.','f1':'Reference interval 22.5–220.8.','f2':'0 retained sensors exceed threshold.','f3':'Largest perturbation: cycle.'}
    def test_valid_selection(self):
        result=render_selection(json.dumps({'selection':['f2','f3']}),self.facts)
        self.assertIn(self.facts['f0'],result)
        self.assertIn(self.facts['f2'],result)
        self.assertIn('Simulated FD001 research only',result)
    def test_hallucinated_text_rejected(self):
        for x in [{'selection':['f2'],'text':'13 sensors flagged'},
                  {'selection':['13 sensors flagged']},{'selection':['f99']},
                  {'selection':['f2','f2']},{'selection':['f0']},
                  {'selection':[13]},{'selection':[]},[]]:
            with self.subTest(x=x):
                with self.assertRaises(ValueError): render_selection(json.dumps(x),self.facts)
    def test_malformed(self):
        with self.assertRaises(ValueError): render_selection('13 sensors flagged',self.facts)
