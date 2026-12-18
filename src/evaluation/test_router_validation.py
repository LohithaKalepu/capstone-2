
"""Small, deterministic tests of the real and mock router handoff validator."""
import unittest
import pandas as pd
from router_validation import validate_router

# Exercise the validator with a two-forecast example.
class RouterValidationTests(unittest.TestCase):
    def setUp(self):
        self.e = pd.DataFrame({'ticker':['A','B'], 'date':['2025-01-02']*2,
            'target_end_date':['2025-01-09']*2, 'judge_correct':[1,0]})
        self.r = self.e.drop(columns='judge_correct').assign(routed_probability=[.6,.4], llm_called=[1,0])

    # Rows may arrive in a different order when their keys match.
    def test_valid_shuffled(self):
        out = validate_router(self.e,self.r.iloc[::-1])
        self.assertEqual(out.routed_probability.tolist(),[.6,.4])
    # Invalid handoffs must raise ValueError rather than silently merge.
    def test_duplicate_keys(self):
        with self.assertRaises(ValueError): validate_router(self.e,self.r.iloc[[0,0]])
    def test_missing_row(self):
        with self.assertRaises(ValueError): validate_router(self.e,self.r.iloc[:1])
    def test_wrong_key(self):
        with self.assertRaises(ValueError): validate_router(self.e,self.r.assign(ticker=['A','C']))
    def test_missing_key(self):
        with self.assertRaises(ValueError): validate_router(self.e,self.r.assign(ticker=['A',None]))
    def test_missing_column(self):
        with self.assertRaises(ValueError): validate_router(self.e,self.r.drop(columns='llm_called'))
    # Probabilities must be valid and escalation flags must be binary.
    def test_out_of_range(self):
        with self.assertRaises(ValueError): validate_router(self.e,self.r.assign(routed_probability=[1.1,.4]))
    def test_missing_probability(self):
        with self.assertRaises(ValueError): validate_router(self.e,self.r.assign(routed_probability=[None,.4]))
    def test_bad_call_flag(self):
        with self.assertRaises(ValueError): validate_router(self.e,self.r.assign(llm_called=[2,0]))
    def test_duplicate_evaluation(self):
        with self.assertRaises(ValueError): validate_router(self.e.iloc[[0,0]],self.r)

if __name__ == '__main__':
    unittest.main(verbosity=2)
