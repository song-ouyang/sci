import unittest
from audit import gate
class GateTests(unittest.TestCase):
    def setUp(self):
        self.p={k:k%3 for k in range(27)}
        self.r={k:self.p[k] for k in range(9)}
    def test_boundary(self):
        self.p[0]=1
        self.assertTrue(gate(self.p,self.r))
        self.p[1]=2
        self.assertFalse(gate(self.p,self.r))
    def test_blind_branch(self):
        for k in range(9,27):self.p[k]=(self.p[k]+1)%3
        self.assertTrue(gate(self.p,self.r))
    def test_missing_reference(self):
        self.p[30]=self.p.pop(1)
        with self.assertRaises(ValueError):gate(self.p,self.r)
    def test_missing_target(self):
        del self.p[25]
        with self.assertRaises(ValueError):gate(self.p,self.r)
