import unittest
from examples.quickstart_autograd import fit
class TestQuickstart(unittest.TestCase):
    def test_recovers_line_and_reduces_loss(self):
        w,b,losses = fit(steps=200)
        self.assertLess(losses[-1], losses[0]*0.05)
        self.assertAlmostEqual(w,3.0,delta=0.1); self.assertAlmostEqual(b,2.0,delta=0.1)
if __name__=="__main__": unittest.main()
