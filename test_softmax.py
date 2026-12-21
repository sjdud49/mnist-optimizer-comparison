"""Offline checks for the NumPy classifier; no MNIST download needed."""
import unittest
import numpy as np
from logistic_regression import LogisticRegression
from train_eval import train_epoch, evaluate


class SoftmaxTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[2., -1.], [-1., 2.], [1., -2.], [-2., 1.]])
        self.y = np.eye(2)[[0, 1, 0, 1]]
        self.model = LogisticRegression(input_dim=2, num_classes=2)

    def test_stable_probabilities(self):
        p = self.model.forward(self.x * 10000)
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(p.sum(axis=1), 1)

    def test_gradient_against_finite_difference(self):
        self.model.forward(self.x)
        dw, db = self.model.backward(self.x, self.y)
        eps = 1e-5
        for param, analytic in [(self.model.W, dw), (self.model.b, db)]:
            for ix in np.ndindex(param.shape):
                original = param[ix]
                param[ix] = original + eps
                plus = self.model.compute_loss(self.y, self.model.forward(self.x))
                param[ix] = original - eps
                minus = self.model.compute_loss(self.y, self.model.forward(self.x))
                param[ix] = original
                self.assertAlmostEqual(analytic[ix], (plus-minus)/(2*eps), places=6)

    def test_all_batch_modes_reduce_loss(self):
        for batch in (1, 2, len(self.x)):
            m = LogisticRegression(input_dim=2, num_classes=2)
            loss0, _ = evaluate(m, self.x, self.y)
            for _ in range(15):
                train_epoch(m, self.x, self.y, batch, 0.1)
            loss, acc = evaluate(m, self.x, self.y)
            self.assertLess(loss, loss0)
            self.assertEqual(acc, 1.0)


if __name__ == '__main__':
    unittest.main()
