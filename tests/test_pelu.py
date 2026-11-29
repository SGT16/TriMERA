import unittest

import torch
from torch import nn

from trimera_benchmark.activations import PELU, make_activation, project_activation_parameters_
from trimera_benchmark.train import configuration


class PELUTests(unittest.TestCase):

    def test_forward_and_gradients(self):
        layer = PELU(a=1.3, b=0.8).double()
        x = torch.tensor([-2.0, -0.2, 0.3, 1.1], dtype=torch.float64, requires_grad=True)
        out = layer(x)
        a = layer.a.detach().clone().requires_grad_()
        b = layer.b.detach().clone().requires_grad_()
        x_ref = x.detach().clone().requires_grad_()
        expected = torch.where(x_ref >= 0, a / b * x_ref, a * torch.expm1(x_ref / b))
        torch.testing.assert_close(out, expected)
        actual_grads = torch.autograd.grad(out.sum(), (x, layer.a, layer.b))
        expected_grads = torch.autograd.grad(expected.sum(), (x_ref, a, b))
        for actual, wanted in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual, wanted)

    def test_projection_and_registry(self):
        model = nn.Sequential(make_activation('PELU'), make_activation('relu'))
        self.assertIsInstance(model[0], PELU)
        with torch.no_grad():
            model[0].a.fill_(-1.0)
            model[0].b.fill_(0.05)
        project_activation_parameters_(model)
        self.assertAlmostEqual(model[0].a.item(), 0.1, places=6)
        self.assertAlmostEqual(model[0].b.item(), 0.1, places=6)
        args, _ = configuration(['--dataset', 'cifar100', '--model', 'ResNet18', '--activation', 'PELU', '--seed', '936137', '--dry-run'])
        self.assertEqual(args.activation, 'PELU')


if __name__ == '__main__':
    unittest.main()
