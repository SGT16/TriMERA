import copy
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from trimera_benchmark.activations import TriMERA, centered_rotation3, make_activation
from trimera_benchmark.metrics import classification_metrics
from trimera_benchmark.training import build_optimizer
from trimera_benchmark.train import configuration

class ReproductionTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_zero_initialization_is_exact_gelu_with_learnable_rho(self):
        torch.manual_seed(19)
        x = torch.randn(2, 7, 3, 2, dtype=torch.float64, requires_grad=True)
        layer = TriMERA().double()
        actual = layer(x)
        self.assertTrue(torch.equal(actual, F.gelu(x)))
        self.assertEqual(actual.stride(), F.gelu(x).stride())
        (actual * torch.randn_like(actual)).sum().backward()
        self.assertGreater(abs(layer.rho.grad.item()), 0)

    def test_group_mean_energy_tail_and_gradients(self):
        torch.manual_seed(23)
        groups = torch.randn(10, 3, dtype=torch.float64, requires_grad=True)
        gamma = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
        out = centered_rotation3(groups, gamma)
        torch.testing.assert_close(out.mean(-1), groups.mean(-1), atol=1e-14, rtol=1e-13)
        torch.testing.assert_close(out.square().sum(-1), groups.square().sum(-1), atol=1e-13, rtol=1e-13)
        self.assertTrue(torch.autograd.gradcheck(centered_rotation3, (groups, gamma)))
        layer = TriMERA(rho_init=0.7).double()
        x = torch.randn(2, 8, 2, 2, dtype=torch.float64)
        torch.testing.assert_close(layer(x)[:, 6:], F.gelu(x)[:, 6:], rtol=0, atol=0)

    def test_scalar_parameters_are_not_weight_decayed(self):
        model = nn.Sequential(nn.Linear(3, 6), TriMERA(), nn.PReLU())
        args = SimpleNamespace(weight_decay=0.0001, optimizer='adamw', fused_optimizer=False, learning_rate=0.001)
        optimizer = build_optimizer(model, args)
        grouped = {id(parameter): group['weight_decay'] for group in optimizer.param_groups for parameter in group['params']}
        for name, parameter in model.named_parameters():
            self.assertEqual(grouped[id(parameter)], 0 if parameter.ndim <= 1 or name.endswith('bias') else 0.0001)

    def test_macro_f1_uses_all_class_predictions_and_preserves_zero(self):
        labels = np.array([0, 0, 1, 1, 2, 2])
        pred = np.array([0, 0, 1, 0, 0, 0])
        probs = np.eye(3)[pred] * 0.8 + 0.2 / 3
        metrics, per_class, _ = classification_metrics(labels, probs, ['a', 'b', 'c'])
        expected = (4 / 7 + 2 / 3 + 0) / 3
        self.assertAlmostEqual(metrics['f1_macro'], expected)
        self.assertEqual(per_class[2]['f1'], 0)

    def test_recorded_configuration_and_activation_allowlist(self):
        args, protocol = configuration(['--dataset', 'organsmnist', '--model', 'ResNet18', '--seed', '936137', '--dry-run'])
        self.assertEqual((args.epochs, args.protocol, args.batch_size, args.med_size), (100, 'full_train', 128, 64))
        self.assertTrue(args.tf32 and args.cudnn_benchmark and args.fused_optimizer)
        self.assertFalse(args.performance_mode or args.channels_last or args.no_amp)
        self.assertEqual(protocol['datasets']['organsmnist']['class_weight'], 'balanced')
        self.assertIsInstance(make_activation('PReLU'), nn.PReLU)
        self.assertEqual(make_activation('PReLU').weight.numel(), 1)
        with self.assertRaises(ValueError):
            make_activation('unreleased-method')
if __name__ == '__main__':
    unittest.main()
