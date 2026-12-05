import unittest

import torch
from torch import nn
from torchvision.ops.misc import SqueezeExcitation
from trimera_benchmark.activations import ReMU, TriMERA
from trimera_benchmark.models import build_model
from trimera_benchmark.training import clip_panel_gradients
from trimera_benchmark.train import configuration


class PanelTests(unittest.TestCase):
    def test_configuration(self):
        args, protocol = configuration(['--dataset', 'dermamnist', '--model', 'EfficientNetV2S', '--activation', 'ReMU', '--seed', '936137', '--dry-run'])
        self.assertTrue(args.no_amp)
        self.assertFalse(protocol['amp'])
        self.assertEqual(args.epochs, 100)
        self.assertEqual(protocol['gradient_clip_global_l2'], 1.0)

    def test_sites(self):
        for name, cls in (('TriMERA', TriMERA), ('ReMU', ReMU), ('GELU', nn.GELU)):
            model = build_model('EfficientNetV2S', 3, 7, name, pretrained=False, small_input_stem=True)
            se = [m for m in model.modules() if isinstance(m, SqueezeExcitation)]
            self.assertEqual(sum(isinstance(m, cls) for m in model.modules()), 72)
            self.assertEqual(len(se), 30)
            self.assertTrue(all(isinstance(m.activation, nn.SiLU) and isinstance(m.scale_activation, nn.Sigmoid) for m in se))

    def test_gradients(self):
        for cls in (TriMERA, ReMU):
            model = cls()
            x = torch.randn(2, 7, 4, 4, requires_grad=True)
            model(x).square().sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            clip_panel_gradients(model)


if __name__ == '__main__':
    unittest.main()
