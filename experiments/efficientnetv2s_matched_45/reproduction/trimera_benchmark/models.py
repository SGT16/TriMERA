from __future__ import annotations
import torch
from torch import nn
from torchvision import models
from types import MethodType
from .activations import make_activation

def _key(value: str) -> str:
    return value.lower().replace('_', '').replace('-', '').replace(' ', '')

def _activation_types() -> tuple[type[nn.Module], ...]:
    return (nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.ELU, nn.PReLU, nn.GELU, nn.SiLU, nn.Mish, nn.Hardswish, nn.Tanh)

def _preceding_channels(module: nn.Module, child_name: str) -> int | None:
    if child_name == 'activation' and isinstance(getattr(module, 'fc1', None), nn.Conv2d) and isinstance(getattr(module, 'fc2', None), nn.Conv2d):
        return int(module.fc1.out_channels)
    siblings = list(module.named_children())
    position = next((index for index, (name, _) in enumerate(siblings) if name == child_name), 0)
    for _, sibling in reversed(siblings[:position]):
        if isinstance(sibling, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            return int(sibling.num_features)
        if isinstance(sibling, nn.Conv2d):
            return int(sibling.out_channels)
        if isinstance(sibling, nn.Linear):
            return int(sibling.out_features)
    return None

def _replace_activations(module: nn.Module, activation: str, activation_kwargs: dict) -> None:
    from torchvision.ops.misc import SqueezeExcitation
    if isinstance(module, SqueezeExcitation):
        return
    for child_name, child in list(module.named_children()):
        if isinstance(child, _activation_types()):
            channels = _preceding_channels(module, child_name)
            setattr(module, child_name, make_activation(activation, channels=channels, **activation_kwargs))
        else:
            _replace_activations(child, activation, activation_kwargs)

class SplitActivationBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, block: nn.Module, activation: str, activation_kwargs: dict) -> None:
        super().__init__()
        self.conv1 = block.conv1
        self.bn1 = block.bn1
        self.conv2 = block.conv2
        self.bn2 = block.bn2
        self.downsample = block.downsample
        self.stride = block.stride
        channels = int(block.bn2.num_features)
        self.act1 = make_activation(activation, channels=channels, **activation_kwargs)
        self.act2 = make_activation(activation, channels=channels, **activation_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return self.act2(out)

def _split_resnet18_activations(model: nn.Module, activation: str, activation_kwargs: dict, activation_scope: str) -> None:
    layers = (model.layer1, model.layer2, model.layer3, model.layer4)
    target_layers = layers if activation_scope == 'full_backbone' else (model.layer4,)
    for layer in target_layers:
        for index, block in enumerate(layer):
            layer[index] = SplitActivationBasicBlock(block, activation, activation_kwargs)

def _adapt_resnet_small_input_stem(model: nn.Module, in_channels: int, pretrained: bool) -> None:
    old = model.conv1
    replacement = nn.Conv2d(in_channels, old.out_channels, kernel_size=3, stride=1, padding=1, bias=False)
    with torch.no_grad():
        if pretrained:
            weight = old.weight
            if in_channels != old.in_channels:
                weight = weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1)
            replacement.weight.copy_(weight[:, :, 2:5, 2:5])
        else:
            nn.init.kaiming_normal_(replacement.weight, mode='fan_out', nonlinearity='relu')
    model.conv1 = replacement
    model.maxpool = nn.Identity()
    model.stem_type = 'small_3x3_stride1_no_maxpool'

def _adapt_conv_stem_stride_one(model: nn.Module, stem_label: str) -> None:
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            module.stride = (1, 1)
            model.stem_type = stem_label
            return
    raise RuntimeError('No convolutional stem was found for small-input adaptation')

def _make_efficientnet_residuals_out_of_place(model: nn.Module) -> None:

    def forward(block, x):
        result = block.block(x)
        if block.use_res_connect:
            result = block.stochastic_depth(result)
            result = result + x
        return result
    for module in model.modules():
        if module.__class__.__name__ in {'MBConv', 'FusedMBConv'} and hasattr(module, 'block') and hasattr(module, 'use_res_connect') and hasattr(module, 'stochastic_depth'):
            module.forward = MethodType(forward, module)

def _adapt_first_conv(model: nn.Module, in_channels: int) -> None:
    if in_channels == 3:
        return
    for parent in model.modules():
        for name, child in parent.named_children():
            if isinstance(child, nn.Conv2d) and child.in_channels == 3:
                replacement = nn.Conv2d(in_channels, child.out_channels, child.kernel_size, child.stride, child.padding, child.dilation, child.groups, child.bias is not None, child.padding_mode)
                with torch.no_grad():
                    replacement.weight.copy_(child.weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1))
                    if child.bias is not None:
                        replacement.bias.copy_(child.bias)
                setattr(parent, name, replacement)
                return

def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum((p.numel() for p in model.parameters()))
    trainable = sum((p.numel() for p in model.parameters() if p.requires_grad))
    return (total, trainable)

def build_model(name, in_channels, num_classes, activation, *, activation_scope='full_backbone', activation_sharing='site', pretrained=False, small_input_stem=False):
    if activation_scope != 'full_backbone' or activation_sharing != 'site' or pretrained:
        raise ValueError('The released protocol uses full_backbone, site sharing, and random initialization.')
    key = _key(name)
    kwargs = {}
    if key == 'resnet18':
        model = models.resnet18(weights=None)
        if small_input_stem:
            _adapt_resnet_small_input_stem(model, in_channels, False)
        else:
            _adapt_first_conv(model, in_channels)
            model.stem_type = 'imagenet_7x7_stride2_maxpool'
        _split_resnet18_activations(model, activation, kwargs, activation_scope)
        _replace_activations(model, activation, kwargs)
        model.activation_site_policy = 'independent_call_sites'
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.activation_sharing = 'site'
        model.activation_parameter_groups = {}
        return model
    if key == 'mobilenetv2':
        model = models.mobilenet_v2(weights=None)
        _adapt_first_conv(model, in_channels)
        if small_input_stem:
            _adapt_conv_stem_stride_one(model, 'small_mobilenetv2_stride1')
        _replace_activations(model.features, activation, kwargs)
        if not small_input_stem:
            model.stem_type = 'native_mobilenetv2_stride2'
        model.activation_site_policy = 'independent_modules'
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        model.activation_sharing = 'site'
        model.activation_parameter_groups = {}
        return model
    if key == 'efficientnetv2s':
        model = models.efficientnet_v2_s(weights=None)
        _make_efficientnet_residuals_out_of_place(model)
        _adapt_first_conv(model, in_channels)
        if small_input_stem:
            _adapt_conv_stem_stride_one(model, 'small_efficientnetv2_stride1')
        _replace_activations(model.features, activation, kwargs)
        if not small_input_stem:
            model.stem_type = 'native_efficientnetv2_stride2'
        model.activation_site_policy = 'independent_modules'
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        model.activation_sharing = 'site'
        model.activation_parameter_groups = {}
        return model
    raise ValueError('Choose ResNet18, MobileNetV2 or EfficientNetV2S')
