from __future__ import annotations
import math
from collections.abc import Callable
from numbers import Integral
import torch
from torch import nn
from torch.nn import functional as F

class Swish(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)

def _positive_finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f'{name} must be finite and strictly positive.')
    return value

def _axis(channel_dim: int) -> int:
    if isinstance(channel_dim, bool) or not isinstance(channel_dim, Integral):
        raise TypeError('channel_dim must be an integer.')
    return int(channel_dim)

def _check_input(x: torch.Tensor, channel_dim: int) -> None:
    if not x.is_floating_point():
        raise TypeError('TriMERA expects a real floating-point tensor.')
    if x.ndim == 0 or not -x.ndim <= channel_dim < x.ndim:
        raise ValueError(f'channel_dim={channel_dim} is invalid for rank {x.ndim}.')

def _work_tensor(y: torch.Tensor) -> torch.Tensor:
    return y.float() if y.dtype in (torch.float16, torch.bfloat16) else y

def _center(y: torch.Tensor) -> torch.Tensor:
    return y - (y / 3.0).sum(dim=-1, keepdim=True)

def _rotate(y: torch.Tensor, v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    jv = v[..., [2, 0, 1]] / math.sqrt(3.0) - v[..., [1, 2, 0]] / math.sqrt(3.0)
    denominator = 1.0 + q.square()
    return y - 2.0 * q.square() / denominator * v + 2.0 * q / denominator * jv

def centered_rotation3(y: torch.Tensor, gamma: torch.Tensor | float, tau: float=1.0) -> torch.Tensor:
    _check_input(y, -1)
    if y.shape[-1] != 3:
        raise ValueError('The final dimension must contain exactly three values.')
    tau = _positive_finite('tau', tau)
    work = _work_tensor(y)
    gamma = torch.as_tensor(gamma, dtype=work.dtype, device=work.device)
    if gamma.numel() != 1:
        raise ValueError('gamma must be a scalar.')
    gamma = gamma.reshape(())
    v = _center(work)
    scale = torch.maximum(v.abs().amax(dim=-1, keepdim=True), work.new_tensor(tau))
    radius2 = (v / scale).square().sum(dim=-1, keepdim=True)
    eta = radius2 / ((tau / scale).square() + radius2)
    return _rotate(work, v, gamma * eta).to(dtype=y.dtype)

def _triplets(y: torch.Tensor, channel_dim: int, transform: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    moved = y.movedim(channel_dim, -1)
    width = moved.shape[-1]
    grouped_width = width // 3 * 3
    if grouped_width == 0:
        return y
    groups = moved[..., :grouped_width].reshape(*moved.shape[:-1], width // 3, 3)
    transformed = transform(groups).reshape(*moved.shape[:-1], grouped_width)
    if grouped_width < width:
        transformed = torch.cat((transformed, moved[..., grouped_width:]), dim=-1)
    restored = transformed.movedim(-1, channel_dim)
    if restored.stride() != y.stride():
        restored = torch.empty_like(y, memory_format=torch.preserve_format).copy_(restored)
    return restored

class _LearnedRotation(nn.Module):

    def __init__(self, channel_dim: int, gamma_max: float, rho_init: float):
        super().__init__()
        self.channel_dim = _axis(channel_dim)
        self.gamma_max = _positive_finite('gamma_max', gamma_max)
        rho_init = float(rho_init)
        if not math.isfinite(rho_init):
            raise ValueError('rho_init must be finite.')
        self.rho = nn.Parameter(torch.tensor(rho_init))

    @property
    def gamma(self) -> torch.Tensor:
        rho = _work_tensor(self.rho)
        return self.gamma_max * torch.tanh(rho)

class TriMERA(_LearnedRotation):

    def __init__(self, channel_dim: int=1, tau: float=1.0, gamma_max: float=0.5, rho_init: float=0.0):
        super().__init__(channel_dim, gamma_max, rho_init)
        self.tau = _positive_finite('tau', tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_input(x, self.channel_dim)
        y = F.gelu(x, approximate='none')
        return _triplets(y, self.channel_dim, lambda group: centered_rotation3(group, self.gamma, self.tau))

    def extra_repr(self) -> str:
        return f'channel_dim={self.channel_dim}, tau={self.tau}, gamma_max={self.gamma_max}'
def _remu_initial_k() -> torch.Tensor:
    return torch.tensor(0.1, dtype=torch.float32)

class ReMU(nn.Module):

    def __init__(self):
        super().__init__()
        self.k = nn.Parameter(_remu_initial_k())
        self.register_buffer('initial_k', self.k.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point() or x.ndim < 2:
            raise ValueError('ReMU expects real floating point N,C,... input')
        channels = x.shape[1]
        used = channels // 3 * 3
        if used == 0:
            return x
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            work = x.to(dtype=dtype)
            triplets = work[:, :used].reshape(work.shape[0], used // 3, 3, *work.shape[2:])
            a, b, c = triplets.unbind(dim=2)
            angle = self.k.to(dtype=dtype) * (torch.linalg.vector_norm(triplets, dim=2) + 1e-08)
            cos, sin = (torch.cos(angle), torch.sin(angle))
            out = torch.stack((a * cos - b * sin, a * sin + b * cos, c), dim=2).flatten(1, 2)
            if used != channels:
                out = torch.cat((out, work[:, used:]), dim=1)
        out = out.to(dtype=x.dtype)
        if x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last):
            out = out.contiguous(memory_format=torch.channels_last)
        return out

    def extra_repr(self) -> str:
        return 'axis=z, k=learnable/site, k_init=constant_0.1, weight=1, remainder=identity'

ACTIVATIONS = ('TriMERA', 'ReMU', 'GELU')

def canonical_activation_name(name: str) -> str:
    key = name.lower().replace('-', '').replace('_', '').replace(' ', '')
    aliases = {value.lower(): value for value in ACTIVATIONS}
    if key not in aliases:
        raise ValueError(f'Unsupported activation: {name}; choose from {ACTIVATIONS}')
    return aliases[key]

def make_activation(name: str, *, channels: int | None=None) -> nn.Module:
    factories = {'TriMERA': TriMERA, 'ReMU': ReMU, 'GELU': nn.GELU}
    return factories[canonical_activation_name(name)]()

def adaptive_activation_parameter_rows(model: nn.Module) -> list[dict]:
    rows = []
    for name, layer in model.named_modules():
        if isinstance(layer, TriMERA):
            rows.append(dict(layer=name, activation='TriMERA', rho=layer.rho.detach().item(), gamma=layer.gamma.detach().item(), gamma_max=layer.gamma_max, tau=layer.tau, channel_dim=layer.channel_dim, sharing_group=name))
        elif isinstance(layer, nn.PReLU):
            rows.append(dict(layer=name, activation='PReLU', weight=layer.weight.detach().item()))
    return rows
