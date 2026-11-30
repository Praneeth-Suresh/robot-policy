"""LoRA adapters for ConditionalUnet1D (issue #25).

``add_lora(net, rank)`` freezes the network and wraps every ``nn.Linear`` and
``nn.Conv1d`` in a low-rank residual that starts as the identity (the up projection is
zero), so the adapted network equals the pinned one until it is trained. ``lora_parameters``
returns only the new weights, for an optimizer; ``merge_lora`` folds them into the base
weights and removes the wrappers. The base checkpoint is never modified on disk.
"""

import torch
from torch import nn

__all__ = ["add_lora", "lora_parameters", "merge_lora", "LoRALinear", "LoRAConv1d"]


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))

    def merge(self):
        with torch.no_grad():
            self.base.weight += self.scale * self.up.weight @ self.down.weight
        return self.base


class LoRAConv1d(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.down = nn.Conv1d(base.in_channels, rank, base.kernel_size, base.stride,
                              base.padding, base.dilation, bias=False)
        self.up = nn.Conv1d(rank, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))

    def merge(self):
        with torch.no_grad():
            delta = torch.einsum("or,rik->oik", self.up.weight[:, :, 0], self.down.weight)
            self.base.weight += self.scale * delta
        return self.base


def _wrap(module, rank, alpha):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and min(child.in_features, child.out_features) >= rank:
            setattr(module, name, LoRALinear(child, rank, alpha))
        elif isinstance(child, nn.Conv1d) and child.groups == 1:
            setattr(module, name, LoRAConv1d(child, rank, alpha))
        else:
            _wrap(child, rank, alpha)


def add_lora(net, rank=4, alpha=None):
    """Freeze ``net`` and add adapters in place; returns the number of adapted layers."""
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    _wrap(net, rank, float(rank if alpha is None else alpha))
    adapters = [m for m in net.modules() if isinstance(m, (LoRALinear, LoRAConv1d))]
    for module in adapters:
        for parameter in (*module.down.parameters(), *module.up.parameters()):
            parameter.requires_grad_(True)
    return len(adapters)


def lora_parameters(net):
    return [p for m in net.modules() if isinstance(m, (LoRALinear, LoRAConv1d))
            for p in (*m.down.parameters(), *m.up.parameters())]


def merge_lora(net):
    """Fold every adapter into its base layer and unwrap it; returns the merged count."""
    count = 0

    def unwrap(module):
        nonlocal count
        for name, child in list(module.named_children()):
            if isinstance(child, (LoRALinear, LoRAConv1d)):
                setattr(module, name, child.merge())
                count += 1
            else:
                unwrap(child)

    unwrap(net)
    for parameter in net.parameters():
        parameter.requires_grad_(True)
    return count
