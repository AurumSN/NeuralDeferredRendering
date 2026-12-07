import math

import torch
import torch.nn.functional as F
from torch import nn

from .features import check_groups, num_channels


class PixelMLP(nn.Module):
    def __init__(self, in_channels, hidden=64, layers=4):
        super().__init__()

        if layers < 2:
            raise ValueError("layers must be >= 2")

        mods, c = [], in_channels

        for _ in range(layers - 1):
            mods += [nn.Conv2d(c, hidden, 1), nn.ReLU()]
            c = hidden

        mods += [nn.Conv2d(c, 3, 1), nn.Sigmoid()]
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


def _norm(c):
    return nn.GroupNorm(math.gcd(c, 8), c)


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), _norm(cout), nn.ReLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), _norm(cout), nn.ReLU())


class UNet(nn.Module):
    def __init__(self, in_channels, base=24, depth=3, context=16, hybrid=True, hidden=64, head_layers=3):
        super().__init__()

        if not 1 <= depth <= 5:
            raise ValueError("depth must be between 1 and 5")

        if base < 4 or context < 1 or head_layers < 1 or hidden < 1:
            raise ValueError("base must be >= 4; context, hidden and head_layers must be >= 1")

        self.depth, self.hybrid = depth, bool(hybrid)
        widths = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([_block(in_channels if i == 0 else widths[i - 1], widths[i]) for i in range(depth + 1)])
        self.dec = nn.ModuleList([_block(widths[i + 1] + widths[i], widths[i]) for i in range(depth)])
        self.to_context = nn.Conv2d(widths[0], context, 1)

        if hybrid:
            nn.init.zeros_(self.to_context.weight)
            nn.init.zeros_(self.to_context.bias)

        if self.hybrid:
            mods, c = [], in_channels + context

            for _ in range(head_layers - 1):
                mods += [nn.Conv2d(c, hidden, 1), nn.ReLU()]
                c = hidden

            mods += [nn.Conv2d(c, 3, 1), nn.Sigmoid()]
        else:
            mods = [nn.ReLU(), nn.Conv2d(context, 3, 1), nn.Sigmoid()]

        self.head = nn.Sequential(*mods)

    def forward(self, x):
        h, w = x.shape[-2:]
        mult = 2 ** self.depth
        ph, pw = (-h) % mult, (-w) % mult
        inp = F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x
        skips, y = [], inp

        for i, block in enumerate(self.enc):
            y = block(y if i == 0 else F.max_pool2d(y, 2))
            skips.append(y)

        y = skips[-1]

        for i in reversed(range(self.depth)):
            y = F.interpolate(y, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            y = self.dec[i](torch.cat([y, skips[i]], 1))

        ctx = self.to_context(y)[..., :h, :w]

        return self.head(torch.cat([x, ctx], 1) if self.hybrid else ctx)


ARCHITECTURES = {"mlp": PixelMLP, "unet": UNet}


def build_model(arch, in_channels, params=None):
    if arch not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {arch!r}, available: {sorted(ARCHITECTURES)}")

    return ARCHITECTURES[arch](in_channels, **(params or {}))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def describe(model, arch, in_channels, params=None):
    return {
        "arch": arch,
        "params": params or {},
        "in_channels": in_channels,
        "parameters": count_parameters(model),
        "layers": [str(m) for m in model.modules() if not isinstance(m, (type(model), nn.Sequential))],
    }


def new_model(arch, groups, bands, params=None):
    groups = check_groups(groups)
    in_channels = num_channels(groups, bands)
    model = build_model(arch, in_channels, params)
    spec = {"arch": arch, "params": dict(params or {}), "groups": groups,
            "fourier_bands": bands, "in_channels": in_channels}

    return model, spec
