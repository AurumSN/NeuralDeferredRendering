import math

import torch
import torch.nn.functional as F
from torch import nn

from .features import channel_names, check_groups, num_channels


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


class SpatialFiLM(nn.Module):
    def __init__(self, cond_channels, channels):
        super().__init__()
        self.proj = nn.Conv2d(cond_channels, 2 * channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, y, cond):
        c = F.adaptive_avg_pool2d(cond, y.shape[-2:]) if cond.shape[-2:] != y.shape[-2:] else cond
        gamma, beta = self.proj(c).chunk(2, 1)

        return y * (1 + gamma) + beta


class GlobalFiLM(nn.Module):
    def __init__(self, cond_channels, channels, hidden=32):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(cond_channels, hidden), nn.ReLU(), nn.Linear(hidden, 2 * channels))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, y, cond):
        gamma, beta = self.mlp(cond.mean((2, 3))).chunk(2, 1)

        return y * (1 + gamma[..., None, None]) + beta[..., None, None]


class UNet(nn.Module):
    def __init__(self, in_channels, base=24, depth=3, context=16, hybrid=True, hidden=64, head_layers=3,
                 film="none", cond_channels=None):
        super().__init__()

        if not 1 <= depth <= 5:
            raise ValueError("depth must be between 1 and 5")

        if base < 4 or context < 1 or head_layers < 1 or hidden < 1:
            raise ValueError("base must be >= 4; context, hidden and head_layers must be >= 1")

        if film not in ("none", "global", "spatial"):
            raise ValueError("film must be 'none', 'global' or 'spatial'")

        if film != "none" and not cond_channels:
            raise ValueError("film needs cond_channels (the light feature group must be enabled)")

        if cond_channels and not all(isinstance(i, int) and 0 <= i < in_channels for i in cond_channels):
            raise ValueError("cond_channels must be indices of input channels")

        self.depth, self.hybrid, self.film_mode = depth, bool(hybrid), film
        self.register_buffer("cond_idx", torch.tensor(list(cond_channels or []), dtype=torch.long), persistent=False)
        widths = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([_block(in_channels if i == 0 else widths[i - 1], widths[i]) for i in range(depth + 1)])
        self.dec = nn.ModuleList([_block(widths[i + 1] + widths[i], widths[i]) for i in range(depth)])
        self.to_context = nn.Conv2d(widths[0], context, 1)

        if film != "none":
            make = SpatialFiLM if film == "spatial" else GlobalFiLM
            n = len(cond_channels)
            self.film_enc = nn.ModuleList([make(n, w) for w in widths])
            self.film_dec = nn.ModuleList([make(n, w) for w in widths[:depth]])
        else:
            self.film_enc = self.film_dec = None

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

    @staticmethod
    def _run(block, y, cond, films, i):
        for k, layer in enumerate(block):
            y = layer(y)

            if films is not None and k == 4:
                y = films[i](y, cond)

        return y

    def forward(self, x):
        h, w = x.shape[-2:]
        mult = 2 ** self.depth
        ph, pw = (-h) % mult, (-w) % mult
        inp = F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x
        cond = inp[:, self.cond_idx] if self.film_mode != "none" else None
        skips, y = [], inp

        for i, block in enumerate(self.enc):
            y = self._run(block, y if i == 0 else F.max_pool2d(y, 2), cond, self.film_enc, i)
            skips.append(y)

        y = skips[-1]

        for i in reversed(range(self.depth)):
            y = F.interpolate(y, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            y = self._run(self.dec[i], torch.cat([y, skips[i]], 1), cond, self.film_dec, i)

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
    params = dict(params or {})

    if arch == "unet" and params.get("film", "none") != "none":
        names = channel_names(groups, bands)
        params["cond_channels"] = [i for i, n in enumerate(names) if n.startswith(("light_", "pos_"))]

        if not any(names[i].startswith("light_") for i in params["cond_channels"]):
            params["film"] = "none"
            params.pop("cond_channels")

    model = build_model(arch, in_channels, params)
    spec = {"arch": arch, "params": params, "groups": groups,
            "fourier_bands": bands, "in_channels": in_channels}

    return model, spec
