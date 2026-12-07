from torch import nn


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


ARCHITECTURES = {"mlp": PixelMLP}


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
