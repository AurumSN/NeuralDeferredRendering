import numpy as np
import torch
from torch.utils.data import Dataset

from .features import build_features, load_raw, num_channels


class FrameDataset(Dataset):
    def __init__(self, paths, groups, bands, cache_raw=True):
        self.paths = [str(p) for p in paths]
        self.groups = list(groups)
        self.bands = bands
        self._cache = {} if cache_raw else None

    def __len__(self):
        return len(self.paths)

    def _raw(self, i):
        if self._cache is None:
            return load_raw(self.paths[i])

        if i not in self._cache:
            self._cache[i] = load_raw(self.paths[i])

        return self._cache[i]

    def __getitem__(self, i):
        x, y, hit = build_features(self._raw(i), self.groups, self.bands)

        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(hit)


class CachedFrames:
    def __init__(self, paths, groups, bands, device="cpu", dtype=torch.float32):
        self.paths = [str(p) for p in paths]
        self.groups = list(groups)
        self.bands = bands
        self.x = self.y = self.m = None
        n, device = len(self.paths), torch.device(device)

        for i, path in enumerate(self.paths):
            x, y, hit = build_features(load_raw(path), self.groups, self.bands)

            if self.x is None:
                self.x = torch.empty((n,) + x.shape, dtype=dtype, device=device)
                self.y = torch.empty((n,) + y.shape, dtype=dtype, device=device)
                self.m = torch.empty((n,) + hit.shape, dtype=torch.bool, device=device)
            elif x.shape[1:] != self.x.shape[2:]:
                raise ValueError(f"{path}: resolution {x.shape[1]}x{x.shape[2]} differs from "
                                 f"{self.x.shape[2]}x{self.x.shape[3]}; all frames of a split must have the same size")

            self.x[i] = torch.from_numpy(x)
            self.y[i] = torch.from_numpy(y)
            self.m[i] = torch.from_numpy(hit)

    def __len__(self):
        return len(self.paths)

    @property
    def device(self):
        return None if self.x is None else self.x.device

    @property
    def nbytes(self):
        return 0 if self.x is None else sum(t.numel() * t.element_size() for t in (self.x, self.y, self.m))

    def __getitem__(self, i):
        return self.x[i], self.y[i], self.m[i]

    def batches(self, batch_size, shuffle=False, generator=None):
        n = len(self)
        if shuffle:
            if generator is not None:
                torch.empty((), dtype=torch.int64).random_(generator=generator)

            order = torch.randperm(n, generator=generator)
        else:
            order = torch.arange(n)

        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size].to(self.x.device)

            yield self.x[idx], self.y[idx], self.m[idx]


def estimate_cache_bytes(paths, groups, bands, n_frames=None, itemsize=4):
    paths = list(paths)
    n = len(paths) if n_frames is None else n_frames

    if not n:
        return 0

    with np.load(paths[0], allow_pickle=False) as z:
        h, w = z["depth"].shape[:2]

    return n * ((num_channels(groups, bands) + 3) * itemsize + 1) * h * w
