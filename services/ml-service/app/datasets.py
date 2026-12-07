import torch
from torch.utils.data import Dataset

from .features import build_features, load_raw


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
