import numpy as np

GROUPS = ("normal", "view", "light", "material", "uv", "position", "depth")

LIGHT_REF_DIST = 4.0
POS_SCALE, DEPTH_SCALE, UV_SCALE = 6.0, 10.0, 0.1
MATERIAL_NAMES = ("brick", "grass", "wood")


def check_groups(groups):
    groups = list(groups)
    unknown = [g for g in groups if g not in GROUPS]

    if unknown or not groups:
        raise ValueError(f"groups must be a non-empty subset of {GROUPS}, got {groups}")

    return [g for g in GROUPS if g in groups]


def _group_names(group, bands):
    if group == "normal":
        return [f"normal_{a}" for a in "xyz"]

    if group == "view":
        return [f"view_{a}" for a in "xyz"]

    if group == "light":
        return [f"light_dir_{a}" for a in "xyz"] + ["light_atten", "light_r", "light_g", "light_b"]

    if group == "material":
        return [f"mat_{n}" for n in MATERIAL_NAMES]

    if group == "uv":
        names = ["u", "v"]

        for k in range(bands):
            names += [f"{fn}_{axis}{k}" for axis in "uv" for fn in ("sin", "cos")]

        return names

    if group == "position":
        return [f"pos_{a}" for a in "xyz"]

    return ["depth"]


def channel_names(groups, bands):
    return [n for g in check_groups(groups) for n in _group_names(g, bands)]


def num_channels(groups, bands):
    return len(channel_names(groups, bands))


def load_raw(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def build_features(raw, groups, bands):
    groups = check_groups(groups)
    mat = raw["material"]
    hit = mat > 0
    pos = raw["position"].astype(np.float32)
    maps = []

    def unit_and_dist(vec):
        dist = np.linalg.norm(vec, axis=-1, keepdims=True)

        return vec / np.maximum(dist, 1e-6), dist[..., 0]

    for g in groups:
        if g == "normal":
            n = raw["normal"].astype(np.float32)
            maps += [n[..., i] for i in range(3)]
        elif g == "view":
            v, _ = unit_and_dist(raw["cam_pos"].astype(np.float32) - pos)
            maps += [v[..., i] for i in range(3)]
        elif g == "light":
            l, dist = unit_and_dist(raw["light_pos"].astype(np.float32) - pos)
            atten = np.clip((LIGHT_REF_DIST / np.maximum(dist, 1e-6)) ** 2, 0.0, 4.0)
            color = raw["light_color"].astype(np.float32)
            maps += [l[..., i] for i in range(3)] + [atten]
            maps += [np.full(mat.shape, color[i], np.float32) for i in range(3)]
        elif g == "material":
            maps += [(mat == i + 1).astype(np.float32) for i in range(len(MATERIAL_NAMES))]
        elif g == "uv":
            uv = raw["uv"].astype(np.float32)
            u, v = uv[..., 0], uv[..., 1]
            maps += [u * UV_SCALE, v * UV_SCALE]

            for k in range(bands):
                freq = 2.0 * np.pi * 2 ** k

                for t in (u, v):
                    maps += [np.sin(freq * t), np.cos(freq * t)]
        elif g == "position":
            maps += [pos[..., i] / POS_SCALE for i in range(3)]
        else:
            maps.append(raw["depth"].astype(np.float32) / DEPTH_SCALE)

    x = np.stack(maps).astype(np.float32) * hit[None]
    y = np.ascontiguousarray(np.moveaxis(raw["target"].astype(np.float32), -1, 0))

    return x, y, hit
