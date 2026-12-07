#!/usr/bin/env python3
"""Генератор синтетического датасета для нейросетевого deferred shading.

Для каждого кадра сохраняется G-buffer (то, что видит финальный проход освещения)
и эталонное изображение, посчитанное аналитическим рендерером на numpy
(трассировка лучей + тени + Blinn-Phong). Нужен только numpy; Pillow нужен лишь
для картинки-превью.

    python scripts/generate_dataset.py --out data --scenes 30 --frames-per-scene 10 --size 128

Один кадр = один файл <out>/s<сцена>_f<кадр>.npz со следующими массивами
(H = W = size, все векторы в мировых координатах, float16 если не сказано иное):

    depth      (H, W)     линейная глубина вдоль оси камеры, 0 для неба
    normal     (H, W, 3)  единичные нормали, 0 для неба
    position   (H, W, 3)  позиция точки в мире, 0 для неба
    uv         (H, W, 2)  текстурные координаты в метрах (период текстур задан в метрах)
    material   (H, W)     uint8: 0 небо, 1 кирпич, 2 трава, 3 дерево
    target     (H, W, 3)  эталонное изображение, линейное RGB в [0, 1]
    light_pos (3), light_color (3; цвет * интенсивность), cam_pos (3), cam_target (3),
    fov_deg, scene_id, frame_id, seed (float32/int32), split (строка: train/val/test)

Разбиение train/val/test делается по СЦЕНАМ, а не по кадрам: в тесте остаются
геометрия и расстановка объектов, которых сеть не видела.
Весь датасет детерминированно воспроизводится из --seed.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- материалы
SKY, BRICK, GRASS, WOOD = 0, 1, 2, 3
MATERIAL_NAMES = {SKY: "sky", BRICK: "brick", GRASS: "grass", WOOD: "wood"}
# средний цвет материала (при --tex-amp 0 кадры используют только его)
FLAT_ALBEDO = {BRICK: (0.52, 0.28, 0.20), GRASS: (0.22, 0.47, 0.12), WOOD: (0.52, 0.34, 0.18)}
# индексация по id материала: коэффициент зеркальной составляющей и блеск (Blinn-Phong)
KS = np.array([0.0, 0.04, 0.03, 0.30])
SHININESS = np.array([1.0, 8.0, 4.0, 48.0])

SKY_COLOR = np.array([0.45, 0.60, 0.85])
AMBIENT = 0.12
AMBIENT_COLOR = np.array([0.8, 0.9, 1.0])
LIGHT_REF_DIST = 4.0
EPS = 1e-3
SCENE_CENTER = np.array([0.0, 0.6, 2.5])


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# --------------------------------------------------------------------------- процедурные текстуры
def _hash(a, b=0.0):
    x = np.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return x - np.floor(x)


def tex_brick(u, v):
    bw, bh, m = 0.40, 0.15, 0.015
    row = np.floor(v / bh)
    uu = u + 0.5 * bw * (row % 2)
    col = np.floor(uu / bw)
    mortar = ((uu - col * bw) < m) | ((v - row * bh) < m)
    tint = 0.75 + 0.5 * _hash(col, row)
    brick = np.array([0.55, 0.22, 0.16]) * tint[:, None]
    return np.where(mortar[:, None], np.array([0.62, 0.60, 0.55]), brick)


def tex_grass(u, v):
    n = 0.5 + 0.25 * np.sin(3.1 * u + 1.7 * v) + 0.25 * np.sin(5.3 * v - 2.3 * u + 1.0)
    dark, light = np.array([0.15, 0.40, 0.10]), np.array([0.28, 0.55, 0.15])
    return dark + (light - dark) * n[:, None]


def tex_wood(u, v):
    pw = 0.20
    plank = np.floor(v / pw)
    tint = 0.85 + 0.3 * _hash(plank, 3.0)
    off = _hash(plank, 7.0) * 2 * np.pi
    grain = 0.5 + 0.5 * np.sin(2 * np.pi * (2.5 * u + 0.15 * np.sin(9.0 * v + off)) + off)
    base = np.array([0.42, 0.26, 0.12])
    col = (base + 0.18 * grain[:, None] * np.array([1.0, 0.75, 0.5])) * tint[:, None]
    gap = (v - plank * pw) < 0.008
    return np.where(gap[:, None], 0.35 * base, col)


TEXTURES = {BRICK: tex_brick, GRASS: tex_grass, WOOD: tex_wood}


def albedo(mat, uv, amp):
    """amp = 0 — плоский цвет материала, amp = 1 — полная процедурная текстура."""
    out = np.zeros((mat.size, 3))
    for m, tex in TEXTURES.items():
        s = mat == m
        if s.any():
            flat = np.array(FLAT_ALBEDO[m])
            out[s] = flat + amp * (tex(uv[s, 0], uv[s, 1]) - flat)
    return out


# --------------------------------------------------------------------------- геометрия
def make_plane(axis, sign, offset, mat):
    """Плоскость coord[axis] == offset, нормаль = sign * e_axis (смотрит внутрь комнаты)."""
    return dict(kind="plane", axis=axis, sign=sign, offset=offset, mat=mat)


def make_sphere(center, radius, mat):
    return dict(kind="sphere", center=np.asarray(center, float), radius=radius, mat=mat)


def make_box(center, half, mat):
    c, h = np.asarray(center, float), np.asarray(half, float)
    return dict(kind="box", center=c, half=h, lo=c - h, hi=c + h, mat=mat)


def intersect(p, o, d):
    """Расстояние вдоль луча до примитива (inf — нет пересечения). d — единичные векторы."""
    kind = p["kind"]
    if kind == "plane":
        a = p["axis"]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (p["offset"] - o[:, a]) / d[:, a]
        return np.where(t > EPS, t, np.inf)
    if kind == "sphere":
        oc = o - p["center"]
        b = np.einsum("ij,ij->i", oc, d)
        c = np.einsum("ij,ij->i", oc, oc) - p["radius"] ** 2
        disc = b * b - c
        sq = np.sqrt(np.maximum(disc, 0.0))
        t0, t1 = -b - sq, -b + sq
        t = np.where(t0 > EPS, t0, t1)
        return np.where((disc >= 0) & (t > EPS), t, np.inf)
    # box (AABB, метод slab)
    inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
    t1, t2 = (p["lo"] - o) * inv, (p["hi"] - o) * inv
    tmin = np.minimum(t1, t2).max(axis=1)
    tmax = np.maximum(t1, t2).min(axis=1)
    return np.where((tmax >= tmin) & (tmin > EPS), tmin, np.inf)


def trace(prims, o, d):
    best = np.full(len(d), np.inf)
    idx = np.full(len(d), -1, dtype=np.int32)
    for i, p in enumerate(prims):
        t = intersect(p, o, d)
        closer = t < best
        best[closer] = t[closer]
        idx[closer] = i
    return best, idx


def occluded(prims, o, d, max_t):
    occ = np.zeros(len(d), bool)
    for p in prims:
        occ |= intersect(p, o, d) < max_t
    return occ


def surface(prims, idx, pos):
    """Нормали, материал и uv в точках попадания (idx >= 0 для всех строк)."""
    n = np.zeros_like(pos)
    mat = np.zeros(len(idx), np.uint8)
    uv = np.zeros((len(idx), 2))
    for i, p in enumerate(prims):
        s = idx == i
        if not s.any():
            continue
        q = pos[s]
        if p["kind"] == "plane":
            nn = np.zeros_like(q)
            nn[:, p["axis"]] = p["sign"]
        elif p["kind"] == "sphere":
            nn = unit(q - p["center"])
        else:
            loc = (q - p["center"]) / p["half"]
            ax = np.abs(loc).argmax(axis=1)
            r = np.arange(len(q))
            nn = np.zeros_like(q)
            nn[r, ax] = np.sign(loc[r, ax])
        n[s], mat[s] = nn, p["mat"]
        if p["kind"] == "sphere":
            u = np.arctan2(nn[:, 2], nn[:, 0]) * p["radius"]
            v = np.arcsin(np.clip(nn[:, 1], -1, 1)) * p["radius"]
        else:
            ax = np.abs(nn).argmax(axis=1)
            u = np.where(ax == 0, q[:, 2], q[:, 0])
            v = np.where(ax == 1, q[:, 2], q[:, 1])
        uv[s] = np.stack([u, v], axis=1)
    return n, mat, uv


# --------------------------------------------------------------------------- сцена, камера, свет
def build_scene(rng):
    """Комната: пол, задняя стена, иногда боковая, 3-6 объектов (сферы и ящики)."""
    prims = [make_plane(1, +1, 0.0, int(rng.choice([GRASS, WOOD])))]
    wall_z = rng.uniform(5.5, 7.0)
    prims.append(make_plane(2, -1, wall_z, int(rng.choice([BRICK, WOOD], p=[0.75, 0.25]))))
    room_x = rng.uniform(5.5, 6.5)
    if rng.random() < 0.6:
        sgn = int(rng.choice([-1, 1]))
        prims.append(make_plane(0, -sgn, sgn * room_x, int(rng.choice([BRICK, WOOD]))))

    placed = []
    for _ in range(int(rng.integers(3, 7))):
        is_sphere = rng.random() < 0.5
        if is_sphere:
            r = rng.uniform(0.3, 0.8)
            half, occ = (r, r, r), r
        else:
            half = (rng.uniform(0.25, 0.7), rng.uniform(0.25, 0.9), rng.uniform(0.25, 0.7))
            occ = max(half[0], half[2]) * 1.42
        for _ in range(50):
            x, z = rng.uniform(-2.5, 2.5), rng.uniform(0.0, 4.5)
            if all(np.hypot(x - px, z - pz) >= occ + pr + 0.1 for px, pz, pr in placed):
                mat = int(rng.choice([BRICK, GRASS, WOOD]))
                if is_sphere:
                    prims.append(make_sphere((x, half[1], z), half[1], mat))
                else:
                    prims.append(make_box((x, half[1], z), half, mat))
                placed.append((x, z, occ))
                break
    return dict(prims=prims, room_x=room_x, wall_z=wall_z)


def sample_camera(rng):
    yaw = np.radians(rng.uniform(-45, 45))
    dist, height = rng.uniform(5.0, 7.0), rng.uniform(1.0, 3.0)
    eye = np.array([SCENE_CENTER[0] + dist * np.sin(yaw), height, SCENE_CENTER[2] - dist * np.cos(yaw)])
    look_at = SCENE_CENTER + rng.normal(0, [0.2, 0.1, 0.2])
    return eye, look_at, rng.uniform(45, 65)


def sample_light(rng, scene):
    """Точечный источник над комнатой; цвет = интенсивность * слегка тёплый/холодный белый."""
    for _ in range(100):
        az, el = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(25, 80))
        dist = rng.uniform(3.0, 6.0)
        pos = SCENE_CENTER + dist * np.array([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)])
        if pos[1] > 1.0 and abs(pos[0]) < scene["room_x"] - 0.5 and pos[2] < scene["wall_z"] - 0.5:
            break
    else:
        pos = SCENE_CENTER + np.array([0.0, 4.0, -1.0])
    temp = rng.uniform(-1, 1)
    color = rng.uniform(0.8, 1.4) * np.array([1 + 0.1 * temp, 1.0, 1 - 0.1 * temp])
    return pos, color


# --------------------------------------------------------------------------- рендер кадра
def render_frame(scene, eye, look_at, fov_deg, light_pos, light_color, size, tex_amp):
    prims = scene["prims"]
    fwd = unit(look_at - eye)
    right = unit(np.cross(fwd, [0.0, 1.0, 0.0]))
    up = np.cross(right, fwd)
    half = np.tan(np.radians(fov_deg) / 2)
    k = ((np.arange(size) + 0.5) / size * 2 - 1) * half
    sx, sy = np.meshgrid(k, -k)
    d = unit(fwd + sx[..., None] * right + sy[..., None] * up).reshape(-1, 3)
    o = np.broadcast_to(eye, d.shape)

    t, idx = trace(prims, o, d)
    hit = idx >= 0
    n_px = size * size
    pos, nrm, uv = np.zeros((n_px, 3)), np.zeros((n_px, 3)), np.zeros((n_px, 2))
    mat, depth = np.zeros(n_px, np.uint8), np.zeros(n_px)
    rgb = np.tile(SKY_COLOR, (n_px, 1))

    ph = o[hit] + t[hit, None] * d[hit]
    nh, mh, uvh = surface(prims, idx[hit], ph)
    alb = albedo(mh, uvh, tex_amp)

    to_l = light_pos - ph
    dist = np.linalg.norm(to_l, axis=1)
    l = to_l / dist[:, None]
    ndl = np.clip((nh * l).sum(1), 0, None)
    vis = ~occluded(prims, ph + nh * 2 * EPS, l, dist)
    atten = (LIGHT_REF_DIST / dist) ** 2
    h = unit(l - d[hit])
    ndh = np.clip((nh * h).sum(1), 0, None)
    spec = KS[mh] * ndh ** SHININESS[mh] * (ndl > 0) * vis * atten
    amb = alb * AMBIENT * AMBIENT_COLOR * (0.6 + 0.4 * nh[:, 1])[:, None]
    rgb[hit] = amb + alb * light_color * (ndl * vis * atten)[:, None] + spec[:, None] * light_color

    pos[hit], nrm[hit], uv[hit], mat[hit] = ph, nh, uvh, mh
    depth[hit] = t[hit] * (d[hit] @ fwd)
    return dict(
        depth=depth.reshape(size, size).astype(np.float16),
        normal=nrm.reshape(size, size, 3).astype(np.float16),
        position=pos.reshape(size, size, 3).astype(np.float16),
        uv=uv.reshape(size, size, 2).astype(np.float16),
        material=mat.reshape(size, size),
        target=np.clip(rgb, 0, 1).reshape(size, size, 3).astype(np.float16),
    )


# --------------------------------------------------------------------------- превью
PALETTE = np.array([[110, 160, 220], [170, 70, 50], [60, 140, 40], [140, 95, 50]], np.uint8)


def make_panel(fr):
    """target | normal | material | depth — одним рядом."""
    sky = fr["material"] == 0
    tgt = (np.clip(fr["target"].astype(np.float32), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    nrm = ((fr["normal"].astype(np.float32) * 0.5 + 0.5) * 255).astype(np.uint8)
    nrm[sky] = 0
    dep = fr["depth"].astype(np.float32)
    g = ((1 - dep / max(float(dep.max()), 1e-6)) * 255).astype(np.uint8)
    g[sky] = 0
    return np.concatenate([tgt, nrm, PALETTE[fr["material"]], np.repeat(g[..., None], 3, axis=2)], axis=1)


# --------------------------------------------------------------------------- main
def assign_splits(n_scenes, rng):
    splits = np.array(["train"] * n_scenes, dtype=object)
    if n_scenes >= 3:
        n_val = n_test = max(1, round(0.15 * n_scenes))
        order = rng.permutation(n_scenes)
        splits[order[:n_val]] = "val"
        splits[order[n_val:n_val + n_test]] = "test"
    return splits


def main():
    ap = argparse.ArgumentParser(description="Generate a synthetic dataset for neural deferred shading.")
    ap.add_argument("--out", default="data", help="output directory for .npz files (default: data)")
    ap.add_argument("--scenes", type=int, default=30)
    ap.add_argument("--frames-per-scene", type=int, default=10)
    ap.add_argument("--size", type=int, default=128, help="frame resolution (size x size)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tex-amp", type=float, default=0.5, help="0 = flat material color, 1 = full procedural texture")
    ap.add_argument("--preview", default="docs/dataset_preview.png", help="where to save the preview image (empty string = skip)")
    ap.add_argument("--preview-rows", type=int, default=8)
    a = ap.parse_args()
    if a.scenes < 1 or a.frames_per_scene < 1 or a.size < 8 or not 0 <= a.tex_amp <= 1:
        ap.error("scenes >= 1, frames-per-scene >= 1, size >= 8, 0 <= tex-amp <= 1")

    Image = None
    if a.preview:
        try:
            from PIL import Image
        except ImportError:
            print("Pillow is not installed, preview skipped (pip install pillow)", file=sys.stderr)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = assign_splits(a.scenes, np.random.default_rng([a.seed, 999_999]))
    total = a.scenes * a.frames_per_scene
    preview_ids = set(np.linspace(0, total - 1, min(a.preview_rows, total)).astype(int).tolist())
    panels, written = [], set()
    mat_px, split_frames = np.zeros(4, np.int64), {"train": 0, "val": 0, "test": 0}
    t0, n = time.time(), 0

    for s in range(a.scenes):
        scene = build_scene(np.random.default_rng([a.seed, s]))
        for f in range(a.frames_per_scene):
            rng = np.random.default_rng([a.seed, s, f + 1])
            eye, look_at, fov = sample_camera(rng)
            light_pos, light_color = sample_light(rng, scene)
            fr = render_frame(scene, eye, look_at, fov, light_pos, light_color, a.size, a.tex_amp)
            name = f"s{s:03d}_f{f:02d}.npz"
            np.savez_compressed(
                out / name, **fr,
                light_pos=light_pos.astype(np.float32), light_color=light_color.astype(np.float32),
                cam_pos=eye.astype(np.float32), cam_target=look_at.astype(np.float32),
                fov_deg=np.float32(fov), scene_id=np.int32(s), frame_id=np.int32(f),
                seed=np.int32(a.seed), split=np.array(splits[s]),
            )
            written.add(name)
            mat_px += np.bincount(fr["material"].ravel(), minlength=4)
            split_frames[splits[s]] += 1
            if Image is not None and n in preview_ids:
                panels.append(make_panel(fr))
            n += 1
        print(f"scene {s + 1}/{a.scenes} [{splits[s]}]  {time.time() - t0:.1f} s", flush=True)

    if Image is not None and panels:
        Path(a.preview).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(panels, axis=0)).save(a.preview)
        print(f"preview: {a.preview} (columns: target | normal | material | depth)")

    size_mb = sum((out / w).stat().st_size for w in written) / 1e6
    print(f"\nframes: {n} ({a.size}x{a.size}), scenes: {a.scenes}, size on disk: {size_mb:.1f} MB")
    print("frames per split:", split_frames)
    share = mat_px / mat_px.sum()
    print("pixel share:", ", ".join(f"{MATERIAL_NAMES[i]} {share[i]:.1%}" for i in range(4)))
    stale = sorted(p.name for p in out.glob("*.npz") if p.name not in written)
    if stale:
        print(f"WARNING: {out} contains {len(stale)} stale .npz files from previous runs", file=sys.stderr)


if __name__ == "__main__":
    main()
