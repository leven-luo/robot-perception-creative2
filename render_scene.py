"""Tiny numpy ray tracer: a furnished room seen from 4 cameras, with exact ground truth.

Usage: python render_scene.py <out_dir>
Writes view{i}.png, and gt.npz with depth (z-depth, metres), object ids, K, extrinsics (OpenCV w2c, 3x4).
World: Y up. Camera: OpenCV (x right, y down, z forward).
"""
import os, sys
import numpy as np
import cv2

W, H, SS = 640, 480, 2          # output size, supersampling factor
FX = 520.0                      # focal length in output pixels
ROOM = np.array([[-3.0, 0.0, -1.0], [3.0, 2.8, 6.5]])
LIGHT = np.array([0.4, 2.55, 2.6])

# object ids
FLOOR, CEIL, WALL_L, WALL_R, WALL_BACK, WALL_FRONT, BOX1, BOX2, SPHERE, BOX3 = range(10)
NAMES = ["floor", "ceiling", "brick wall", "plain white wall", "back wall", "front wall",
         "cardboard box", "blue box", "ball", "shelf"]
BOXES = [(BOX1, np.array([[-1.7, 0.0, 2.6], [-0.8, 0.85, 3.5]])),
         (BOX2, np.array([[0.7, 0.0, 3.9], [1.6, 0.55, 4.8]])),
         (BOX3, np.array([[-2.95, 0.0, 4.6], [-2.2, 1.7, 6.0]]))]
SPH_C, SPH_R = np.array([0.15, 0.45, 2.5]), 0.45


def hash01(*a):
    v = np.sin(sum(x * k for x, k in zip(a, (12.9898, 78.233, 37.719)))) * 43758.5453
    return v - np.floor(v)


def look_at(C, target, up=np.array([0.0, 1.0, 0.0])):
    f = target - C; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.stack([r, d, f], 1)          # columns: camera x, y, z in world (c2w rotation)


def trace(o, d):
    """o: (3,), d: (N,3). Returns t, id, normal."""
    n = len(d)
    # room interior: exit distance
    inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
    tb = np.where(d > 0, (ROOM[1] - o) * inv, (ROOM[0] - o) * inv)
    ax = np.argmin(tb, 1)
    t = tb[np.arange(n), ax]
    pos = d[np.arange(n), ax] > 0
    ids = np.select([(ax == 1) & ~pos, (ax == 1) & pos, (ax == 0) & ~pos, (ax == 0) & pos, (ax == 2) & pos],
                    [FLOOR, CEIL, WALL_L, WALL_R, WALL_BACK], WALL_FRONT)
    nrm = np.zeros((n, 3)); nrm[np.arange(n), ax] = np.where(pos, -1.0, 1.0)
    for oid, b in BOXES:
        t0 = (b[0] - o) * inv; t1 = (b[1] - o) * inv
        tmin, tmax = np.minimum(t0, t1), np.maximum(t0, t1)
        tn, tf = tmin.max(1), tmax.min(1)
        hit = (tn <= tf) & (tn > 1e-6) & (tn < t)
        a = np.argmax(tmin, 1)
        t = np.where(hit, tn, t); ids = np.where(hit, oid, ids)
        nb = np.zeros((n, 3)); nb[np.arange(n), a] = -np.sign(d[np.arange(n), a])
        nrm = np.where(hit[:, None], nb, nrm)
    oc = o - SPH_C
    bq = d @ oc; c = oc @ oc - SPH_R ** 2; aq = (d * d).sum(1)
    disc = bq * bq - aq * c
    ts = (-bq - np.sqrt(np.maximum(disc, 0))) / aq
    hit = (disc > 0) & (ts > 1e-6) & (ts < t)
    t = np.where(hit, ts, t); ids = np.where(hit, SPHERE, ids)
    p = o + d * t[:, None]
    nrm = np.where(hit[:, None], (p - SPH_C) / SPH_R, nrm)
    return t, ids, nrm


def albedo(p, ids, nrm):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    col = np.full((len(p), 3), 0.8)
    # floor: wooden planks along z
    m = ids == FLOOR
    plank = np.floor(x[m] / 0.22)
    seg = np.floor((z[m] + hash01(plank) * 2) / 1.3)
    tone = 0.75 + 0.35 * hash01(plank, seg)
    grain = 0.9 + 0.1 * np.sin(z[m] * 40 + hash01(plank) * 6 + np.sin(x[m] * 9) * 2)
    gap = (np.abs((x[m] / 0.22) - np.round(x[m] / 0.22)) < 0.03)
    col[m] = (np.array([0.55, 0.36, 0.2]) * (tone * grain)[:, None]) * np.where(gap, 0.45, 1.0)[:, None]
    # brick wall (x = -3)
    m = ids == WALL_L
    row = np.floor(y[m] / 0.09); u = z[m] / 0.22 + 0.5 * (row % 2)
    mort = (np.abs(y[m] / 0.09 - np.round(y[m] / 0.09)) < 0.08) | (np.abs(u - np.round(u)) < 0.04)
    b = 0.8 + 0.3 * hash01(row, np.floor(u))
    col[m] = np.where(mort[:, None], np.array([0.78, 0.76, 0.72]), np.array([0.62, 0.27, 0.18]) * b[:, None])
    # plain white wall (x = +3): deliberately textureless
    col[ids == WALL_R] = [0.93, 0.93, 0.92]
    # back wall: pale paint with framed posters
    m = ids == WALL_BACK
    c = np.tile([0.86, 0.84, 0.78], (m.sum(), 1))
    for (x0, x1, y0, y1), pc in [((-1.9, -0.7, 1.1, 2.1), (0.15, 0.35, 0.6)), ((-0.3, 1.1, 1.0, 1.8), (0.9, 0.62, 0.15)), ((1.5, 2.4, 1.2, 2.3), (0.25, 0.55, 0.35))]:
        inn = (x[m] > x0) & (x[m] < x1) & (y[m] > y0) & (y[m] < y1)
        frame = inn & ~((x[m] > x0 + 0.05) & (x[m] < x1 - 0.05) & (y[m] > y0 + 0.05) & (y[m] < y1 - 0.05))
        stripes = 0.75 + 0.25 * np.sin((x[m] + y[m]) * 25)
        c[inn] = np.array(pc) * stripes[inn, None]
        c[frame] = [0.12, 0.1, 0.09]
    col[m] = c
    col[ids == CEIL] = [0.9, 0.9, 0.9]
    col[ids == WALL_FRONT] = [0.7, 0.72, 0.75]
    # cardboard box with tape and printed label
    m = ids == BOX1
    tape = np.abs(x[m] - (-1.25)) < 0.05
    label = (np.abs(z[m] - 3.05) < 0.18) & (np.abs(y[m] - 0.45) < 0.12)
    c = np.tile([0.72, 0.53, 0.32], (m.sum(), 1)) * (0.92 + 0.08 * np.sin(y[m] * 60))[:, None]
    c[tape] = [0.85, 0.75, 0.55]; c[label] = [0.95, 0.95, 0.93]
    col[m] = c
    m = ids == BOX2
    chk = ((np.floor(x[m] / 0.15) + np.floor(y[m] / 0.15) + np.floor(z[m] / 0.15)) % 2)
    col[m] = np.array([0.12, 0.3, 0.7]) * (0.75 + 0.25 * chk)[:, None]
    m = ids == BOX3
    shelf = (np.abs(y[m] / 0.42 - np.round(y[m] / 0.42)) < 0.06)
    col[m] = np.where(shelf[:, None], [0.3, 0.2, 0.12], np.array([0.5, 0.34, 0.2]) * (0.85 + 0.15 * hash01(np.floor(y[m] / 0.42), np.floor(z[m] / 0.18)))[:, None])
    m = ids == SPHERE
    q = (p[m] - SPH_C) / SPH_R
    band = np.sin(np.arctan2(q[:, 2], q[:, 0]) * 6) > 0
    col[m] = np.where(band[:, None], [0.85, 0.2, 0.2], [0.95, 0.9, 0.85])
    return col


def shade(o, d):
    t, ids, nrm = trace(o, d)
    p = o + d * t[:, None]
    L = LIGHT - p; dist = np.linalg.norm(L, axis=1); Ln = L / dist[:, None]
    ts, _, _ = trace_from(p + nrm * 1e-4, Ln)
    lit = ts > dist - 1e-3
    lam = np.clip((nrm * Ln).sum(1), 0, 1) * lit * (6.0 / (1.0 + dist ** 2))
    ao = 0.35 + 0.15 * np.clip(p[:, 1] / 2.8, 0, 1)
    rgb = albedo(p, ids, nrm) * (ao + 0.75 * lam)[:, None]
    return rgb, t, ids


def trace_from(origins, dirs):
    # per-ray origins: loop in chunks over a shared-origin tracer is not possible, so re-implement via broadcasting
    n = len(dirs)
    inv = 1.0 / np.where(np.abs(dirs) < 1e-12, 1e-12, dirs)
    tb = np.where(dirs > 0, (ROOM[1] - origins) * inv, (ROOM[0] - origins) * inv)
    t = tb.min(1)
    for _, b in BOXES:
        t0 = (b[0] - origins) * inv; t1 = (b[1] - origins) * inv
        tn, tf = np.minimum(t0, t1).max(1), np.maximum(t0, t1).min(1)
        t = np.where((tn <= tf) & (tn > 1e-6) & (tn < t), tn, t)
    oc = origins - SPH_C
    bq = (dirs * oc).sum(1); c = (oc * oc).sum(1) - SPH_R ** 2
    disc = bq * bq - c
    ts = -bq - np.sqrt(np.maximum(disc, 0))
    t = np.where((disc > 0) & (ts > 1e-6) & (ts < t), ts, t)
    return t, None, None


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    K = np.array([[FX, 0, W / 2], [0, FX, H / 2], [0, 0, 1.0]])
    target = np.array([-0.2, 0.9, 4.2])
    centers = [np.array([x, 1.45, z]) for x, z in [(1.1, -0.2), (0.35, -0.35), (-0.4, -0.3), (-1.1, -0.1)]]
    Ks = K.copy(); Ks[:2] *= SS; Ks[0, 2] = W * SS / 2; Ks[1, 2] = H * SS / 2
    vv, uu = np.mgrid[0:H * SS, 0:W * SS]
    pix = np.stack([uu + 0.5, vv + 0.5, np.ones_like(uu, float)], -1).reshape(-1, 3) @ np.linalg.inv(Ks).T
    vg, ug = np.mgrid[0:H, 0:W]
    pixg = np.stack([ug + 0.5, vg + 0.5, np.ones_like(ug, float)], -1).reshape(-1, 3) @ np.linalg.inv(K).T
    depths, idmaps, exts = [], [], []
    for i, C in enumerate(centers):
        R = look_at(C, target)
        rgb, _, _ = shade(C, pix @ R.T)
        rgb = np.clip(rgb, 0, 1) ** (1 / 2.2)
        img = cv2.resize(rgb.reshape(H * SS, W * SS, 3).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f"{out}/view{i}.png", cv2.cvtColor((img * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
        # ground truth at output resolution: since K^-1 p has z = 1, ray parameter t equals z-depth
        t, ids, _ = trace(C, pixg @ R.T)
        depths.append(t.reshape(H, W)); idmaps.append(ids.reshape(H, W))
        Rw2c = R.T
        exts.append(np.hstack([Rw2c, (-Rw2c @ C)[:, None]]))
        print(f"view{i}: depth {t.min():.2f}-{t.max():.2f} m")
    np.savez_compressed(f"{out}/gt.npz", depth=np.array(depths, np.float32), ids=np.array(idmaps, np.int8),
                        K=K, extrinsics=np.array(exts), names=np.array(NAMES))


if __name__ == "__main__":
    main()
