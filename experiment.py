"""Run DA3-BASE on the rendered scene, score it against ground truth, and export web assets.

Usage: python experiment.py <scene_dir> <web_dir>
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, json, time
import numpy as np
import cv2
import torch

if not torch.cuda.is_available():
    torch.cuda.is_bf16_supported = lambda *a, **k: True
from depth_anything_3.api import DepthAnything3

WHITE_WALL = 3


def rot_err(Ra, Rb):
    R = Ra @ Rb.T
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def c2w(E):
    R, t = E[:3, :3], E[:3, 3]
    return R.T, -R.T @ t


def rel_pose_errors(Ep, Eg):
    """Errors of each view's pose relative to view 0 (scale-free)."""
    out = []
    Rp0, Cp0 = c2w(Ep[0]); Rg0, Cg0 = c2w(Eg[0])
    for i in range(len(Ep)):
        Rpi, Cpi = c2w(Ep[i]); Rgi, Cgi = c2w(Eg[i])
        relp, relg = Rp0.T @ Rpi, Rg0.T @ Rgi
        tp, tg = Rp0.T @ (Cpi - Cp0), Rg0.T @ (Cgi - Cg0)
        tdir = float(np.degrees(np.arccos(np.clip(tp @ tg / (np.linalg.norm(tp) * np.linalg.norm(tg) + 1e-12), -1, 1)))) if i else 0.0
        out.append({"view": i, "gt_rot_deg": round(rot_err(relg, np.eye(3)), 2),
                    "rot_err_deg": round(rot_err(relp, relg), 2), "trans_dir_err_deg": round(tdir, 2)})
    return out


def depth_metrics(pred, gt, mask=None):
    m = np.isfinite(pred) & (pred > 0) & (gt > 0)
    if mask is not None:
        m &= mask
    r = pred[m] / gt[m]
    return {"abs_rel": round(float(np.mean(np.abs(pred[m] - gt[m]) / gt[m])), 4),
            "delta1": round(float(np.mean(np.maximum(r, 1 / r) < 1.25)), 4), "n": int(m.sum())}


def magma(x):
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_MAGMA)[:, 0, ::-1]
    return lut[np.clip(np.nan_to_num(x) * 255, 0, 255).astype(np.uint8)]


def save(path, rgb, q=84):
    cv2.imwrite(path, cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])


def umeyama(src, dst):
    """Similarity transform dst ~ s R src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (xs ** 2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s


def main():
    scene, web = sys.argv[1], sys.argv[2]
    os.makedirs(web, exist_ok=True)
    gt = np.load(os.path.join(scene, "gt.npz"))
    G, IDS, Kg, Eg = gt["depth"], gt["ids"], gt["K"], gt["extrinsics"]
    n = len(G)
    paths = [os.path.join(scene, f"view{i}.png") for i in range(n)]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.time()
    model = DepthAnything3.from_pretrained("depth-anything/DA3-BASE").to(torch.device(dev)).eval()
    load_s = time.time() - t0

    def run(imgs, **kw):
        t = time.time(); p = model.inference(imgs, **kw); return p, time.time() - t

    A, tA = run(paths)                                   # camera head
    B, tB = run(paths, use_ray_pose=True)                # cameras recovered from the ray map
    E4 = np.concatenate([Eg, np.tile([[[0, 0, 0, 1.0]]], (n, 1, 1))], 1)
    Cnd, tC = run(paths, extrinsics=E4, intrinsics=np.repeat(Kg[None], n, 0))  # known poses + K
    singles = [run([p]) for p in paths]

    h, w = A.depth.shape[1:]
    Gr = np.stack([cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST) for g in G])
    Ir = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) for m in IDS])
    white = Ir == WHITE_WALL

    # multi-view: ONE scale for all views (median ratio)
    sA = float(np.median(Gr / A.depth))
    per_view_scale_multi = [float(np.median(Gr[i] / A.depth[i])) for i in range(n)]
    per_view_scale_single = [float(np.median(Gr[i] / s[0].depth[0])) for i, s in enumerate(singles)]
    res = {
        "model": "DA3-BASE (0.12B params, Apache-2.0)", "device": "Apple M5 GPU (PyTorch MPS)" if dev == "mps" else "CPU",
        "n_views": n, "input_res": [int(G.shape[2]), int(G.shape[1])], "proc_res": [int(w), int(h)],
        "seconds": {"load": round(load_s, 1), "multi_camhead": round(tA, 2), "multi_raypose": round(tB, 2),
                    "multi_known_pose": round(tC, 2), "single_each": [round(s[1], 2) for s in singles]},
        "gt_depth_range_m": [round(float(G.min()), 2), round(float(G.max()), 2)],
        "depth": {
            "multi_one_scale": depth_metrics(A.depth * sA, Gr),
            "multi_known_pose_no_alignment": depth_metrics(Cnd.depth, Gr),
            "single_own_scale_each": depth_metrics(np.stack([s[0].depth[0] * k for s, k in zip(singles, per_view_scale_single)]), Gr),
            "single_with_view0_scale": depth_metrics(np.stack([s[0].depth[0] * per_view_scale_single[0] for s in singles]), Gr),
            "multi_white_wall": depth_metrics(A.depth * sA, Gr, white),
            "multi_textured": depth_metrics(A.depth * sA, Gr, ~white),
        },
        "scale": {"multi_global": round(sA, 4), "multi_per_view": [round(x, 4) for x in per_view_scale_multi],
                  "single_per_view": [round(x, 4) for x in per_view_scale_single],
                  "known_pose_median_ratio": round(float(np.median(Gr / Cnd.depth)), 4)},
        "pose_camhead": rel_pose_errors(A.extrinsics, Eg),
        "pose_raypose": rel_pose_errors(B.extrinsics, Eg),
        "intrinsics": {"gt_fx_at_input": float(Kg[0, 0]),
                       "pred_fx_at_input_camhead": [round(float(A.intrinsics[i][0, 0] * G.shape[2] / w), 1) for i in range(n)],
                       "pred_fx_at_input_raypose": [round(float(B.intrinsics[i][0, 0] * G.shape[2] / w), 1) for i in range(n)]},
        "white_wall_pixels": [int(white[i].sum()) for i in range(n)],
    }
    conf = A.conf
    cr = conf.argsort(axis=None).argsort().reshape(conf.shape) / conf.size     # percentile rank over all views
    res["conf_rank_mean"] = {"white_wall": round(float(cr[white].mean()), 3), "rest": round(float(cr[~white].mean()), 3)}

    # ---------- web assets ----------
    inv_all = 1.0 / np.concatenate([Gr.ravel(), (A.depth * sA).ravel()])
    lo, hi = np.percentile(inv_all, 1), np.percentile(inv_all, 99)
    nrm = lambda d: (1.0 / np.maximum(d, 1e-6) - lo) / (hi - lo)
    clo, chi = np.percentile(conf, 2), np.percentile(conf, 98)
    for i in range(n):
        save(f"{web}/view{i}.jpg", A.processed_images[i])
        save(f"{web}/pred{i}.jpg", magma(nrm(A.depth[i] * sA)))
        save(f"{web}/gt{i}.jpg", magma(nrm(Gr[i])))
        save(f"{web}/conf{i}.jpg", magma((conf[i] - clo) / (chi - clo)))
        err = np.abs(A.depth[i] * sA - Gr[i]) / Gr[i]
        save(f"{web}/err{i}.jpg", magma(err / 0.1))
        save(f"{web}/single{i}.jpg", magma(nrm(singles[i][0].depth[0] * per_view_scale_single[0])))

    # fused point cloud in DA3's own frame, scaled to metres with the single global factor sA
    vv, uu = np.mgrid[0:h, 0:w]
    pix = np.stack([uu + 0.5, vv + 0.5, np.ones_like(uu, float)], -1).reshape(-1, 3)
    keep = np.percentile(conf, 30)
    P, Ccol, V = [], [], []
    for i in range(n):
        Rc, Cc = c2w(A.extrinsics[i])
        Xc = (pix @ np.linalg.inv(A.intrinsics[i]).T) * (A.depth[i] * sA).reshape(-1, 1)
        Xw = Xc @ Rc.T + Cc * sA
        m = conf[i].reshape(-1) >= keep
        P.append(Xw[m]); Ccol.append(A.processed_images[i].reshape(-1, 3)[m]); V.append(np.full(m.sum(), i))
    P, Ccol, V = np.concatenate(P), np.concatenate(Ccol), np.concatenate(V)
    sel = np.random.default_rng(0).choice(len(P), size=min(45000, len(P)), replace=False)
    rec = np.zeros(len(sel), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3), ("view", "u1")])
    rec["xyz"], rec["rgb"], rec["view"] = P[sel], Ccol[sel], V[sel]
    rec.tofile(f"{web}/points.bin")

    pc = np.array([c2w(A.extrinsics[i])[1] * sA for i in range(n)])
    gc = np.array([c2w(Eg[i])[1] for i in range(n)])
    s, R, t = umeyama(gc, pc)
    cams = []
    for i in range(n):
        Rp, _ = c2w(A.extrinsics[i]); Rg, _ = c2w(Eg[i])
        cams.append({"pred_center": pc[i].round(4).tolist(), "pred_R": Rp.round(5).tolist(),
                     "gt_center_aligned": (s * R @ gc[i] + t).round(4).tolist(), "gt_R_aligned": (R @ Rg).round(5).tolist(),
                     "fx": round(float(A.intrinsics[i][0, 0]), 1), "w": int(w), "h": int(h)})
    res["cameras"] = cams
    res["n_points"] = int(len(sel))
    json.dump(res, open(f"{web}/results.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("seconds", "depth", "scale", "pose_camhead", "pose_raypose", "intrinsics", "conf_rank_mean")}, indent=1))


if __name__ == "__main__":
    main()
