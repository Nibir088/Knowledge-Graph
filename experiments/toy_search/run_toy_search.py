#!/usr/bin/env python3
"""Toy test of the agent search (docs/agent_search.md) with cats and dogs.

Each "scene" is a 1600 x 1600 px synthetic map (a smooth random texture) with one cat or
dog photo pasted at a known place (positives) or no animal (negatives). Every scene has a
"claimed point" = true centre + random error, like an imprecise registry location.

Model: ImageNet ResNet-50 (timm, pretrained). p = probability of any cat or dog class;
Grad-CAM on the last block for that same score. Window: fixed 500 x 500 px (resized to
224 for the model).

Methods compared
  no_search   one window at the claimed point
  rule_based  shift / jump / stop loop of docs/agent_search.md section 5
  exhaustive  every window (stride 250 px) within r_max of the claimed point

    HF_HUB_DISABLE_XET=1 python experiments/toy_search/run_toy_search.py --data sample.parquet --out out/
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage

# ----------------------------------------------------------------------------- settings
CANVAS = 1600          # scene size (px)
WIN = 500              # fixed window (px)
CELL = 10              # resolution of the evidence canvas / belief map (px per cell)
SIGMA_ERR = 250        # claimed-point error, std per axis (px)
SIGMA_PRIOR = 300      # prior distance profile phi (px)
R_MAX = 700            # search radius (px)
K_MAX = 10             # max model evaluations per node (rule-based)
THETA_HI, THETA_LO = 0.5, 0.15
ALPHA = 0.4            # Grad-CAM threshold (fraction of max) for the object region
DOG = list(range(151, 269))
CAT = list(range(281, 286))
TARGET = DOG + CAT


# ----------------------------------------------------------------------------- scenes
def background(rng, size=CANVAS):
    """Smooth multi-scale random texture (no animals)."""
    img = np.zeros((size, size, 3), dtype=np.float32)
    for scale, amp in ((400, 1.0), (100, 0.5), (25, 0.25), (6, 0.12)):
        n = size // scale + 2
        noise = rng.random((n, n, 3)).astype(np.float32)
        up = np.array(Image.fromarray((noise * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC),
                      dtype=np.float32) / 255
        img += amp * up
    img /= img.max()
    base = np.array([0.35, 0.45, 0.30])                     # greenish-brown land
    img = 0.55 * base + 0.45 * img
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def make_scenes(df, n_pos, n_neg, seed):
    rng = np.random.default_rng(seed)
    scenes = []
    for i in range(n_pos + n_neg):
        bg = background(rng)
        if i < n_pos:
            row = df.iloc[i % len(df)]
            obj = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            L = int(rng.uniform(300, 800))                   # longer side: some larger than the window
            r = L / max(obj.size)
            obj = obj.resize((max(1, int(obj.width * r)), max(1, int(obj.height * r))))
            x0 = int(rng.uniform(60, CANVAS - obj.width - 60))
            y0 = int(rng.uniform(60, CANVAS - obj.height - 60))
            bg.paste(obj, (x0, y0))
            box = (x0, y0, x0 + obj.width, y0 + obj.height)
            centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            claimed = np.clip(np.array(centre) + rng.normal(0, SIGMA_ERR, 2), 0, CANVAS - 1)
            label = "cat" if int(row["labels"]) == 0 else "dog"
        else:
            box, centre, label = None, None, "none"
            claimed = rng.uniform(200, CANVAS - 200, 2)
        scenes.append({"id": i, "image": bg, "box": box, "centre": centre, "claimed": claimed, "label": label})
    return scenes


# ----------------------------------------------------------------------------- model + Grad-CAM
class Scorer:
    def __init__(self):
        import timm
        self.model = timm.create_model("resnet50.a1_in1k", pretrained=True).eval()
        cfg = self.model.pretrained_cfg
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        self.calls = 0
        self._act = None
        self.model.layer4.register_forward_hook(lambda m, i, o: setattr(self, "_act", o))

    def __call__(self, crop: Image.Image):
        """crop (WIN x WIN) -> p (cat or dog), Grad-CAM map (WIN x WIN, 0..1)."""
        self.calls += 1
        x = torch.from_numpy(np.asarray(crop.resize((224, 224)), dtype=np.float32) / 255).permute(2, 0, 1)[None]
        x = (x - self.mean) / self.std
        logits = self.model(x)
        prob = logits.softmax(1)[0, TARGET].sum()
        act = self._act
        grad = torch.autograd.grad(torch.log(prob + 1e-8), act)[0]
        cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(WIN, WIN), mode="bilinear", align_corners=False)[0, 0]
        cam = cam / (cam.max() + 1e-8)
        return float(prob.detach()), cam.detach().numpy()


# ----------------------------------------------------------------------------- helpers
def clamp_centre(c):
    h = WIN / 2
    return np.clip(np.asarray(c, dtype=float), h, CANVAS - h)


def window_box(c):
    c = clamp_centre(c)
    x0, y0 = int(round(c[0] - WIN / 2)), int(round(c[1] - WIN / 2))
    return x0, y0, x0 + WIN, y0 + WIN


def iou(a, b):
    if a is None or b is None:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


class Episode:
    """Evidence canvas, explored mask and belief for one node (cell resolution)."""

    def __init__(self, scene, scorer):
        self.scene, self.scorer = scene, scorer
        n = CANVAS // CELL
        self.C = np.zeros((n, n), np.float32)          # evidence canvas (p x Grad-CAM, max-pasted)
        self.E = np.zeros((n, n), bool)                # explored
        yy, xx = np.mgrid[0:n, 0:n] * CELL + CELL / 2
        cx, cy = scene["claimed"]
        d = np.hypot(xx - cx, yy - cy)
        self.prior_ok = d <= R_MAX
        self.pi = np.exp(-0.5 * (d / SIGMA_PRIOR) ** 2) * self.prior_ok
        self.pi /= self.pi.sum()
        self.path = []                                 # (window box, p)

    def look(self, centre):
        x0, y0, x1, y1 = window_box(centre)
        p, cam = self.scorer(self.scene["image"].crop((x0, y0, x1, y1)))
        cs = cam.reshape(WIN // CELL, CELL, WIN // CELL, CELL).mean(axis=(1, 3))
        sl = (slice(y0 // CELL, y1 // CELL), slice(x0 // CELL, x1 // CELL))
        self.C[sl] = np.maximum(self.C[sl], p * cs)
        self.E[sl] = True
        self.pi[sl] *= 0.05 + p * cs                   # belief update inside the window
        s = self.pi.sum()
        if s > 0:
            self.pi /= s
        self.path.append(((x0, y0, x1, y1), p))
        return p, (x0, y0, x1, y1), cs

    def region(self):
        """Object region on the canvas: blob of C >= ALPHA*max containing the max."""
        m = self.C.max()
        if m < THETA_LO:
            return None, m
        lab, _ = ndimage.label(self.C >= ALPHA * m)
        iy, ix = np.unravel_index(self.C.argmax(), self.C.shape)
        return lab == lab[iy, ix], m

    def touches_unexplored(self, reg):
        """Does the region touch explored-area boundary (unexplored cells next to it)?"""
        grown = ndimage.binary_dilation(reg, iterations=1)
        return bool((grown & ~self.E).any())

    def region_box(self, reg):
        ys, xs = np.where(reg)
        return (int(xs.min() * CELL), int(ys.min() * CELL), int((xs.max() + 1) * CELL), int((ys.max() + 1) * CELL))


# ----------------------------------------------------------------------------- methods
def no_search(scene, scorer):
    ep = Episode(scene, scorer)
    p, wb, _ = ep.look(scene["claimed"])
    reg, _ = ep.region()
    found = p >= THETA_HI and reg is not None
    return result(ep, "found" if found else "not_found", ep.region_box(reg) if found else None)


def exhaustive(scene, scorer, stride=250):
    ep = Episode(scene, scorer)
    cx, cy = scene["claimed"]
    seen = set()
    for dy in np.arange(-R_MAX, R_MAX + 1, stride):
        for dx in np.arange(-R_MAX, R_MAX + 1, stride):
            if math.hypot(dx, dy) > R_MAX:
                continue
            wb = window_box((cx + dx, cy + dy))
            if wb in seen:
                continue
            seen.add(wb)
            ep.look(((wb[0] + wb[2]) / 2, (wb[1] + wb[3]) / 2))
    reg, _ = ep.region()
    best = max(p for _, p in ep.path)
    found = best >= THETA_HI and reg is not None
    return result(ep, "found" if found else "not_found", ep.region_box(reg) if found else None)


def rule_based(scene, scorer):
    ep = Episode(scene, scorer)
    centre = clamp_centre(scene["claimed"])
    for k in range(K_MAX):
        p, wb, cs = ep.look(centre)
        reg, m = ep.region()
        best_p = max(q for _, q in ep.path)
        if reg is not None and best_p >= THETA_HI and not ep.touches_unexplored(reg):
            return result(ep, "found", ep.region_box(reg))
        if reg is not None and m >= THETA_LO and ep.touches_unexplored(reg):
            # shift toward where the region leaves the explored area (half a window)
            grown = ndimage.binary_dilation(reg, iterations=1) & ~ep.E
            ys, xs = np.where(grown)
            target = np.array([xs.mean(), ys.mean()]) * CELL + CELL / 2
            step = target - np.array(centre)
            if np.linalg.norm(step) < 1:
                step = np.array([1.0, 0.0])
            centre = clamp_centre(np.array(centre) + 0.5 * WIN * step / np.linalg.norm(step))
            continue
        # jump: most likely unexplored place within r_max
        cand = ep.pi * (~ep.E) * ep.prior_ok
        if cand.max() <= 0:
            break
        iy, ix = np.unravel_index(cand.argmax(), cand.shape)
        centre = clamp_centre((ix * CELL + CELL / 2, iy * CELL + CELL / 2))
    reg, m = ep.region()
    best_p = max(q for _, q in ep.path)
    if reg is not None and best_p >= THETA_HI:
        return result(ep, "found", ep.region_box(reg), note="budget used up")
    return result(ep, "uncertain" if best_p >= THETA_LO else "not_found", None)


def result(ep, decision, box, note=""):
    return {"decision": decision, "box": box, "steps": len(ep.path), "path": ep.path,
            "canvas": ep.C.copy(), "note": note}


# ----------------------------------------------------------------------------- evaluation + figures
def evaluate(scenes, results):
    rows = []
    for s, r in zip(scenes, results):
        exists = s["box"] is not None
        pred = r["decision"] == "found"
        row = {"scene": s["id"], "label": s["label"], "decision": r["decision"], "steps": r["steps"],
               "exists": exists, "exist_correct": pred == exists}
        if exists:
            tc = np.array(s["centre"])
            row["err_before_px"] = float(np.linalg.norm(np.array(s["claimed"]) - tc))
            if pred:
                bc = np.array([(r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2])
                row["err_after_px"] = float(np.linalg.norm(bc - tc))
                row["iou"] = iou(r["box"], s["box"])
                b = s["box"]
                row["centre_in_object"] = bool(b[0] <= bc[0] <= b[2] and b[1] <= bc[1] <= b[3])
            else:
                row["err_after_px"] = row["err_before_px"]
                row["iou"], row["centre_in_object"] = 0.0, False
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df):
    pos, neg = df[df["exists"]], df[~df["exists"]]
    return {
        "existence_accuracy": round(df["exist_correct"].mean(), 3),
        "found_rate_positives": round((pos["decision"] == "found").mean(), 3),
        "correct_not_found_negatives": round((neg["decision"] != "found").mean(), 3),
        "success_iou>=0.5": round((pos["iou"] >= 0.5).mean(), 3),
        "corrected_centre_inside_object": round(pos["centre_in_object"].mean(), 3),
        "median_error_before_px": round(pos["err_before_px"].median(), 1),
        "median_error_after_px": round(pos["err_after_px"].median(), 1),
        "mean_steps": round(df["steps"].mean(), 2),
    }


def draw(scene, r, path_png, scale=0.5):
    img = scene["image"].copy()
    heat = np.kron(r["canvas"], np.ones((CELL, CELL)))
    heat = (np.clip(heat / (heat.max() + 1e-9), 0, 1) * 255).astype(np.uint8)
    red = Image.new("RGB", img.size, (255, 40, 40))
    img = Image.composite(red, img, Image.fromarray((heat * 0.55).astype(np.uint8)))
    d = ImageDraw.Draw(img)
    for i, (wb, p) in enumerate(r["path"]):
        d.rectangle(wb, outline=(0, 220, 255), width=4)
        d.text((wb[0] + 8, wb[1] + 6), f"{i + 1}: p={p:.2f}", fill=(0, 220, 255))
    if scene["box"]:
        d.rectangle(scene["box"], outline=(0, 255, 0), width=6)
    if r["box"]:
        d.rectangle(r["box"], outline=(255, 230, 0), width=6)
    cx, cy = scene["claimed"]
    d.line((cx - 25, cy - 25, cx + 25, cy + 25), fill=(255, 0, 0), width=8)
    d.line((cx - 25, cy + 25, cx + 25, cy - 25), fill=(255, 0, 0), width=8)
    d.text((12, 10), f"scene {scene['id']} ({scene['label']}): {r['decision']} in {r['steps']} steps",
           fill=(255, 255, 255))
    img.resize((int(CANVAS * scale), int(CANVAS * scale))).save(path_png)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="parquet with columns image{bytes}, labels (0 cat, 1 dog)")
    ap.add_argument("--out", type=Path, default=Path("toy_out"))
    ap.add_argument("--n-pos", type=int, default=40)
    ap.add_argument("--n-neg", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    df = pd.read_parquet(args.data)
    scenes = make_scenes(df, args.n_pos, args.n_neg, args.seed)
    scorer = Scorer()
    summary, per_scene = {}, {}
    for name, fn in (("no_search", no_search), ("rule_based", rule_based), ("exhaustive", exhaustive)):
        t = time.time()
        res = [fn(s, scorer) for s in scenes]
        ev = evaluate(scenes, res)
        summary[name] = {**summarize(ev), "seconds": round(time.time() - t, 1)}
        ev.to_csv(args.out / f"{name}_per_scene.csv", index=False)
        per_scene[name] = res
        print(name, json.dumps(summary[name]))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    # figures: rule-based examples (corrected, large object, negative)
    rb = per_scene["rule_based"]
    ev = pd.read_csv(args.out / "rule_based_per_scene.csv")
    picks = []
    pos = ev[ev["exists"]].copy()
    pos["shift"] = pos["err_before_px"] - pos["err_after_px"]
    picks += pos.sort_values("shift", ascending=False)["scene"].head(2).tolist()
    big = [s["id"] for s in scenes if s["box"] and (s["box"][2] - s["box"][0]) > WIN]
    picks += big[:1]
    picks += ev[~ev["exists"]]["scene"].head(1).tolist()
    picks += ev[ev["exists"] & (ev["decision"] != "found")]["scene"].head(1).tolist()
    for sid in dict.fromkeys(picks):
        draw(scenes[sid], rb[sid], args.out / f"rule_based_scene{sid}.png")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
