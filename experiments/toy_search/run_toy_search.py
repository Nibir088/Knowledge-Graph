#!/usr/bin/env python3
"""Toy test of the agent search (docs/agent_search.md) with cats and dogs.

Each "scene" is a 1600 x 1600 px synthetic map (a smooth random texture). Positive scenes
contain one cat or dog; negative scenes contain none. Every scene has a "claimed point" =
true centre + random error, like an imprecise registry location.

Objects
  --pets   Oxford-IIIT Pet images with masks: the animal alone is cut out with its mask and
           placed on the map, so the object is the animal (box and outline known).
  --data   cats_vs_dogs photos pasted as whole rectangles (first test; the object is the
           whole photo, room included).

Model: ImageNet ResNet-50 (timm, pretrained). p = probability of any cat or dog class;
Grad-CAM on the last block. Window: fixed 500 x 500 px (resized to 224 for the model).
Optional outline step: SAM (facebook/sam-vit-base) on 500 x 500 windows, prompted with the
Grad-CAM peak and region box.

Methods
  no_search         one window at the claimed point
  agent_v1          first rule-based loop (Grad-CAM region >= 0.4 x max; stop when closed)
  agent_v2          v1 + fixes: larger region (>= 0.2 x max, holes filled), a margin around
                    the region must be looked at, re-centre on the Grad-CAM peak, evidence
                    from several partial views combined (noisy-OR)
  agent_v2_sam      agent_v2, then SAM outline
  exhaustive        every window (stride 250 px) within r_max, v1 region
  exhaustive_sam    every window, v2 region, then SAM outline

    HF_HUB_DISABLE_XET=1 python run_toy_search.py --pets val.parquet --out out/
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
import pyarrow.parquet as pq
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
K_MAX = 10             # max classifier evaluations per node (agents)
THETA_HI, THETA_LO = 0.5, 0.15
ALPHA_V1 = 0.4         # v1: Grad-CAM threshold (fraction of max) for the object region
ALPHA_V2 = 0.2         # v2: lower threshold -> larger region
MARGIN = 3             # v2: cells (30 px) around the region that must be looked at
RECENTRE = WIN / 4     # v2: re-centre on the peak if no window centre is closer than this
SEG_MAX = 4            # SAM calls per node
OBJ_SIZE = (250, 800)  # longer side of the object on the map (px)
DOG = list(range(151, 269))
CAT = list(range(281, 286))
TARGET = DOG + CAT


# ----------------------------------------------------------------------------- objects and scenes
def load_pets(path, n):
    """Oxford-IIIT Pet (raw 256x256 arrays): keep images where the whole animal is visible."""
    out = []
    for r in pq.read_table(path).to_pylist():
        img = np.frombuffer(r["image"], np.uint8).reshape(256, 256, 3)
        m = np.frombuffer(r["mask"], np.uint8).reshape(256, 256) > 0
        border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]).mean()
        if border < 0.03 and 0.1 < m.mean() < 0.6:
            ys, xs = np.where(m)
            sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
            out.append((Image.fromarray(img[sl]), Image.fromarray((m[sl] * 255).astype(np.uint8)), "pet"))
        if len(out) == n:
            break
    return out


def load_photos(path, n):
    """cats_vs_dogs photos; the whole photo is the object."""
    df = pd.read_parquet(path)
    out = []
    for i in range(n):
        row = df.iloc[i % len(df)]
        img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        out.append((img, Image.new("L", img.size, 255), "cat" if int(row["labels"]) == 0 else "dog"))
    return out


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


def make_scenes(objects, n_neg, seed):
    rng = np.random.default_rng(seed)
    scenes = []
    for i in range(len(objects) + n_neg):
        bg = background(rng)
        if i < len(objects):
            obj, mask, label = objects[i]
            r = rng.uniform(*OBJ_SIZE) / max(obj.size)
            size = (max(1, int(obj.width * r)), max(1, int(obj.height * r)))
            obj, mask = obj.resize(size, Image.BICUBIC), mask.resize(size, Image.NEAREST)
            x0 = int(rng.uniform(60, CANVAS - obj.width - 60))
            y0 = int(rng.uniform(60, CANVAS - obj.height - 60))
            bg.paste(obj, (x0, y0), mask)
            gt = np.zeros((CANVAS, CANVAS), bool)
            gt[y0:y0 + obj.height, x0:x0 + obj.width] = np.asarray(mask) > 127
            ys, xs = np.where(gt)
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            claimed = np.clip(np.array(centre) + rng.normal(0, SIGMA_ERR, 2), 0, CANVAS - 1)
        else:
            box, centre, gt, label = None, None, None, "none"
            claimed = rng.uniform(200, CANVAS - 200, 2)
        scenes.append({"id": i, "image": bg, "box": box, "centre": centre, "mask": gt,
                       "claimed": claimed, "label": label})
    return scenes


# ----------------------------------------------------------------------------- models
class Scorer:
    """Classifier + Grad-CAM for one 500 x 500 window."""

    def __init__(self):
        import timm
        self.model = timm.create_model("resnet50.a1_in1k", pretrained=True).eval()
        cfg = self.model.pretrained_cfg
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        self._act = None
        self.model.layer4.register_forward_hook(lambda m, i, o: setattr(self, "_act", o))

    def __call__(self, crop: Image.Image):
        x = torch.from_numpy(np.asarray(crop.resize((224, 224)), dtype=np.float32) / 255).permute(2, 0, 1)[None]
        x = (x - self.mean) / self.std
        prob = self.model(x).softmax(1)[0, TARGET].sum()
        act = self._act
        grad = torch.autograd.grad(torch.log(prob + 1e-8), act)[0]
        cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(WIN, WIN), mode="bilinear", align_corners=False)[0, 0]
        cam = cam / (cam.max() + 1e-8)
        return float(prob.detach()), cam.detach().numpy()


class Segmenter:
    """SAM: outline of the object in one 500 x 500 window from a point and a box prompt."""

    def __init__(self):
        from transformers import SamModel, SamProcessor
        self.model = SamModel.from_pretrained("facebook/sam-vit-base").eval()
        self.proc = SamProcessor.from_pretrained("facebook/sam-vit-base")

    @torch.no_grad()
    def __call__(self, crop, point, box):
        inp = self.proc(images=crop, input_points=[[[list(map(float, point))]]], input_labels=[[[1]]],
                        input_boxes=[[list(map(float, box))]], return_tensors="pt")
        out = self.model(**inp)
        masks = self.proc.image_processor.post_process_masks(
            out.pred_masks, inp["original_sizes"], inp["reshaped_input_sizes"])[0][0]
        best = int(out.iou_scores[0, 0].argmax())
        return masks[best].numpy().astype(bool)


# ----------------------------------------------------------------------------- helpers
def clamp_centre(c):
    h = WIN / 2
    return np.clip(np.asarray(c, dtype=float), h, CANVAS - h)


def window_box(c):
    c = clamp_centre(c)
    x0, y0 = int(round(c[0] - WIN / 2)), int(round(c[1] - WIN / 2))
    return x0, y0, x0 + WIN, y0 + WIN


def cell_centre(iy, ix):
    return np.array([ix * CELL + CELL / 2, iy * CELL + CELL / 2])


def iou(a, b):
    if a is None or b is None:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def mask_box(m):
    ys, xs = np.where(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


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
        self.seg_calls = 0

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
        return p

    def best_p(self):
        return max(q for _, q in self.path)

    def region(self, alpha, fill=False):
        """Object region on the canvas: blob of C >= alpha * max containing the max."""
        m = self.C.max()
        if m < THETA_LO:
            return None
        lab, _ = ndimage.label(self.C >= alpha * m)
        iy, ix = np.unravel_index(self.C.argmax(), self.C.shape)
        reg = lab == lab[iy, ix]
        return ndimage.binary_fill_holes(reg) if fill else reg

    def frontier(self, reg, margin):
        """Unexplored cells within `margin` cells of the region."""
        return ndimage.binary_dilation(reg, iterations=margin) & ~self.E

    def evidence(self, reg):
        """v2: noisy-OR of p over windows (p >= theta_lo) that overlap the region."""
        q = 1.0
        for (x0, y0, x1, y1), p in self.path:
            if p >= THETA_LO and reg[y0 // CELL:y1 // CELL, x0 // CELL:x1 // CELL].any():
                q *= 1 - p
        return 1 - q

    def jump_target(self):
        cand = self.pi * (~self.E) * self.prior_ok
        if cand.max() <= 0:
            return None
        return cell_centre(*np.unravel_index(cand.argmax(), cand.shape))


def region_box(reg):
    ys, xs = np.where(reg)
    return (int(xs.min() * CELL), int(ys.min() * CELL), int((xs.max() + 1) * CELL), int((ys.max() + 1) * CELL))


def region_mask(reg):
    return np.kron(reg, np.ones((CELL, CELL), bool))


def outline(ep, reg, seg):
    """SAM outline started from the Grad-CAM peak; extra windows if the mask is cut at an edge."""
    img = ep.scene["image"]
    peak = cell_centre(*np.unravel_index(ep.C.argmax(), ep.C.shape))
    rb = region_box(reg)
    full = np.zeros((CANVAS, CANVAS), bool)
    centre = clamp_centre(((rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2))
    seen = set()
    for _ in range(SEG_MAX):
        wb = window_box(centre)
        if wb in seen:
            break
        seen.add(wb)
        x0, y0, x1, y1 = wb
        # prompts in window coordinates: the peak (or the window centre if the peak is outside)
        # and the region box clipped to the window
        pt = peak if (x0 <= peak[0] < x1 and y0 <= peak[1] < y1) else np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        box = (max(rb[0], x0) - x0, max(rb[1], y0) - y0, min(rb[2], x1) - x0, min(rb[3], y1) - y0)
        m = seg(img.crop(wb), pt - (x0, y0), box)
        ep.seg_calls += 1
        if not m.any():
            break
        full[y0:y1, x0:x1] |= m
        # cut at a window edge that is not the map edge? then move the window that way
        cut = {"l": int(bool(m[:, 0].any()) and x0 > 0), "r": int(bool(m[:, -1].any()) and x1 < CANVAS),
               "t": int(bool(m[0].any()) and y0 > 0), "b": int(bool(m[-1].any()) and y1 < CANVAS)}
        if not any(cut.values()):
            break
        dx = (WIN / 2) * (cut["r"] - cut["l"])
        dy = (WIN / 2) * (cut["b"] - cut["t"])
        if dx == 0 and dy == 0:
            break
        centre = clamp_centre(np.array(centre) + (dx, dy))
    if not full.any():
        return region_box(reg), region_mask(reg)
    lab, _ = ndimage.label(full)                   # keep the part touching the peak's blob
    keep = lab[int(peak[1]), int(peak[0])]
    if keep == 0:
        keep = np.bincount(lab.ravel())[1:].argmax() + 1
    full = lab == keep
    return mask_box(full), full


# ----------------------------------------------------------------------------- methods
def no_search(scene, scorer, seg=None):
    ep = Episode(scene, scorer)
    p = ep.look(scene["claimed"])
    reg = ep.region(ALPHA_V1)
    if p >= THETA_HI and reg is not None:
        return result(ep, "found", region_box(reg), region_mask(reg))
    return result(ep, "not_found")


def exhaustive(scene, scorer, seg=None, v2=False):
    ep = Episode(scene, scorer)
    cx, cy = scene["claimed"]
    seen = set()
    for dy in np.arange(-R_MAX, R_MAX + 1, 250):
        for dx in np.arange(-R_MAX, R_MAX + 1, 250):
            if math.hypot(dx, dy) > R_MAX:
                continue
            wb = window_box((cx + dx, cy + dy))
            if wb in seen:
                continue
            seen.add(wb)
            ep.look(((wb[0] + wb[2]) / 2, (wb[1] + wb[3]) / 2))
    reg = ep.region(ALPHA_V2, fill=True) if v2 else ep.region(ALPHA_V1)
    if reg is None or ep.best_p() < THETA_HI:
        return result(ep, "not_found")
    if seg is not None:
        return result(ep, "found", *outline(ep, reg, seg))
    return result(ep, "found", region_box(reg), region_mask(reg))


def agent_v1(scene, scorer, seg=None):
    ep = Episode(scene, scorer)
    centre = clamp_centre(scene["claimed"])
    for _ in range(K_MAX):
        ep.look(centre)
        reg = ep.region(ALPHA_V1)
        if reg is not None:
            front = ep.frontier(reg, 1)
            if ep.best_p() >= THETA_HI and not front.any():
                return result(ep, "found", region_box(reg), region_mask(reg))
            if front.any():                                   # shift half a window toward the edge
                ys, xs = np.where(front)
                step = np.array([xs.mean(), ys.mean()]) * CELL + CELL / 2 - centre
                if np.linalg.norm(step) < 1:
                    step = np.array([1.0, 0.0])
                centre = clamp_centre(centre + 0.5 * WIN * step / np.linalg.norm(step))
                continue
        target = ep.jump_target()
        if target is None:
            break
        centre = clamp_centre(target)
    reg = ep.region(ALPHA_V1)
    if reg is not None and ep.best_p() >= THETA_HI:
        return result(ep, "found", region_box(reg), region_mask(reg), note="budget used up")
    return result(ep, "uncertain" if ep.best_p() >= THETA_LO else "not_found")


def agent_v2(scene, scorer, seg=None):
    ep = Episode(scene, scorer)
    centre = clamp_centre(scene["claimed"])
    for _ in range(K_MAX):
        ep.look(centre)
        reg = ep.region(ALPHA_V2, fill=True)
        if reg is not None:
            P = ep.evidence(reg)
            front = ep.frontier(reg, MARGIN)
            if P >= THETA_HI and not front.any():
                return finish(ep, reg, seg)
            # fix 3a: partial view -> look again centred on the Grad-CAM peak
            peak = cell_centre(*np.unravel_index(ep.C.argmax(), ep.C.shape))
            centres = [np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) for b, _ in ep.path]
            if P < THETA_HI and min(np.linalg.norm(peak - c) for c in centres) > RECENTRE:
                centre = clamp_centre(peak)
                continue
            # fix 2: keep looking until a margin around the region has been seen
            if front.any():
                lab, n = ndimage.label(front)
                biggest = np.bincount(lab.ravel())[1:].argmax() + 1
                ys, xs = np.where(lab == biggest)
                centre = clamp_centre(np.array([xs.mean(), ys.mean()]) * CELL + CELL / 2)
                continue
        target = ep.jump_target()
        if target is None:
            break
        centre = clamp_centre(target)
    reg = ep.region(ALPHA_V2, fill=True)
    if reg is not None and ep.evidence(reg) >= THETA_HI:
        return finish(ep, reg, seg, note="budget used up")
    return result(ep, "uncertain" if ep.best_p() >= THETA_LO else "not_found")


def finish(ep, reg, seg, note=""):
    if seg is not None:
        return result(ep, "found", *outline(ep, reg, seg), note=note)
    return result(ep, "found", region_box(reg), region_mask(reg), note=note)


def result(ep, decision, box=None, mask=None, note=""):
    return {"decision": decision, "box": box, "mask": mask, "steps": len(ep.path), "seg_calls": ep.seg_calls,
            "path": ep.path, "canvas": ep.C.copy(), "note": note}


METHODS = {
    "no_search": lambda s, sc, sg: no_search(s, sc),
    "agent_v1": lambda s, sc, sg: agent_v1(s, sc),
    "agent_v2": lambda s, sc, sg: agent_v2(s, sc),
    "agent_v2_sam": lambda s, sc, sg: agent_v2(s, sc, sg),
    "exhaustive": lambda s, sc, sg: exhaustive(s, sc),
    "exhaustive_sam": lambda s, sc, sg: exhaustive(s, sc, sg, v2=True),
}


# ----------------------------------------------------------------------------- evaluation + figures
def evaluate(scenes, results):
    rows = []
    for s, r in zip(scenes, results):
        exists = s["box"] is not None
        pred = r["decision"] == "found"
        row = {"scene": s["id"], "label": s["label"], "decision": r["decision"], "steps": r["steps"],
               "seg_calls": r["seg_calls"], "exists": exists, "exist_correct": pred == exists}
        if exists:
            tc = np.array(s["centre"])
            row["err_before_px"] = float(np.linalg.norm(np.array(s["claimed"]) - tc))
            if pred:
                bc = np.array([(r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2])
                row["err_after_px"] = float(np.linalg.norm(bc - tc))
                row["box_iou"] = iou(r["box"], s["box"])
                inter = (r["mask"] & s["mask"]).sum()
                row["mask_iou"] = float(inter / ((r["mask"] | s["mask"]).sum() + 1e-9))
            else:
                row["err_after_px"] = row["err_before_px"]
                row["box_iou"] = row["mask_iou"] = 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df):
    pos, neg = df[df["exists"]], df[~df["exists"]]
    found = pos[pos["decision"] == "found"]
    return {
        "existence_accuracy": round(df["exist_correct"].mean(), 3),
        "found_rate_positives": round((pos["decision"] == "found").mean(), 3),
        "correct_not_found_negatives": round((neg["decision"] != "found").mean(), 3),
        "box_iou>=0.5": round((pos["box_iou"] >= 0.5).mean(), 3),
        "median_box_iou_found": round(found["box_iou"].median(), 3) if len(found) else 0.0,
        "median_mask_iou_found": round(found["mask_iou"].median(), 3) if len(found) else 0.0,
        "median_error_before_px": round(pos["err_before_px"].median(), 1),
        "median_error_after_px": round(pos["err_after_px"].median(), 1),
        "mean_steps": round(df["steps"].mean(), 2),
        "mean_seg_calls": round(df["seg_calls"].mean(), 2),
    }


def draw(scene, r, path_png, scale=0.5):
    img = scene["image"].copy()
    heat = np.kron(r["canvas"], np.ones((CELL, CELL)))
    heat = (np.clip(heat / (heat.max() + 1e-9), 0, 1) * 255).astype(np.uint8)
    red = Image.new("RGB", img.size, (255, 40, 40))
    img = Image.composite(red, img, Image.fromarray((heat * 0.45).astype(np.uint8)))
    if r["mask"] is not None:                                   # predicted outline in yellow
        edge = r["mask"] & ~ndimage.binary_erosion(r["mask"], iterations=4)
        img = Image.composite(Image.new("RGB", img.size, (255, 230, 0)), img, Image.fromarray(edge.astype(np.uint8) * 255))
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
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pets", type=Path, help="Oxford-IIIT Pet parquet (raw image + mask arrays)")
    src.add_argument("--data", type=Path, help="cats_vs_dogs parquet (image{bytes}, labels)")
    ap.add_argument("--out", type=Path, default=Path("toy_out"))
    ap.add_argument("--n-pos", type=int, default=40)
    ap.add_argument("--n-neg", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--figures", default="", help="scene ids to draw (default: a few examples)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    objects = load_pets(args.pets, args.n_pos) if args.pets else load_photos(args.data, args.n_pos)
    scenes = make_scenes(objects, args.n_neg, args.seed)
    scorer = Scorer()
    methods = args.methods.split(",")
    seg = Segmenter() if any(m.endswith("_sam") for m in methods) else None
    if args.figures:
        picks = [int(x) for x in args.figures.split(",")]
    else:                                                       # largest objects + one negative
        size = [(s["box"][2] - s["box"][0]) * (s["box"][3] - s["box"][1]) if s["box"] else 0 for s in scenes]
        picks = list(np.argsort(size)[::-1][:2]) + [int(np.argsort(size)[len(objects) // 2])] + [len(objects)]
    picks = [int(x) for x in picks]
    summary, per_scene = {}, {}
    for name in methods:
        t = time.time()
        res = [METHODS[name](s, scorer, seg) for s in scenes]
        ev = evaluate(scenes, res)
        summary[name] = {**summarize(ev), "seconds": round(time.time() - t, 1)}
        ev.to_csv(args.out / f"{name}_per_scene.csv", index=False)
        for i, r in enumerate(res):                             # keep full-size masks only for figures
            if i not in picks:
                r["mask"] = None
        per_scene[name] = res
        print(name, json.dumps(summary[name]), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))

    for name in methods:
        if name.startswith("agent"):
            for sid in picks:
                draw(scenes[sid], per_scene[name][sid], args.out / f"{name}_scene{sid}.png")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
