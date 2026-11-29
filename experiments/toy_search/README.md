# Toy test of the agent search (cats and dogs)

A small check of the search loop in `docs/agent_search.md` before using satellite images.

**Setup**
- 50 scenes of 1600 × 1600 px with a noisy background. 40 scenes have one cat or dog photo
  pasted in (longer side 300–800 px). 10 scenes have no animal.
- Claimed point = true centre + Gaussian error (σ = 250 px). Scenes with no animal get a random point.
- Window 500 × 500 px. Model: pretrained ResNet-50 (timm `resnet50.a1_in1k`).
  p = summed softmax over the ImageNet cat and dog classes. Grad-CAM on the last block.
- Images: Hugging Face `hf-internal-testing/cats_vs_dogs_sample`.

**Run**
```
HF_HUB_DISABLE_XET=1 python3 run_toy_search.py --data <sample.parquet> --out <out_dir>
```

**Result (40 scenes with an animal, 10 without)**

| Method | Correct present/absent | Found | Median error (before → after) | Box IoU ≥ 0.5 | Steps |
|---|---:|---:|---:|---:|---:|
| No search | 0.70 | 0.63 | 307 → 120 px | 0.03 | 1 |
| Rule-based agent | 0.94 | 0.93 | 307 → 48 px | 0.25 | 4.3 |
| Exhaustive | 0.96 | 0.95 | 307 → 50 px | 0.58 | 16.7 |

All three methods were correct on every scene with no animal.

**Finding.** The agent finds the object about as well as the exhaustive search, with a quarter
of the steps. Its box is too small: Grad-CAM marks the animal's face, not the whole object,
and the agent stops as soon as that small region is closed.

## Test 2: fixes (Oxford-IIIT Pet, animal cut out with its mask)

The object is now the animal itself (cut out with its mask), so the true box and outline are
known. Data: `val.parquet` of Hugging Face `mattidebeer/Oxford-IIIT-Pet-Augmented` (140 MB).

```
curl -L -o val.parquet https://huggingface.co/datasets/mattidebeer/Oxford-IIIT-Pet-Augmented/resolve/main/val.parquet
HF_HUB_DISABLE_XET=1 python3 run_toy_search.py --pets val.parquet --out out/
```

Fixes in `agent_v2`:
1. Larger region: Grad-CAM ≥ 0.2 × max (was 0.4), holes filled.
2. Stop only when a 30 px margin around the region has been looked at.
3. Partial views: re-centre the window on the Grad-CAM peak; combine p of all windows that see
   the region (noisy-OR) instead of the single best p.
4. `agent_v2_sam`: outline with SAM (`facebook/sam-vit-base`) on a 500 × 500 window, prompted
   with the Grad-CAM peak and region box; more windows if the outline is cut at a window edge.

| Method | Correct present/absent | Found | Error before → after | Box IoU ≥ 0.5 | Median box IoU | Median outline IoU | Steps | SAM calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No search | 0.72 | 0.65 | 307 → 120 px | 0.05 | 0.26 | 0.29 | 1 | 0 |
| Agent v1 | 0.96 | 0.95 | 307 → 71 px | 0.25 | 0.40 | 0.37 | 4.2 | 0 |
| Agent v2 | 0.96 | 0.95 | 307 → 56 px | 0.78 | 0.59 | 0.56 | 4.4 | 0 |
| **Agent v2 + SAM** | 0.96 | 0.95 | **307 → 30 px** | **0.83** | **0.82** | **0.83** | 4.4 | 1.0 |
| Exhaustive | 0.94 | 0.93 | 307 → 49 px | 0.68 | 0.58 | 0.57 | 16.6 | 0 |
| Exhaustive + SAM | 0.94 | 0.93 | 307 → 11 px | 0.83 | 0.84 | 0.88 | 16.6 | 0.9 |

40 scenes with an animal, 10 without (all methods correct on every empty scene). Median
IoU is over found scenes. SAM takes ~5 s per call on CPU.

Remaining failures: 2 animals not found (scenes 12, 39); SAM sometimes outlines a part
(scene 7: only the ear).
