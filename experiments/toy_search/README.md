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
