# Agent search: finding the true location of each node

Draft v0.1 (for discussion). Year: 2025. Node types: CAFO, sewage treatment plant,
industrial facility, waterbody. Agents run in parallel, one per node, without
communication.

## 1. The problem

Every node has a **claimed location**, a point from its source data (state CAFO list,
EPA geocode, NHD). The point can be wrong: off the site, at an office or town centre, or
there may be no object at all.

**Goal.** For each node, look at 2025 satellite images around the claimed point and
either

- find the **whole** object and return a box around it, or
- conclude that the object is **not there**,

using as few model evaluations as possible.

## 2. Inputs

| Input | Meaning |
|---|---|
| Node `v` | ID, type `τ`, claimed point `ℓ̂`, metadata `m` (name, animal type, industry, NHD type, …) |
| Imagery `I` | 2025 image mosaic at a fixed resolution `g` (e.g. NAIP, 0.6 m per pixel) |
| Window | a fixed **500 × 500 pixel** crop; at 0.6 m that is **300 × 300 m** |
| Model `f_τ` | one per type; for a window it returns a probability `p` (object present) and a Grad-CAM map `M` (where in the window it looks) |

The model is trained before the search and its probabilities are calibrated (a `p` of 0.8
should be right about 80 % of the time).

## 3. What the agent keeps (state)

| Item | Meaning |
|---|---|
| Current window | its centre `c` (the size never changes) |
| Explored area `E` | everything looked at so far |
| Evidence canvas `C` | all Grad-CAM maps pasted at their positions on one map |
| Belief `π` | for each place, how likely the object is there |
| Step count `k` | number of model evaluations so far |

**Starting belief.** Places close to the claimed point are more likely:
`π₀(x) ∝ φ_τ(distance from x to ℓ̂)`. The distance profile `φ_τ` is one per type and is
measured on labelled examples (how far true objects really are from their claimed points).

## 4. What the agent can do (actions)

| Action | Effect |
|---|---|
| **shift(d, δ)** | move the window in one of 8 directions `d` by `δ` = ¼ or ½ of its width |
| **jump** | move the window to the most likely place not yet explored |
| **stop(found)** | the object is found; return its box |
| **stop(not_found)** | the object is not here |

After every move the model is run on the new window, the canvas and the belief are
updated, and `k` increases by one.

**Belief update.** Inside the window just seen, the belief goes up where `p` and the
Grad-CAM are high and down where they are low. Outside it nothing changes.

## 5. The search loop (rule-based version)

```
start: window centred at the claimed point ℓ̂
repeat:
    run the model → p, Grad-CAM; paste Grad-CAM on the canvas; update the belief
    object region = high-Grad-CAM area on the canvas (≥ α × max), the blob that best
                    fits the claimed point and the metadata

    if p ≥ θ_high and the object region is closed (it does not touch the edge of
       the explored area)                                   → stop(found)
    if p ≥ θ_low and the object region touches the edge     → shift toward that edge
    if p < θ_low                                            → jump
    if k = K_max, or nothing likely is left within r_max(τ) → stop(not_found)
```

A large object (a big farm or plant) is covered by several windows. The agent keeps
shifting until the object's region on the canvas is closed on all sides.

## 6. Outputs (per node)

| Output | Meaning |
|---|---|
| Box `B` | box around the object's region on the canvas (may span several windows) |
| Corrected point `ℓ` | centre of `B` |
| Confidence | probability of the best window |
| Decision | **confirmed** (ℓ within ε of ℓ̂) · **corrected** (farther) · **not_found** · **uncertain** (stopped with θ_low ≤ p < θ_high) |
| Search path | every window, its `p` and Grad-CAM, in order |

The original claimed point is always kept.

## 7. What makes a good search (objective)

Reward the agent for being right and charge it for every look:

- found the object: reward = how well the box covers it (IoU)
- correctly said "not there": reward = 1
- wrong answer: reward = 0, and a penalty if it was confident
- every model evaluation: small cost `λ`

The best search policy has the highest average reward. Limits: at most `K_max` steps,
never farther than `r_max(τ)` from the claimed point.

## 8. Search policies to compare

| Policy | How it chooses the next move |
|---|---|
| **No search** | one window at the claimed point |
| **Exhaustive** | every window within `r_max`, then pick the best |
| **Rule-based** | the loop in section 5 |
| **Bayesian** | always look where the belief is highest; stop when one box holds most of the belief |
| **Reinforcement learning** | a trained policy picks the next action from the current window, the canvas, the explored area and the distance to the claimed point |

**Training data for RL (and for tuning the others).** Take objects with known outlines
(Cal-FF CAFO footprints, OpenStreetMap wastewater plants, hand-labelled NC farms and
plants), move each claimed point by a realistic random error drawn from `φ_τ`, and add
points where nothing exists. This gives as many search episodes as needed.

## 9. Running in parallel

Each node is an independent search. Many run at the same time and share only caches of
image tiles and model outputs, to save time.

## 10. Evaluation

| Measure | Meaning |
|---|---|
| Success rate | box covers the true object well (IoU ≥ 0.5) |
| Existence accuracy | correct on "there" vs "not there" |
| Location error | before vs after correction, in metres |
| Steps per node | how many model evaluations were needed |
| Calibration | whether the confidence can be trusted |

## 11. Parameters

| Parameter | Meaning | Value |
|---|---|---|
| `g` | image resolution | 0.6 m/px (NAIP) |
| Window | crop size | 500 × 500 px (≈ 300 m) |
| `δ` | shift step | ¼ or ½ window |
| `φ_τ` | distance profile of claimed-point errors, per type | measured |
| `r_max(τ)` | how far to search, per type | measured (e.g. 95th percentile of errors) |
| `K_max` | most steps per node | to set |
| `θ_low`, `θ_high` | probability thresholds | fitted on validation data |
| `α` | Grad-CAM threshold for the object region | to set (e.g. 0.5) |
| `ε` | shift that still counts as "confirmed" | to set (e.g. 50 m) |
| `λ` | cost per step | to set |

## 12. Open questions

1. Output a box, or the full outline (e.g. a segmentation model started from the Grad-CAM peak)?
2. How much should a confident wrong answer cost?
3. Waterbodies already have an outline: is the task "find" or "check whether the outline is still water"?
4. Which images: NAIP 2025 is not flown every year in every state; what is the fallback?
