# PhysLaw — interim results (momentum)

Snapshot of the 2026-12 sweep as of **2026-12-17**. Numbers are copied from `results/leaderboard.md`
(regenerated 2026-12-17 22:53 by `scripts/11_aggregate.py`); per-model detail is in
`results/<model>/<family>/l*.{json,md}`. Design reference: `docs/SPEC.md` §5.0. Status/plan live in
`docs/RESUME.md` — this file is a results readout only.

Format throughout: `score (floor) [95% CI]`. **A score only counts if it beats its floor.**

---

## 1. Run status

| | |
|---|---|
| Tasks complete | **885 / 1041 (85%)** |
| Remaining | 156 — almost all f9 (82) and f7 (62) |
| Families essentially done | f1, f2, f3, f4, f6, f8, f10, f11, f12 |
| Models evaluated | 14 (of 17 planned; 3 skipped, §5) |

---

## 2. Headline: momentum is represented but not used

Across f1 (collisions) the pattern is consistent at every level.

### L0 — momentum is linearly decodable (held-out R², floor = mask-only)

| model | l0.momentum | model | l0.momentum |
|---|---|---|---|
| wan2.1-t2v-14b | **+0.90** (+0.37) | vjepa2-vitg | +0.77 (+0.29) |
| wan2.2-ti2v-5b | +0.88 (+0.38) | vjepa2-vitl | +0.74 (+0.29) |
| wan2.1-t2v-1.3b | +0.88 (+0.37) | physrvg | +0.74 (+0.24) |
| cogvideox1.5-5b-i2v | +0.85 (+0.36) | videomaev2-base | +0.64 (+0.18) |
| cogvideox-5b | +0.84 (+0.37) | untrained-vitl *(neg. control)* | +0.39 (+0.29) |
| videorepa-5b | +0.84 (+0.37) | pc1-vits *(pos. control)* | +0.07 (+0.24) |

Every trained model sits far above its floor; the untrained control sits near it. The negative
control behaves correctly.

### L2 / L2b — no model is surprised by violations

Every model falls **below** its baseline on f1:

| metric | best model | floor |
|---|---|---|
| `l2.momentum` (win rate, violate vs conserve) | vjepa2-vitl +0.62 | **+0.86** (pixel baseline) |
| `l2b.momentum` (held-out AUC) | vjepa2-vitg +0.68 | **+0.72** (kinematic baseline) |

### L4 — no causal momentum structure

`l4.momentum` slope, law value = 1.0: vjepa2-vitl **−0.01**, vjepa2-vitg **−0.01**,
untrained-vitl −0.00, pc1-vits −0.15 (iia 0.12–0.42).

### Generated video breaks momentum

`outA.momentum` = S_mom on generated clips, floor 0 = the mass-blind rule:

```
physrvg          -0.71 [-0.92, -0.55]      wan2.1-vace-14b   -0.37 [-1.00, +0.38]
ltx-video-13b    -0.69 [-0.89, -0.53]      wan2.1-vace-1.3b  -0.25 [-0.86, +0.03]
```

All negative — generations violate momentum *worse* than a rule that ignores mass entirely.

---

## 3. Other momentum-bearing families

### f6 — Newton I (glide)

* `l0.momentum` ≈ +0.71…+0.73 for every trained model (floors +0.00…+0.44); untrained +0.57.
* `l1.momentum_inertia` (S inertia_speed): **vjepa2-vitl +0.86 (+0.97)**, vjepa2-vitg +0.83 (+0.96)
  — positive and well-formed, but still short of the real-video floor. untrained and pc1 both −1.00.
* `l2.momentum`: +0.44…+0.64 against a floor of **+1.00** — far below.
* `l2b.momentum`: **the one place diffusion models beat the floor** — cogvideox-5b +0.74 (+0.50),
  videorepa-5b +0.71, cogvideox1.5 +0.67. V-JEPA 2 sits at floor (+0.51…+0.53).

### f12 — angular momentum

* `l0.angular_velocity` near-perfect: +0.98…+1.00 (floor ≈ +0.01); untrained +0.59, pc1 −0.00.
* `l2b.angular_momentum` **above floor** for all trained models: +0.64…+0.69 (floor +0.52).
* `l2.angular_momentum` at or below chance: +0.31…+0.53 (floor ≈ +0.50).
* `l1.angular_momentum` (S L_ratio): **−1.00 with `✗claim`** for vjepa2-vitl, vjepa2-vitg and
  untrained; pc1 −0.38.
* Track outputs: wan2.1-i2v-14b +1.25 (floor +1.04), cogvideox1.5 +1.13, wan2.2-i2v-a14b +0.97.

### f4 — Galilean (momentum's frame-invariance)

`l3.galilean` = d_epsilon at ularge, **law value 0, so lower is better**:

```
wan2.1-t2v-14b  +0.07 (+0.04)    vjepa2-vitl   +0.55 (+0.13)
cogvideox-5b    +0.07 (+0.05)    videomaev2    +0.41 (+0.13)
wan2.2-ti2v-5b  +0.08 (+0.04)    untrained     +4.79 (+0.28)
physrvg         +0.13 (+0.07)    pc1-vits      +6.07 (+0.73)
```

Trained models are close to the law value and ~15–70× better than the untrained control, but still
roughly 2–4× their own floors.

---

## 4. The main caveat: PC1 is not a working positive control

`pc1-vits` scores ≈ 0 everywhere — `l0.momentum` +0.07, `l0.angular_velocity` −0.00, `mass_pre`
**NOT decodable**, `l1.momentum_inertia` −1.00. This matches `RESUME.md`: PC1 was "built and
code-path tested, **not trained**."

**Consequence:** the null results at L2 / L2b / L4 cannot yet be cleanly separated from "the probe
cannot detect this even when it is present." SPEC §5.0.5 requires checking the positive-control pass
criteria before claiming a large model fails. Training PC1/PC2 (`scripts/10_train_positive_control.py`)
is the gap to close before the negatives are publishable.

The negative control is healthy: untrained-vitl tracks its floors as expected.

---

## 5. Coverage limits

* **L1 and L4 exist for only 4 models** — `vjepa2_vitl`, `vjepa2_vitg`, `untrained_vitl`,
  `positive_control`. Continuation-only rule (SPEC rule 3; decision of 2026-11-20). The 10 diffusion
  models have **no S_mom and no causal scores** — for them momentum is an L0/L2/L2b story only.
* **3 models skipped entirely**: `pc2_wan22_ti2v_5b` (LoRA untrained), `cosmos_predict25_2b`
  (gated weights + `cosmos_venv` missing), `videomae_v2_giant` (weights file missing — the cheapest
  of the three to fix).
* **f9 and f7 incomplete** (156 tasks) — those columns will fill in.

---

## 6. Fixes applied during this run

* **`SVD did not converge`** (12 tasks, f4 L1 + f12 L2b/L4). numpy's `gesdd` driver failing on
  ill-conditioned but finite inputs. Added `robust_svd()` in `physlaw/probes/ridge.py` (falls back to
  `scipy.linalg.svd(lapack_driver="gesvd")`); routed `_SVDRidge` and `l2b_detection._project`
  through it. Verified identical coefficients (max diff 1.3e-15). All affected tasks now pass.
* **Truncated cache file** — `cache/vjepa2-vitl/f12/f12_1200069_nuisance/_forecast.npz` was 0 bytes
  (killed mid-write during a preemption on 2026-12-11). Deleted and its `_done` marker cleared so
  stage 04 regenerates it. A size scan found no other zero-byte cache files.
* **OOM on f7 L0** for the two largest models (`wan21_t2v_14b`, `wan22_ti2v_5b`) — needs a
  higher-memory rerun; everything else on f7 completes.
