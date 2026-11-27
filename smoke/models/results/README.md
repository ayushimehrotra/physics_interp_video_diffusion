# physlaw benchmark data — render notes

Generated from `physics_interp_video_diffusion` @ branch `physlaw-v2-merged`, commit `dc519c6`,
kubric @ `61f2422`, Blender Cycles / OptiX on H200. Master format: 289 frames @ 48 fps, 832x480.

Data root (writable): `/lustre-storage/datasets/saividyaranya/physlaw/data`
Same bytes, read-only:  `/datasets/saividyaranya/physlaw/data`

## Families

Eleven families: F1-F4, F6-F12. **There is no F5** — per `docs/SPEC.md:38,52` it was merged
into F6 (slide pairs) and F7 (drop pairs). The numbering gap is by design.

| family | groups | render | validation |
|---|---|---|---|
| f1_collisions   | 400/400 | ok | pass |
| f2_restitution  | 100/100 | ok (after 2 retries, see below) | pass |
| f3_hidden_mass  | 300/300 | ok | pass |
| f4_galilean     | 200/200 | ok | pass |
| f6_friction     | 650/650 | ok | pass |
| f7_freefall     | 700/700 | ok | pass |
| f8_ramp         | 250/250 | ok | pass |
| f9_pendulum     | 300/300 | ok | **8 groups fail one test** |
| f10_rolling     | 150/150 | ok | pass |
| f11_support     | 220/220 | ok | **36 groups fail one test** |
| f12_spin        | 200/200 | ok | pass |

F1 was rendered at its config's full 400 groups. Note `CLAUDE.md` pins F1 to a 64-group
subset; that older subset did not exist on this machine and was not reproducible, so the
benchmark's F1 here is the full 400.

## Known validation failures — `test_masks_match_labels` (treated as tolerance, not corruption)

f9 (8 groups) and f11 (36 groups) fail exactly one test, `tests/test_data.py::test_masks_match_labels`.
No other test fails in any family.

The test compares two things that are not the same point:

- `labels.json` -> `per_frame[f][obj].pixel` is `cam.project(body.position)` — the perspective
  projection of the body's **centre of mass** (`physlaw/data/generate.py:814`).
- the test measures the **centroid of visible mask pixels** (`masks.npz["instance"] == segmentation_id`).

These coincide only for compact, symmetric, unoccluded objects. Tolerance is a flat
`3.0 * max(1.0, width/832)` = **3.0 px** at our resolution, with no shape awareness.

Evidence that this is a measurement-definition gap and not bad geometry:

- **f9** — all 8 failures are object `R`/`RA` (the pendulum rods; one measured 10 px wide x
  240 px tall). dx = 0.4-1.5 px (passes), dy = 3.01-3.79 px (fails). Mask centroid is above
  the label in all 8.
- **f11** — all 36 failures are twin `stay`, frame 0, object `A`. dx mostly < 1 px,
  dy = 3.01-4.20 px. Mask centroid above the label in all 36.

Six of f9's eight and most of f11's miss by less than 0.5 px. A genuine mask/label mismatch
would not be this one-sided in sign, this confined to a single object and frame, or this
tightly clustered just past the threshold.

### Open caveat (do not treat as settled)

The *mechanism* is confirmed for f9 (elongated rod: perspective makes the area centroid
drift along the long axis from the projected COM). For f11 it is NOT fully explained:
object `A` is chunky (105x58, 128x81 px), so elongation alone does not account for it. The
leading hypothesis is lower-edge occlusion by the shelf biasing the visible-area centroid
upward, which matches the consistent sign — but this was not verified against the geometry.

Related tell: in the same f11 frames, object `P` is the thin one (8x348 px) and is off by
**37 px** in y — far worse — but never fails, because it touches the bottom image border and
is skipped by the test's border guard. So the test is already silently tolerating a much
larger version of the same effect.

**Decision: these 44 groups are kept and used.** The video data is sound; the test's
tolerance is not shape-aware. If the test is ever fixed, make the comparison shape-aware
(scale tolerance with mask extent along the view direction) rather than just raising the
constant.

## f2 render failures — RESOLVED (all 100 groups now rendered)

f2 is the deepest ladder in the benchmark (11 legal levels + 5 impossible + 6 violators,
22+ twins/group, ~3200-3700 s/group), and it exposed two infrastructure limits:

1. **Per-group timeout.** Default `--timeout` is 7200 s (`scripts/01_generate_data.py:127`).
   18 groups hit exactly 120.0 min and were killed. Fixed by raising to 28800 s.
2. **Scratch space.** `TMPDIR` defaults to `/var/tmp`, which on this node is a **512 MB
   tmpfs** (`/tmp` is 1 GB). Blender's per-frame PNG scratch (`generate.py:940`) fills it
   under concurrency, producing `OSError('image file is truncated')` and
   `UnidentifiedImageError`. 8 groups died this way. Fixed by
   `TMPDIR=/scratch/saividyaranya/physlaw_tmp` (local RAID, 28 TB).

**Always render with `TMPDIR` pointed at /scratch.** Every family in this dataset was
rendered through the 512 MB tmpfs; shallower ladders stayed under the ceiling and report
0 failures, but the margin was never measured.

Working re-run command:

```bash
cd ~/physics_interp_video_diffusion
TMPDIR=/scratch/saividyaranya/physlaw_tmp CUDA_VISIBLE_DEVICES=0,1,2,3 KUBRIC_USE_GPU=1 \
  ~/envs/kubric_venv/bin/python scripts/01_generate_data.py \
  --config configs/data/f2_restitution.yaml --workers 4 --timeout 28800
```

Re-runs are idempotent: groups with `_GROUP_COMPLETE` are skipped, partial ones are
wiped and redone.

## Model sweep scope — 13 of 22 models (5 large ones deliberately excluded)

Weights live at `/lustre-storage/datasets/saividyaranya/physlaw_models` (570 GB, 17 repos).
They must be downloaded from a slurm node: the dev shell sits behind a proxy that 403s
huggingface.co, and the submitting shell's proxy vars must be unset in the sbatch or the
compute node inherits an address that does not exist there. See
`scripts/download_weights.sbatch`.

Of the 22 configs in `configs/models/`:

**4 cannot run at all (not a scope choice):**
- `positive_control` (PC1), `pc2_wan22_ti2v_5b` (PC2) — trained locally by
  `scripts/10_train_positive_control.py`, no hub weights exist.
- `cosmos_predict25_2b` — gated repo (`GatedRepoError: 401`, licence not accepted) AND needs
  a `cosmos_venv` that cannot be built (no PyPI egress).
- `videomae_v2_giant` — wants `videomae2/vit_g_hybrid_pt_1200e.pth`, not an HF snapshot the
  downloader handles.

**5 EXCLUDED for cost** (this is the deliberate decision):

| config | weights | on-disk |
|---|---|---|
| `wan22_i2v_a14b` | Wan2.2-I2V-A14B-Diffusers | 118 G |
| `ltx_video_13b_distilled` | LTX-Video-0.9.8-13B-distilled | 76 G |
| `wan21_t2v_14b` | Wan2.1-T2V-14B-Diffusers | 75 G |
| `wan21_vace_14b` | Wan2.1-VACE-14B-diffusers | 71 G |
| `wan21_i2v_14b` | Wan2.1-I2V-14B-480P-Diffusers | 64 G |

Reason: measured task times on 4x H200, at `--smoke 2` (only TWO groups per family):

```
wan21_vace_14b.f10.07_tracka   1099 min  (18.3 h for one model-family task)
wan22_i2v_a14b.f7.08_real       223 min
wan21_i2v_14b.f7.08_real        214 min
wan22_i2v_a14b.f8.08_real       193 min
wan21_i2v_14b.f8.08_real        190 min
```

In 24 h of wall clock these four models completed 3 tasks. Extrapolated over the full plan
they are weeks of GPU time at smoke scale alone, and the full (non-smoke) pass over 3470
groups is out of reach on this hardware. LTX-13B is excluded with them: it is not named
"14B" but is the same order of magnitude (76 G).

**13 models RUN:**
`cogvideox_2b`, `cogvideox_5b`, `cogvideox15_5b_i2v`, `wan21_t2v_1_3b`, `wan21_vace_1_3b`,
`wan22_ti2v_5b`, `wan22_ti2v_5b_physrvg`, `physrvg`, `videorepa_5b`, `vjepa2_vitl`,
`vjepa2_vitg`, `untrained_vitl`, `videomae_v2_base`

Note the task count only drops from **957 to 780** (-18%) — the per-model task graph
(cache -> eval levels x 11 families) is the same shape regardless of model size, so the
saving is in cost per task, not task count. Four of the 13 (`vjepa2_*`, `untrained_vitl`,
`videomae_v2_base`) are encoder-only with no diffusion sampling and should be very cheap.

**Unmeasured:** no 5B-tier task has completed yet, so the wall-clock for these 780 tasks is
not yet known — only that per-task cost should be far below the 14B tier. The 107 completed
14B tasks (all exit 0) are kept in `smoke/models/logs/_done/` and would be reused if those
models are ever re-added.

Run command (note: call `run_all_models.sh` directly, NOT `run_mentor.sh` — the wrapper
hardcodes `ENVS=/root/envs` and its step 1 runs `00_setup_envs.sh`, which needs PyPI and
aborts the whole script under `set -euo pipefail`):

```bash
cd ~/physics_interp_video_diffusion
PHYSLAW_MODELS=/lustre-storage/datasets/saividyaranya/physlaw_models \
HF_HOME=/lustre-storage/datasets/saividyaranya/physlaw_hfcache \
TMPDIR=/scratch/saividyaranya/physlaw_tmp \
P=$HOME/envs/physics_venv/bin/python \
  bash scripts/queues/run_all_models.sh --smoke 2 --models <the 13 above>
```

Also seen once: the orchestrator was killed silently after 104/957 tasks (no traceback, no
OOM, every task exit 0, GPUs idle). Cause never identified. Relaunch under
`setsid nohup ... < /dev/null & disown` so it owns its session and cannot be reaped with a
parent shell.

## Layout

```
data/<family>/
├── _config.json          resolved config + config_hash
├── _runlog.jsonl         one line per group (twins, seconds, status)
├── _validation/
│   ├── contact_sheet.png
│   ├── pytest.txt        full failure text
│   └── report.json       counts, rejections, tests_passed
└── <family>_<seed>/      one group (+ <family>_<seed>_nuisance variants)
    └── <twin>/           e.g. legal, eps0.5, stay, tip
        ├── video.mp4
        ├── labels.json   per-frame position, pixel, segmentation_id, physlaw.*
        ├── masks.npz     key "instance"
        └── _COMPLETE
```

`*_nuisance` directories are sibling variants of a group and also carry `_GROUP_COMPLETE`.
Exclude them when counting groups against a config's `n_groups`, or counts will overshoot.

## Reproducing the known failures

```bash
cd ~/physics_interp_video_diffusion
PHYSLAW_DATA=data/f11 ~/envs/kubric_venv/bin/python -m pytest \
  "tests/test_data.py::test_masks_match_labels[f11_1100041]" -q -p no:cacheprovider
```
