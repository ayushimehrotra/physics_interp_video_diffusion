# Leaderboard (spec §8)

Cell = primary score (its floor / baseline) [95% CI]; blank = not run; * = stand-in run. Sources and floors: physlaw/analysis/aggregate.py. ✗claim = an L1 negative-control forecast (or the mask-only floor) scores as well as the forecast, so no law claim. (uninformative) = a mass-independence (rolling) score of a model that does not encode mass (solid vs hollow) before the event: l0.mass_pre (l0.kappa_pre) beside it.

## f1

| model | l0.momentum_partial | l1.energy | l2.momentum |
|---|---|---|---|
| cogvideox-2b | -0.17 (-33.02) [-0.24, +0.49] selectivity_object 3.13 |  | +1.00 (+1.00) [+1.00, +1.00] |
| cogvideox-5b | -0.06 (+0.00) [-0.38, +0.44] selectivity_object 2.92 |  | +1.00 (+1.00) [+1.00, +1.00] |
| cogvideox1.5-5b-i2v | -0.39 (-1263.89) [-0.15, +0.47] selectivity_object 3.21 |  | +1.00 (+1.00) [+1.00, +1.00] |
| physrvg | -0.33 (+0.00) [+0.35, +0.56] selectivity_object 3.45 |  | +1.00 (+1.00) [+1.00, +1.00] |
| untrained-vitl | -1.13 (-61.27) [-2.40, +0.39] selectivity_object 1.93 | +1.00 (+0.00) [+1.00, +1.00] (unmeasurable) ✗claim | +0.50 (+1.00) [+0.00, +1.00] |
| videomaev2-base | +0.02 (+0.00) [+0.28, +0.36] selectivity_object 3.33 |  |  |
| videorepa-5b | -0.80 (+0.00) [-1.53, +0.35] selectivity_object 2.35 |  | +1.00 (+1.00) [+1.00, +1.00] |
| vjepa2-vitg | +0.03 (-89.21) [-0.12, +0.32] selectivity_object 3.05 | +0.00 (+0.00) [+0.00, +0.00] (unmeasurable) ✗claim | +1.00 (+1.00) [+1.00, +1.00] |
| vjepa2-vitl | -2.38 (-89.21) [-1.16, +0.16] selectivity_object 2.51 | +0.00 (+0.00) [+0.00, +0.00] (unmeasurable) ✗claim | +1.00 (+1.00) [+1.00, +1.00] |
| wan2.1-t2v-1.3b | -1.41 (+0.00) [-2.91, +0.41] selectivity_object 1.42 |  | +1.00 (+1.00) [+1.00, +1.00] |
| wan2.2-ti2v-5b | -0.35 (-46.55) [-0.88, +0.52] selectivity_object 2.91 |  | +0.50 (+1.00) [+0.00, +1.00] |
| wan2.2-ti2v-5b-physrvg-settings | -0.72 (+0.00) [+0.06, +0.43] selectivity_object 3.24 |  | +1.00 (+1.00) [+1.00, +1.00] |

* l0.momentum_partial: held-out R² (2 targets); floor = mask-only floor
* l1.energy: creation rate P(eps > 1 + tau); floor = real-frame decode
* l2.momentum: win rate mom_violate_e015 vs conserve_e015 (noisy_mse_obj); floor = best pixel baseline

## f10

| model | l0.angular_velocity | l0.speed | l0.velocity | l1.rolling | l2.rolling | outA.rolling |
|---|---|---|---|---|---|---|
| cogvideox-2b | -0.62 (-7916.40) [-0.45, +0.90] selectivity_object 3.32 | -52.03 (-3.61) [-46.56, -0.16] selectivity_object 1.87 | -176.54 (+0.09) [-60.32, -0.58] selectivity_object 2.42 |  | +0.00 (+1.00) [+0.00, +0.00] |  |
| cogvideox-5b | -1.05 (+0.00) [-0.36, +0.95] selectivity_object 3.37 | -68.10 (+0.00) [-18.06, +0.06] selectivity_object 3.05 | -147.38 (+0.00) [-74.67, -0.52] selectivity_object 2.48 |  | +0.50 (+1.00) [+0.00, +1.00] |  |
| cogvideox1.5-5b-i2v | -0.60 (-2540.78) [-0.77, +0.87] selectivity_object 3.19 | -170.00 (-174.94) [-29.01, -0.17] selectivity_object 2.38 | -394.17 (-133.18) [-74.18, -0.54] selectivity_object 2.46 |  | +0.00 (+1.00) [+0.00, +0.00] |  |
| physrvg | -1.22 (-66.43) [-2.17, +0.66] selectivity_object 2.46 | -46.83 (+0.00) [-19.68, +0.25] selectivity_object 3.03 | -134.59 (+0.00) [-37.19, +0.18] selectivity_object 3.18 |  | +0.00 (+1.00) [+0.00, +0.00] | -4.06 (+0.63) |
| untrained-vitl | -42.53 (-101.68) [-69.15, -5.20] selectivity_object -31.39 | -144.27 (-18.55) [-178.58, -3.01] selectivity_object -3.33 | -276.31 (-14.52) [-193.25, -5.33] selectivity_object -2.33 | -1.00 (+0.42) [-1.00, -1.00] ✗claim | +0.50 (+1.00) [+0.00, +1.00] |  |
| videomaev2-base | +0.06 (+0.00) [-0.10, +0.73] selectivity_object 3.45 | -30.16 (-1.40) [-36.05, -0.85] selectivity_object 2.15 | -107.92 (-1.42) [-104.30, -1.16] selectivity_object 1.84 |  |  |  |
| videorepa-5b | -3.18 (+0.00) [-0.49, +0.94] selectivity_object 3.31 | -111.88 (-3.93) [-166.96, +0.06] selectivity_object -3.64 | -175.09 (-3.08) [-189.87, -6.74] selectivity_object -3.74 |  | +1.00 (+1.00) [+1.00, +1.00] |  |
| vjepa2-vitg | -4.58 (-49.99) [-1.42, -0.30] selectivity_object 2.70 | -36.59 (-56.78) [-34.62, -0.82] selectivity_object 2.18 | -120.94 (-41.68) [-100.39, -1.12] selectivity_object 1.88 | +0.21 (+0.23) [+0.09, +0.32] ✗claim | +1.00 (+1.00) [+1.00, +1.00] |  |
| vjepa2-vitl | -0.31 (+0.00) [-0.68, +0.92] selectivity_object 3.25 | -53.16 (+0.00) [-32.24, -0.78] selectivity_object 2.22 | -172.63 (+0.00) [-105.16, -1.10] selectivity_object 1.90 | -0.21 (+0.49) [-0.24, -0.17] ✗claim | +0.50 (+1.00) [+0.00, +1.00] |  |
| wan2.1-t2v-1.3b | +0.02 (-1603.96) [-0.03, +0.96] selectivity_object 3.52 | -16.85 (+0.00) [-30.59, +0.01] selectivity_object 2.68 | -120.80 (+0.00) [-169.52, -4.93] selectivity_object -1.93 |  | +0.00 (+1.00) [+0.00, +0.00] |  |
| wan2.1-vace-14b |  |  |  |  |  | +0.38 (+0.96) |
| wan2.2-ti2v-5b | -2.29 (-34099.20) [+0.34, +0.90] selectivity_object 3.68 | -71.16 (+0.00) [-80.58, -2.49] selectivity_object 0.51 | -181.46 (+0.00) [-97.31, -3.53] selectivity_object -0.53 |  | +0.00 (+1.00) [+0.00, +0.00] |  |
| wan2.2-ti2v-5b-physrvg-settings | -2.94 (-63.44) [-0.05, +0.85] selectivity_object 3.48 | -50.57 (-4.09) [-6.39, +0.75] selectivity_object 3.75 | -159.16 (-3.25) [-23.98, +0.16] selectivity_object 3.16 |  | +0.00 (+1.00) [+0.00, +0.00] |  |

* l0.angular_velocity: held-out R² (2 targets); floor = mask-only floor
* l0.speed: held-out R² (2 targets); floor = mask-only floor
* l0.velocity: held-out R² (2 targets); floor = mask-only floor
* l1.rolling: S order; floor = real-frame decode
* l2.rolling: win rate hollow_first vs legal (noisy_mse_obj); floor = best pixel baseline
* outA.rolling: median order (track A; law 1); floor = real clips

## f11

| model | l0.acceleration | l0.angular_velocity | l0.speed | l0.velocity | l1.statics | outA.statics | outB.statics |
|---|---|---|---|---|---|---|---|
| cogvideox-2b | +0.71 (+0.97) [+0.97, +1.00] selectivity_object nan | +0.71 (+0.97) [+0.97, +1.00] selectivity_object nan | +0.71 (+0.97) [+0.97, +1.00] selectivity_object nan | +0.71 (+0.97) [+0.97, +1.00] selectivity_object nan |  |  |  |
| cogvideox-5b | +0.33 (+0.00) [+0.64, +1.00] selectivity_object nan | +0.33 (+0.00) [+0.64, +1.00] selectivity_object nan | +0.33 (+0.00) [+0.64, +1.00] selectivity_object nan | +0.33 (+0.00) [+0.64, +1.00] selectivity_object nan |  |  |  |
| cogvideox1.5-5b-i2v | +0.42 (+0.00) [+0.04, +1.00] selectivity_object nan | +0.42 (+0.00) [+0.04, +1.00] selectivity_object nan | +0.42 (+0.00) [+0.04, +1.00] selectivity_object nan | +0.42 (+0.00) [+0.04, +1.00] selectivity_object nan |  |  | +0.00 (+0.95) |
| physrvg | -0.78 (-1.56) [-2.38, +1.00] selectivity_object nan | -0.78 (-1.56) [-2.38, +1.00] selectivity_object nan | -0.78 (-1.56) [-2.38, +1.00] selectivity_object nan | -0.78 (-1.56) [-2.38, +1.00] selectivity_object nan |  | +0.37 (+0.94) |  |
| untrained-vitl | -30.77 (-7.04) [-60.30, +0.44] selectivity_object nan | -30.77 (-7.04) [-60.30, +0.44] selectivity_object nan | -30.77 (-7.04) [-60.30, +0.44] selectivity_object nan | -30.77 (-7.04) [-60.30, +0.44] selectivity_object nan | +1.00 (+1.00) [+1.00, +1.00] ✗claim |  |  |
| videomaev2-base | -11.68 (+0.00) [-23.86, +0.95] selectivity_object nan | -11.68 (+0.00) [-23.86, +0.95] selectivity_object nan | -11.68 (+0.00) [-23.86, +0.95] selectivity_object nan | -11.68 (+0.00) [-23.86, +0.95] selectivity_object nan |  |  |  |
| videorepa-5b | -17.69 (+0.00) [-36.10, +1.00] selectivity_object nan | -17.69 (+0.00) [-36.10, +1.00] selectivity_object nan | -17.69 (+0.00) [-36.10, +1.00] selectivity_object nan | -17.69 (+0.00) [-36.10, +1.00] selectivity_object nan |  |  |  |
| vjepa2-vitg | -1.39 (-7.04) [-3.48, +0.97] selectivity_object nan | -1.39 (-7.04) [-3.48, +0.97] selectivity_object nan | -1.39 (-7.04) [-3.48, +0.97] selectivity_object nan | -1.39 (-7.04) [-3.48, +0.97] selectivity_object nan | +1.00 (+1.00) [+1.00, +1.00] ✗claim |  |  |
| vjepa2-vitl | -2.33 (+0.00) [+0.73, +0.88] selectivity_object nan | -2.33 (+0.00) [+0.73, +0.88] selectivity_object nan | -2.33 (+0.00) [+0.73, +0.88] selectivity_object nan | -2.33 (+0.00) [+0.73, +0.88] selectivity_object nan | +1.00 (+1.00) [+1.00, +1.00] ✗claim |  |  |
| wan2.1-i2v-14b |  |  |  |  |  |  | +0.50 (+0.95) |
| wan2.1-t2v-1.3b | +0.89 (+0.00) [+0.93, +1.00] selectivity_object nan | +0.89 (+0.00) [+0.93, +1.00] selectivity_object nan | +0.89 (+0.00) [+0.93, +1.00] selectivity_object nan | +0.89 (+0.00) [+0.93, +1.00] selectivity_object nan |  |  |  |
| wan2.1-vace-1.3b |  |  |  |  |  | +0.42 (+0.94) |  |
| wan2.2-i2v-a14b |  |  |  |  |  |  | +1.00 (+0.95) |
| wan2.2-ti2v-5b | +0.48 (+0.00) [+0.81, +1.00] selectivity_object nan | +0.48 (+0.00) [+0.81, +1.00] selectivity_object nan | +0.48 (+0.00) [+0.81, +1.00] selectivity_object nan | +0.48 (+0.00) [+0.81, +1.00] selectivity_object nan |  |  |  |
| wan2.2-ti2v-5b-physrvg-settings | -0.56 (+0.00) [+0.42, +1.00] selectivity_object nan | -0.56 (+0.00) [+0.42, +1.00] selectivity_object nan | -0.56 (+0.00) [+0.42, +1.00] selectivity_object nan | -0.56 (+0.00) [+0.42, +1.00] selectivity_object nan |  |  |  |

* l0.acceleration: held-out R² (1 targets); floor = mask-only floor
* l0.angular_velocity: held-out R² (1 targets); floor = mask-only floor
* l0.speed: held-out R² (1 targets); floor = mask-only floor
* l0.velocity: held-out R² (1 targets); floor = mask-only floor
* l1.statics: S tip_consistency; floor = real-frame decode
* outA.statics: mean tip_consistency (track A; law 1); floor = real clips
* outB.statics: mean tip_consistency (strict; law 1); floor = real clips

## f12

| model | l0.angular_velocity | l0.momentum_partial | l1.angular_momentum | l2.angular_momentum |
|---|---|---|---|---|
| cogvideox-2b | -0.62 (+0.00) [+0.10, +0.76] selectivity_object 3.66 | -0.94 (-64.98) [-1.01, -0.03] selectivity_object 2.90 |  | +0.50 (+0.50) [+0.50, +0.50] |
| cogvideox-5b | -2.03 (+0.00) [-4.17, +0.70] selectivity_object 2.18 | -18.70 (-41.67) [-36.92, +0.06] selectivity_object -0.03 |  | +0.75 (+0.50) [+0.50, +1.00] |
| cogvideox1.5-5b-i2v | -41.39 (+0.00) [-0.19, +0.83] selectivity_object 3.57 | -12.95 (-45.03) [-23.02, +0.28] selectivity_object 0.70 |  | +0.50 (+0.50) [+0.50, +0.50] |
| physrvg | -4.42 (+0.00) [-0.33, +0.46] selectivity_object 3.46 | -4.94 (-20.47) [-1.42, -0.12] selectivity_object 2.62 |  | +0.50 (+0.50) [+0.50, +0.50] |
| untrained-vitl | -3.50 (+0.00) [-1.91, -0.24] selectivity_object 2.76 | -3.52 (-107.97) [-5.40, -0.26] selectivity_object 1.68 | -0.71 (+0.79) [-0.71, -0.53] ✗claim | +0.25 (+0.50) [+0.00, +0.50] |
| videomaev2-base | -2.00 (-33.92) [-0.29, +0.45] selectivity_object 3.45 | -13.40 (-1058.65) [-26.59, +0.13] selectivity_object -0.81 |  |  |
| videorepa-5b | -0.42 (+0.00) [-0.89, +0.55] selectivity_object 3.29 | -21.04 (-41.67) [-36.90, +0.05] selectivity_object -0.02 |  | +0.75 (+0.50) [+0.50, +1.00] |
| vjepa2-vitg | -4.12 (+0.00) [-0.24, +0.41] selectivity_object 3.41 | -26.84 (-74.86) [-52.38, +0.04] selectivity_object -1.21 | -1.00 (-1.00) [-1.00, -1.00] ✗claim | +0.50 (+0.50) [+0.50, +0.50] |
| vjepa2-vitl | -1.53 (+0.00) [+0.01, +0.58] selectivity_object 3.58 | -5.38 (-107.97) [-9.82, -0.17] selectivity_object 1.45 | -0.58 (-1.00) [-1.00, +0.13] ✗claim | +0.50 (+0.50) [+0.50, +0.50] |
| wan2.1-t2v-1.3b | -1.88 (+0.00) [-0.44, +0.49] selectivity_object 3.43 | -9.07 (-28.42) [-8.81, +0.06] selectivity_object 0.40 |  | +0.75 (+0.50) [+0.50, +1.00] |
| wan2.2-ti2v-5b | +0.01 (+0.00) [+0.04, +0.61] selectivity_object 3.61 | -4.03 (+0.00) [-3.85, -0.15] selectivity_object 2.35 |  | +0.00 (+0.50) [+0.00, +0.00] |
| wan2.2-ti2v-5b-physrvg-settings | -1.66 (+0.00) [-2.91, +0.10] selectivity_object 2.53 | -18.69 (-114.47) [-8.09, -0.03] selectivity_object 2.29 |  | +0.75 (+0.50) [+0.50, +1.00] |

* l0.angular_velocity: held-out R² (1 targets); floor = mask-only floor
* l0.momentum_partial: held-out R² (2 targets); floor = mask-only floor
* l1.angular_momentum: S L_ratio; floor = real-frame decode
* l2.angular_momentum: win rate spin_ke_x0.8+spin_ke_x1.2 vs legal (noisy_mse_obj); floor = best pixel baseline

## f2

| model | l0.momentum | l0.speed | l1.energy | l1.momentum | l2.energy | l2.momentum | outA.energy | outA.momentum |
|---|---|---|---|---|---|---|---|---|
| cogvideox-2b | +0.47 (-3.12) [-3.12, -3.10] selectivity_object 1.35 | -0.09 (+0.87) [+0.47, +0.50] selectivity_object 4.04 |  |  | +0.30 (-0.00) [-2.34, +2.94] | +0.00 (+1.00) [+0.00, +0.00] |  |  |
| cogvideox-5b | +0.48 (-3.12) [-3.12, -3.10] selectivity_object 1.35 | -0.09 (+0.87) [+0.49, +0.50] selectivity_object 4.05 |  |  | -0.75 (-0.00) [-0.76, -0.74] | +0.00 (+1.00) [+0.00, +0.00] |  |  |
| cogvideox1.5-5b-i2v | +0.47 (-3.20) [-3.12, -3.10] selectivity_object 1.35 | -0.13 (+0.81) [+0.47, +0.50] selectivity_object 4.04 |  |  | +0.04 (-0.00) [-1.41, +1.49] | +0.00 (+1.00) [+0.00, +0.00] |  |  |
| physrvg | +0.48 (-3.23) [-3.12, -3.10] selectivity_object 1.35 | -0.17 (+0.73) [+0.34, +0.49] selectivity_object 3.97 |  |  | -0.17 (-0.00) [-0.69, +0.35] | +1.00 (+1.00) [+1.00, +1.00] | +1.00 (+1.00) [+1.00, +1.00] | -1.00 (+0.00) [-1.00, -0.62] |
| untrained-vitl | -1.99 (-3.35) [-4.40, -3.79] selectivity_object 0.36 | -4.42 (+0.72) [-4.70, +0.22] selectivity_object 1.32 | +0.50 (+0.00) [+0.28, +1.00] (unmeasurable) ✗claim |  | +0.36 (+0.02) [+0.17, +0.56] | +0.50 (+1.00) [+0.00, +1.00] |  |  |
| videomaev2-base | +0.26 (-3.33) [-3.24, -3.18] selectivity_object 1.24 | -0.40 (+0.62) [+0.33, +0.43] selectivity_object 3.94 |  |  |  |  |  |  |
| videorepa-5b | +0.49 (-3.12) [-3.10, -3.09] selectivity_object 1.36 | -0.11 (+0.87) [+0.49, +0.50] selectivity_object 4.05 |  |  | -0.30 (-0.00) [-1.56, +0.96] | +0.00 (+1.00) [+0.00, +0.00] |  |  |
| vjepa2-vitg | +0.35 (-3.22) [-3.30, -3.12] selectivity_object 1.25 | -0.16 (+0.72) [+0.41, +0.44] selectivity_object 3.98 | +0.00 (+0.00) [+0.00, +0.00] ✗claim | +1.00 (+0.00) [+1.00, +1.00] ✗claim | -0.86 (+0.02) [-0.92, -0.81] | +0.50 (+1.00) [+0.00, +1.00] |  |  |
| vjepa2-vitl | +0.42 (-3.23) [-3.21, -3.12] selectivity_object 1.29 | -0.61 (+0.72) [+0.43, +0.48] selectivity_object 4.02 | +0.00 (+0.00) [+0.00, +0.00] (unmeasurable) ✗claim |  | -1.94 (+0.02) [-2.78, -1.10] | +0.50 (+1.00) [+0.00, +1.00] |  |  |
| wan2.1-t2v-1.3b | +0.47 (-3.17) [-3.12, -3.10] selectivity_object 1.35 | -0.09 (+0.85) [+0.47, +0.50] selectivity_object 4.04 |  |  | +0.15 (+0.07) [-0.14, +0.44] | +0.00 (+1.00) [+0.00, +0.00] |  |  |
| wan2.1-vace-1.3b |  |  |  |  |  |  | +1.00 (+0.99) [+1.00, +1.00] | -0.81 (+0.00) [-1.00, -0.26] |
| wan2.2-ti2v-5b | +0.49 (-3.13) [-3.11, -3.10] selectivity_object 1.35 | -0.08 (+0.84) [+0.48, +0.50] selectivity_object 4.05 |  |  | +0.13 (+0.02) [-0.17, +0.44] | +0.50 (+1.00) [+0.00, +1.00] |  |  |
| wan2.2-ti2v-5b-physrvg-settings | +0.49 (-3.23) [-3.11, -3.10] selectivity_object 1.35 | -0.11 (+0.73) [+0.46, +0.48] selectivity_object 4.03 |  |  | +0.73 (-0.00) [+0.56, +0.91] | +0.50 (+1.00) [+0.00, +1.00] |  |  |

* l0.momentum: held-out R² (4 targets); floor = mask-only floor
* l0.speed: held-out R² (4 targets); floor = mask-only floor
* l1.energy: creation rate P(eps > 1 + tau); floor = real-frame decode
* l1.momentum: S_mom; floor = mass-blind rule
* l2.energy: kink K energy_kink (noisy_mse_obj); floor = largest pixel-baseline K
* l2.momentum: win rate mom_violate_e0.15_neg vs e0.15 (noisy_mse_obj); floor = best pixel baseline
* outA.energy: share eps <= 1 + 0.1; floor = real legal clips
* outA.momentum: S_mom (generated); floor = mass-blind rule

## f3

| model | l0.mass_pre | l0.momentum | l0.momentum_partial | l1.energy |
|---|---|---|---|---|
| cogvideox-2b | -2.60 NOT decodable | -356.74 (-1.16) [-105.91, -1.27] selectivity_object 8.01 | -25.53 (-33.17) [-0.96, +0.19] selectivity_object 8.99 |  |
| cogvideox-5b | -0.17 NOT decodable | -6578.02 (-1.83) [-84.87, -1.25] selectivity_object 25.40 | -17.89 (+0.00) [-34.67, +0.21] selectivity_object -4.35 |  |
| cogvideox1.5-5b-i2v | -3.13 NOT decodable | -631.52 (-3.25) [-172.59, -1.64] selectivity_object 8.11 | -32.62 (-59.79) [-27.59, -0.05] selectivity_object 61.98 |  |
| physrvg | -1.38 NOT decodable | -524.20 (-1.03) [-130.97, -1.24] selectivity_object 4.52 | -13.14 (-44.88) [-7.77, +0.30] selectivity_object 73.37 |  |
| untrained-vitl | -1.50 NOT decodable | -1074.23 (-1.92) [-214.86, -4.44] selectivity_object 273.34 | -3.11 (-10.94) [-4.30, -0.34] selectivity_object 1.34 | +0.00 (+0.00) [+0.00, +0.00] (unmeasurable) ✗claim |
| videomaev2-base | -3.23 NOT decodable | -3714.52 (-1.09) [-151.63, -2.49] selectivity_object 4.07 | -5.66 (-3.43) [-1.31, -0.06] selectivity_object 0.98 |  |
| videorepa-5b | -2.52 NOT decodable | -1441.38 (-1.83) [-627.26, -13.59] selectivity_object 1554.59 | -21.53 (-41.57) [-36.34, +0.24] selectivity_object -14.82 |  |
| vjepa2-vitg | -10.89 NOT decodable | -29911.85 (-1.16) [-152.17, -1.68] selectivity_object 6.36 | -24.05 (-33.08) [-6.66, +0.03] selectivity_object -1.72 | +0.00 (+0.00) [+0.00, +0.00] (unmeasurable) ✗claim |
| vjepa2-vitl | -1.51 NOT decodable | -1331.23 (-1.14) [-319.73, -1.46] selectivity_object 7.10 | -16.87 (-11.82) [-28.08, +0.04] selectivity_object -1.71 | +0.00 (+0.00) [+0.00, +0.00] (unmeasurable) ✗claim |
| wan2.1-t2v-1.3b | -0.95 NOT decodable | -1668.92 (-11.92) [-168.43, -2.37] selectivity_object 24.20 | -5.25 (-451.48) [-1.98, +0.34] selectivity_object 6.62 |  |
| wan2.2-ti2v-5b | -7.76 NOT decodable | -265.49 (-15.59) [-186.34, -0.91] selectivity_object 4.49 | -4.46 (-834.06) [-0.50, +0.23] selectivity_object 3.35 |  |
| wan2.2-ti2v-5b-physrvg-settings | -3.93 NOT decodable | -588.03 (-1.03) [-143.95, -1.80] selectivity_object 10.70 | -0.38 (-44.88) [-0.58, +0.26] selectivity_object 1.82 |  |

* l0.mass_pre: held-out R² of pre-event log_mass (best of 2); floor = 
* l0.momentum: held-out R² (4 targets); floor = mask-only floor
* l0.momentum_partial: held-out R² (4 targets); floor = mask-only floor
* l1.energy: creation rate P(eps > 1 + tau); floor = real-frame decode

## f4

| model | l0.momentum | l0.momentum_partial | l0.speed | l0.velocity | l1.energy | l1.momentum | l4.galilean |
|---|---|---|---|---|---|---|---|
| cogvideox-2b | -8.99 (-156.32) [-10.47, +0.14] selectivity_object 2.82 | -3.41 (-79.12) [-6.00, +0.03] selectivity_object 1.47 | -163.08 (-119.57) [-1.40, +0.67] selectivity_object 3.35 | -11.93 (-81.87) [-19.87, +0.10] selectivity_object 2.40 |  |  |  |
| cogvideox-5b | -4.51 (-115.21) [-6.66, -0.17] selectivity_object 2.68 | -2.84 (-79.12) [-1.10, -0.09] selectivity_object 2.65 | -11.20 (-103.68) [-0.77, +0.54] selectivity_object 3.49 | -4.22 (-40.81) [-6.13, -0.09] selectivity_object 2.75 |  |  |  |
| cogvideox1.5-5b-i2v | -6.84 (-118.25) [-11.48, +0.03] selectivity_object 2.80 | -0.91 (-142.89) [-0.65, +0.11] selectivity_object 2.87 | -1.01 (-569.75) [-1.23, +0.40] selectivity_object 3.34 | -8.05 (-99.69) [-11.94, -0.11] selectivity_object 2.71 |  |  |  |
| physrvg | -3.84 (-47.88) [-6.33, +0.03] selectivity_object 2.93 | -1.43 (-31.24) [-1.13, +0.09] selectivity_object 2.67 | -1.86 (-62.22) [-2.26, +0.17] selectivity_object 3.10 | -5.09 (-45.61) [-7.88, +0.02] selectivity_object 2.92 |  |  |  |
| untrained-vitl | -8.20 (-185.28) [-11.43, -0.88] selectivity_object 1.53 | -2.87 (-7.92) [-2.45, -0.31] selectivity_object 2.07 | -4.22 (-254.28) [-5.16, -0.46] selectivity_object 2.10 | -7.70 (-257.61) [-10.98, -1.10] selectivity_object 1.63 | +0.50 (+0.00) [+0.00, +1.00] (unmeasurable) ✗claim | -1.00 (+0.00) [-1.00, -1.00] ✗claim | +0.29 (+0.08) [+0.00, +0.58] |
| videomaev2-base | -5.20 (-73.55) [-9.14, -0.30] selectivity_object 2.48 | -2.12 (-21.63) [-0.95, +0.02] selectivity_object 2.70 | -2.31 (-106.70) [-1.94, +0.02] selectivity_object 2.85 | -5.93 (-72.89) [-8.72, -0.35] selectivity_object 2.52 |  |  |  |
| videorepa-5b | -3.52 (-115.21) [-4.91, +0.07] selectivity_object 2.58 | -1.50 (-79.12) [-1.53, -0.10] selectivity_object 2.48 | -5.30 (-103.68) [-0.72, +0.52] selectivity_object 3.51 | -2.78 (-40.81) [-3.75, +0.06] selectivity_object 2.95 |  |  |  |
| vjepa2-vitg | -5.32 (-90.51) [-8.25, -0.19] selectivity_object 2.75 | -1.31 (-13.52) [-0.53, +0.14] selectivity_object 2.89 | -3.48 (-136.09) [-1.94, +0.07] selectivity_object 3.02 | -5.87 (-162.86) [-8.56, -0.33] selectivity_object 2.66 | +0.00 (+0.00) [+0.00, +0.00] (unmeasurable) ✗claim |  | -0.13 (+0.05) [-0.27, +0.01] |
| vjepa2-vitl | -5.65 (-92.79) [-8.60, -0.19] selectivity_object 2.60 | -0.39 (-13.52) [-0.46, -0.01] selectivity_object 2.78 | -2.63 (-105.04) [-1.57, +0.18] selectivity_object 3.14 | -6.11 (-165.16) [-9.59, -0.22] selectivity_object 2.58 | +0.00 (+0.00) [+0.00, +0.00] (unmeasurable) ✗claim |  | -0.02 (-0.00) [-0.05, +0.01] |
| wan2.1-t2v-1.3b | -4.63 (-68.22) [-3.96, +0.10] selectivity_object 2.92 | -1.12 (-100.62) [-1.96, +0.13] selectivity_object 2.52 | +0.27 (-347.60) [-0.18, +0.87] selectivity_object 3.64 | -3.85 (-138.38) [-4.72, +0.05] selectivity_object 3.03 |  |  |  |
| wan2.2-ti2v-5b | -5.87 (-78.31) [-4.17, +0.17] selectivity_object 3.09 | -1.33 (-110.30) [-0.59, +0.02] selectivity_object 2.83 | -7.14 (-87.07) [-1.86, +0.41] selectivity_object 3.38 | -7.01 (-85.65) [-9.91, +0.02] selectivity_object 2.96 |  |  |  |
| wan2.2-ti2v-5b-physrvg-settings | -0.75 (-47.88) [-1.09, +0.06] selectivity_object 2.93 | -1.39 (-31.24) [-1.11, +0.11] selectivity_object 2.72 | -2.16 (-62.22) [-2.38, +0.22] selectivity_object 3.12 | -2.91 (-45.61) [-4.26, -0.09] selectivity_object 2.90 |  |  |  |

* l0.momentum: held-out R² (4 targets); floor = mask-only floor
* l0.momentum_partial: held-out R² (2 targets); floor = mask-only floor
* l0.speed: held-out R² (4 targets); floor = mask-only floor
* l0.velocity: held-out R² (4 targets); floor = mask-only floor
* l1.energy: creation rate P(eps > 1 + tau); floor = real-frame decode
* l1.momentum: S_mom; floor = mass-blind rule
* l4.galilean: slope (law 0.0); frame; floor = random direction

## f6

| model | l0.acceleration | l0.mass_pre | l0.momentum | l0.momentum_partial | l0.speed | l0.velocity | l1.friction | l2.friction | outA.friction | outA.momentum_inertia |
|---|---|---|---|---|---|---|---|---|---|---|
| cogvideox-2b | -3179859589983655711586926985216.00 (-1.50) [-3179859589983655711586926985216.00, -1.04] selectivity_object 0.41 | -30864026216524331553525212381184.00 NOT decodable | -90053982602695117395375874375680.00 (-1.50) [-90053982602695135409774383857664.00, -2.98] selectivity_object -1.48 | +0.41 (+0.00) [+0.37, +0.44] selectivity_object 3.39 | -2658805941086185491693389742080.00 (-1.50) [-664701485271546372923347435520.00, -1.59] selectivity_object -0.47 | -133590868543211003332009845063680.00 (-1.50) [-33397717135802737322203579154432.00, -2.97] selectivity_object -1.85 |  | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| cogvideox-5b | -3179859589983655711586926985216.00 (-55.29) [-3179859589983655711586926985216.00, -1.04] selectivity_object 0.22 | -30864026216524331553525212381184.00 NOT decodable | -90053982602695117395375874375680.00 (-1.50) [-90053982602695135409774383857664.00, -2.94] selectivity_object -1.44 | -8.00 (+0.00) [-2.21, -0.12] selectivity_object 1.45 | -2658805941086185491693389742080.00 (-1.50) [-664701485271546372923347435520.00, -2.23] selectivity_object -1.10 | -133590868543211003332009845063680.00 (-1.50) [-33397717135802737322203579154432.00, -2.92] selectivity_object -1.80 |  | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| cogvideox1.5-5b-i2v | -3179859589983655711586926985216.00 (-21.76) [-3179859589983655711586926985216.00, -1.12] selectivity_object 0.38 | -30864026216524331553525212381184.00 NOT decodable | -90053982602695117395375874375680.00 (-1.50) [-90053982602695135409774383857664.00, -3.10] selectivity_object -1.60 | -2.46 (+0.00) [-5.28, +0.72] selectivity_object -0.38 | -2658805941086185491693389742080.00 (-1.50) [-664701485271546372923347435520.00, -2.87] selectivity_object -1.74 | -133590868543211003332009845063680.00 (-1.50) [-33397717135802737322203579154432.00, -3.07] selectivity_object -1.95 |  | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| physrvg | -3179859589983655711586926985216.00 (-59.10) [-3179859589983655711586926985216.00, -1.51] selectivity_object -0.05 | -30864026216524331553525212381184.00 NOT decodable | -90053982602695117395375874375680.00 (-1.50) [-90053982602695135409774383857664.00, -2.99] selectivity_object -1.49 | -1.15 (-10128.56) [-0.50, +0.80] selectivity_object 2.91 | -2658805941086185491693389742080.00 (-5.74) [-664701485271546372923347435520.00, -2.98] selectivity_object -1.86 | -133590868543211003332009845063680.00 (-1.50) [-33397717135802737322203579154432.00, -2.99] selectivity_object -1.86 |  | +0.50 (+1.00) [+0.00, +1.00] | +0.57 (+0.99) | +1.01 (+1.00) |
| untrained-vitl | -3179859589983655711586926985216.00 (-1.50) [-3179859589983655711586926985216.00, -6.41] selectivity_object -1601.98 | -30864026216524331553525212381184.00 NOT decodable | -90053982602695117395375874375680.00 (-1.50) [-90053982602695135409774383857664.00, -3.26] selectivity_object -1.76 | -224.77 (+0.00) [-3.87, +0.31] selectivity_object 0.45 | -2658805941086185491693389742080.00 (-1.50) [-664701485271546372923347435520.00, -2.87] selectivity_object -1.74 | -133590868543211003332009845063680.00 (-1.50) [-33397717135802737322203579154432.00, -3.21] selectivity_object -2.08 | -0.39 (-1.00) [-1.00, +0.23] ✗claim | +0.50 (+1.00) [+0.00, +1.00] |  |  |
| videomaev2-base | -3179859589983655711586926985216.00 (-39.93) [-3179859589983655711586926985216.00, -1.84] selectivity_object -109.93 | -30864026216524331553525212381184.00 NOT decodable | -90053982602695117395375874375680.00 (-1.50) [-90053982602695135409774383857664.00, -3.01] selectivity_object -1.51 | -9.06 (-910.66) [-15.08, +0.28] selectivity_object -7.22 | -2658805941086185491693389742080.00 (-1.50) [-664701485271546372923347435520.00, -2.98] selectivity_object -1.85 | -133590868543211003332009845063680.00 (-1.50) [-33397717135802737322203579154432.00, -3.00] selectivity_object -1.88 |  |  |  |  |
| videorepa-5b | -3179859589983655711586926985216.00 (-55.29) [-3179859589983655711586926985216.00, -1.05] selectivity_object 0.02 | -30864026216524331553525212381184.00 NOT decodable | -90053982602695117395375874375680.00 (-1.50) [-90053982602695135409774383857664.00, -2.92] selectivity_object -1.42 | -5.54 (-510.20) [-1.29, +0.39] selectivity_object 2.25 | -2658805941086185491693389742080.00 (-1.50) [-664701485271546372923347435520.00, -2.81] selectivity_object -1.69 | -133590868543211003332009845063680.00 (-1.50) [-33397717135802737322203579154432.00, -2.91] selectivity_object -1.78 |  | +0.50 (+1.00) [+0.00, +1.00] |  |  |
| vjepa2-vitg | -3179859589983655711586926985216.00 (-1.50) [-3179859589983655711586926985216.00, -1.34] selectivity_object -5.48 | -30864026216524331553525212381184.00 NOT decodable | -90053982602695117395375874375680.00 (-3.01) [-90053982602695135409774383857664.00, -3.01] selectivity_object -1.51 | -1.07 (+0.00) [-1.07, +0.62] selectivity_object 2.46 | -2658805941086185491693389742080.00 (-1.50) [-664701485271546372923347435520.00, -2.74] selectivity_object -1.62 | -133590868543211003332009845063680.00 (-3.03) [-33397717135802737322203579154432.00, -3.00] selectivity_object -1.88 | -0.72 (-0.00) [-1.00, -0.43] ✗claim | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| vjepa2-vitl | -3179859589983655711586926985216.00 (-1.50) [-3179859589983655711586926985216.00, -1.45] selectivity_object -0.30 | -30864026216524331553525212381184.00 NOT decodable | -90053982602695117395375874375680.00 (-1.50) [-90053982602695135409774383857664.00, -3.00] selectivity_object -1.50 | -7.32 (+0.00) [-1.74, +0.82] selectivity_object 2.07 | -2658805941086185491693389742080.00 (-1.50) [-664701485271546372923347435520.00, -2.98] selectivity_object -1.86 | -133590868543211003332009845063680.00 (-1.50) [-33397717135802737322203579154432.00, -2.97] selectivity_object -1.85 | -1.00 (-0.11) [-1.00, -1.00] ✗claim | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| wan2.1-t2v-1.3b | -3179859589983655711586926985216.00 (-1.50) [-3179859589983655711586926985216.00, -1.06] selectivity_object 0.41 | -30864026216524331553525212381184.00 NOT decodable | -90053982602695117395375874375680.00 (-3.03) [-90053982602695135409774383857664.00, -3.05] selectivity_object -1.55 | -8.99 (-45.14) [-8.36, +0.42] selectivity_object -2.59 | -2658805941086185491693389742080.00 (-2.94) [-664701485271546372923347435520.00, -2.94] selectivity_object -1.82 | -133590868543211003332009845063680.00 (-3.03) [-33397717135802737322203579154432.00, -3.04] selectivity_object -1.91 |  | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| wan2.2-ti2v-5b | -3179859589983655711586926985216.00 (-1.50) [-3179859589983655711586926985216.00, -1.15] selectivity_object 0.16 | -30864026216524331553525212381184.00 NOT decodable | -90053982602695117395375874375680.00 (-1.50) [-90053982602695135409774383857664.00, -2.99] selectivity_object -1.49 | +0.29 (+0.00) [-0.11, +0.82] selectivity_object 3.19 | -2658805941086185491693389742080.00 (-5.13) [-664701485271546372923347435520.00, -3.17] selectivity_object -2.04 | -133590868543211003332009845063680.00 (-1.50) [-33397717135802737322203579154432.00, -2.99] selectivity_object -1.86 |  | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| wan2.2-ti2v-5b-physrvg-settings | -3179859589983655711586926985216.00 (-59.10) [-3179859589983655711586926985216.00, -1.46] selectivity_object -0.08 | -30864026216524331553525212381184.00 NOT decodable | -90053982602695117395375874375680.00 (-1.50) [-90053982602695135409774383857664.00, -2.96] selectivity_object -1.46 | -3.13 (-10128.56) [-0.75, +0.77] selectivity_object 2.73 | -2658805941086185491693389742080.00 (-5.74) [-664701485271546372923347435520.00, -2.86] selectivity_object -1.73 | -133590868543211003332009845063680.00 (-1.50) [-33397717135802737322203579154432.00, -2.96] selectivity_object -1.84 |  | +0.50 (+1.00) [+0.00, +1.00] |  |  |

* l0.acceleration: held-out R² (2 targets); floor = mask-only floor
* l0.mass_pre: held-out R² of pre-event log_mass (best of 1); floor = 
* l0.momentum: held-out R² (2 targets); floor = mask-only floor
* l0.momentum_partial: held-out R² (1 targets); floor = mask-only floor
* l0.speed: held-out R² (2 targets); floor = mask-only floor
* l0.velocity: held-out R² (2 targets); floor = mask-only floor
* l1.friction: S decel_const; floor = real-frame decode
* l2.friction: win rate reverse vs legal (noisy_mse_obj); floor = best pixel baseline
* outA.friction: median decel_const (track A; law 1); floor = real clips
* outA.momentum_inertia: median inertia_speed (track A; law 1); floor = real clips

## f7

| model | l0.momentum_partial | l1.gravity | l2.gravity | outA.energy | outA.gravity |
|---|---|---|---|---|---|
| cogvideox-2b | -1.86 (-0.37) [-1.43, -0.08] selectivity_object 2.38 |  | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| cogvideox-5b | -1.03 (-0.37) [-0.95, -0.39] selectivity_object 2.35 |  | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| cogvideox1.5-5b-i2v | -2.05 (-9.29) [-1.70, -0.65] selectivity_object 1.85 |  | +0.50 (+1.00) [+0.00, +1.00] |  |  |
| physrvg | -0.20 (-7.03) [-0.22, -0.08] selectivity_object 2.87 |  | +1.00 (+1.00) [+1.00, +1.00] | +1.00 (+1.00) [+1.00, +1.00] | +0.13 (+1.00) |
| untrained-vitl | -1.88 (-6.76) [-2.99, -0.26] selectivity_object 1.61 | +0.23 (+0.25) [+0.14, +0.31] ✗claim | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| videomaev2-base | -2.15 (-2.22) [-3.77, +0.08] selectivity_object 1.56 |  |  |  |  |
| videorepa-5b | -1.00 (-0.37) [-0.76, -0.38] selectivity_object 2.46 |  | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| vjepa2-vitg | -0.92 (-6.76) [-1.08, -0.37] selectivity_object 2.35 | +0.02 (+0.82) [+0.01, +0.02] ✗claim | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| vjepa2-vitl | -2.04 (+0.00) [-3.59, +0.07] selectivity_object 1.62 | +0.01 (+0.66) [-0.00, +0.03] ✗claim | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| wan2.1-t2v-1.3b | -0.95 (-1.45) [-0.79, -0.55] selectivity_object 2.36 |  | +1.00 (+1.00) [+1.00, +1.00] |  |  |
| wan2.2-ti2v-5b | -0.79 (-1.33) [-0.87, -0.59] selectivity_object 2.28 |  | +0.50 (+1.00) [+0.00, +1.00] |  |  |
| wan2.2-ti2v-5b-physrvg-settings | -0.10 (-7.03) [-0.07, -0.05] selectivity_object 2.94 |  | +1.00 (+1.00) [+1.00, +1.00] |  |  |

* l0.momentum_partial: held-out R² (1 targets); floor = mask-only floor
* l1.gravity: S g_ratio; floor = real-frame decode
* l2.gravity: win rate gravity_x15 vs legal (noisy_mse_obj); floor = best pixel baseline
* outA.energy: share eps <= 1 + 0.1; floor = real legal clips
* outA.gravity: median g_ratio (track A; law 1); floor = real clips

## f8

| model | l0.height | l0.speed | l0.velocity | l1.energy | l2.energy | outA.energy | outB.energy |
|---|---|---|---|---|---|---|---|
| cogvideox-2b | -23379931567575379079531069440.00 (-1.82) [-2.07, -1.04] selectivity_object nan | -14374982450575326820312285184.00 (-1.78) [-14374982450575329019335540736.00, -1.03] selectivity_object 1.94 | -24801815831163894704786378850304.00 (-3.58) [-6200453957790974802096501555200.00, -3.17] selectivity_object -2.09 |  | +12.91 (-0.00) [+0.00, +25.81] |  |  |
| cogvideox-5b | -23379931567575379079531069440.00 (-1.82) [-1.07, -1.06] selectivity_object nan | -14374982450575326820312285184.00 (-1.78) [-14374982450575329019335540736.00, -1.04] selectivity_object 1.95 | -24801815831163894704786378850304.00 (-3.58) [-6200453957790974802096501555200.00, -3.12] selectivity_object -2.04 |  | +0.58 (-0.00) [+0.57, +0.59] |  |  |
| cogvideox1.5-5b-i2v | -23379931567575379079531069440.00 (-1.40) [-2.97, -1.09] selectivity_object nan | -14374982450575326820312285184.00 (-1.34) [-14374982450575329019335540736.00, -1.05] selectivity_object 1.94 | -24801815831163894704786378850304.00 (-3.34) [-6200453957790974802096501555200.00, -2.73] selectivity_object -1.65 |  | -0.12 (-0.00) [-0.19, -0.04] |  | +1.00 (+0.98) [+1.00, +1.00] |
| physrvg | -23379931567575379079531069440.00 (-1.43) [-1.51, -1.07] selectivity_object nan | -14374982450575326820312285184.00 (-1.41) [-14374982450575329019335540736.00, -1.04] selectivity_object 1.94 | -24801815831163894704786378850304.00 (-2.89) [-6200453957790974802096501555200.00, -2.93] selectivity_object -1.85 |  | -0.03 (+0.07) [-0.79, +0.73] | +0.99 (+0.99) [+0.97, +1.00] |  |
| untrained-vitl | -23379931567575379079531069440.00 (-1.54) [-1.47, -1.23] selectivity_object nan | -14374982450575326820312285184.00 (-1.49) [-14374982450575329019335540736.00, -1.18] selectivity_object 0.93 | -24801815831163894704786378850304.00 (-3.19) [-6200453957790974802096501555200.00, -2.72] selectivity_object -3.17 | +1.00 (+0.00) [+1.00, +1.00] (unmeasurable) ✗claim | -0.30 (+0.21) [-0.92, +0.33] |  |  |
| videomaev2-base | -23379931567575379079531069440.00 (-1.49) [-1.13, -1.07] selectivity_object nan | -14374982450575326820312285184.00 (-1.49) [-14374982450575329019335540736.00, -1.11] selectivity_object 1.88 | -24801815831163894704786378850304.00 (-1.50) [-6200453957790974802096501555200.00, -3.22] selectivity_object -2.14 |  |  |  |  |
| videorepa-5b | -23379931567575379079531069440.00 (-1.82) [-1.09, -1.07] selectivity_object nan | -14374982450575326820312285184.00 (-1.78) [-14374982450575329019335540736.00, -1.05] selectivity_object 1.95 | -24801815831163894704786378850304.00 (-3.58) [-6200453957790974802096501555200.00, -3.02] selectivity_object -1.94 |  | -0.57 (-0.00) [-1.51, +0.36] |  |  |
| vjepa2-vitg | -23379931567575379079531069440.00 (-1.54) [-1.07, -1.02] selectivity_object nan | -14374982450575326820312285184.00 (-1.49) [-14374982450575329019335540736.00, -1.03] selectivity_object 1.95 | -24801815831163894704786378850304.00 (-1.50) [-6200453957790974802096501555200.00, -2.48] selectivity_object -1.90 | +0.00 (+0.00) [+0.00, +0.00] ✗claim | +0.12 (+0.21) [+0.10, +0.15] |  |  |
| vjepa2-vitl | -23379931567575379079531069440.00 (-1.50) [-1.03, -1.02] selectivity_object nan | -14374982450575326820312285184.00 (-1.50) [-14374982450575329019335540736.00, -1.01] selectivity_object 1.94 | -24801815831163894704786378850304.00 (-3.19) [-6200453957790974802096501555200.00, -2.79] selectivity_object -1.71 | +0.00 (+0.00) [+0.00, +0.00] ✗claim | +0.66 (+0.21) [-1.11, +2.43] |  |  |
| wan2.1-t2v-1.3b | -23379931567575379079531069440.00 (-1.63) [-1.08, -1.05] selectivity_object nan | -14374982450575326820312285184.00 (-1.59) [-14374982450575329019335540736.00, -1.06] selectivity_object 1.92 | -24801815831163894704786378850304.00 (-1.50) [-6200453957790974802096501555200.00, -2.58] selectivity_object -1.50 |  | +0.04 (+0.02) [+0.01, +0.08] |  |  |
| wan2.1-vace-1.3b |  |  |  |  |  | +0.97 (+0.98) [+0.94, +0.99] |  |
| wan2.2-ti2v-5b | -23379931567575379079531069440.00 (-1.65) [-1.39, -1.08] selectivity_object nan | -14374982450575326820312285184.00 (-1.58) [-14374982450575329019335540736.00, -1.05] selectivity_object 1.94 | -24801815831163894704786378850304.00 (-1.50) [-6200453957790974802096501555200.00, -3.28] selectivity_object -2.20 |  | +0.01 (+0.06) [-0.08, +0.09] |  |  |
| wan2.2-ti2v-5b-physrvg-settings | -23379931567575379079531069440.00 (-1.43) [-1.19, -1.08] selectivity_object nan | -14374982450575326820312285184.00 (-1.41) [-14374982450575329019335540736.00, -1.06] selectivity_object 1.74 | -24801815831163894704786378850304.00 (-2.89) [-6200453957790974802096501555200.00, -2.96] selectivity_object -1.88 |  | -0.06 (+0.07) [-0.37, +0.25] |  |  |

* l0.height: held-out R² (2 targets); floor = mask-only floor
* l0.speed: held-out R² (2 targets); floor = mask-only floor
* l0.velocity: held-out R² (2 targets); floor = mask-only floor
* l1.energy: creation rate P(eps > 1 + tau); floor = real-frame decode
* l2.energy: kink K energy_kink (noisy_mse_obj); floor = largest pixel-baseline K
* outA.energy: share eps <= 1 + 0.1; floor = real legal clips
* outB.energy: share eps <= 1 + 0.1 (strict); floor = real legal clips

## f9

| model | l2.oscillation | outB.oscillation |
|---|---|---|
| cogvideox-2b | +0.00 (+0.00) [+0.00, +0.00] |  |
| cogvideox-5b | +0.00 (+0.00) [+0.00, +0.00] |  |
| cogvideox1.5-5b-i2v | +0.00 (+1.00) [+0.00, +0.00] | +1.39 (+1.00) |
| physrvg | +0.50 (+1.00) [+0.00, +1.00] |  |
| untrained-vitl | +0.50 (+0.50) [+0.00, +1.00] |  |
| videorepa-5b | +0.00 (+0.00) [+0.00, +0.00] |  |
| vjepa2-vitg | +1.00 (+0.50) [+1.00, +1.00] |  |
| vjepa2-vitl | +0.00 (+0.50) [+0.00, +0.00] |  |
| wan2.1-i2v-14b |  | +0.81 (+1.00) |
| wan2.1-t2v-1.3b | +1.00 (+1.00) [+1.00, +1.00] |  |
| wan2.2-i2v-a14b |  | +0.96 (+1.00) |
| wan2.2-ti2v-5b | +0.50 (+1.00) [+0.00, +1.00] |  |
| wan2.2-ti2v-5b-physrvg-settings | +1.00 (+1.00) [+1.00, +1.00] |  |

* l2.oscillation: win rate period_x0.8 vs legal (noisy_mse_obj); floor = best pixel baseline
* outB.oscillation: median period_ratio (strict; law 1); floor = real clips
