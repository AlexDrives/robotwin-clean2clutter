# NYU Exported Data Verification Summary

- Generated (UTC): `2026-12-14T14:43:24.430372+00:00`
- SHA256SUMS.txt verified: **13 files, 0 mismatches**
- First-20 cross-check vs `s22k8k_20ep_episodes.csv`: **2000 rows, 0 mismatches**

## 1. Submitted `22k+8k` 80-Episode Pool

| Depth | C2C (%) | C2R (%) | Mean (%) |
| --- | ---: | ---: | ---: |
| N=7 | 296/350 (84.57%) | 228/350 (65.14%) | 74.86% |
| N=10 | 421/500 (84.20%) | 327/500 (65.40%) | 74.80% |
| N=20 | 833/1000 (83.30%) | 595/1000 (59.50%) | 71.40% |
| N=40 | 1654/2000 (82.70%) | 1162/2000 (58.10%) | 70.40% |
| N=50 | 2069/2500 (82.76%) | 1472/2500 (58.88%) | 70.82% |
| N=60 | 2486/3000 (82.87%) | 1761/3000 (58.70%) | 70.78% |
| N=80 | 3320/4000 (83.00%) | 2347/4000 (58.67%) | 70.84% |

- **Finite-pool 80-ep subsampling at N=10 (5,000 trials)**:
  - C2C obs `84.20%` vs 95% band `[80.20%, 85.60%]`, draws >= obs: `1070/5000` (p=0.2140)
  - C2R obs `65.40%` vs 95% band `[55.20%, 62.00%]`, draws >= obs: `0/5000` (p=0.000000)

## 2. Same-Protocol Long Paired Comparisons (`22k+8k` vs `+5k` and `+6k`)

- **22k+8k vs +5k (50 ep) [demo_clean]**: index mismatch `1043/2500 (41.72%, 34/50 tasks)` | seed-matched `2355` pairs: `1963->1951` (`-0.51 pp` pooled, `-0.43 pp` task-eq, boot 95% CI `[-1.56, +0.65]`), only-A/only-B = `109/97` (flips `206`, `8.8%`), McNemar `p=0.4435`
- **22k+8k vs +5k (50 ep) [demo_randomized]**: index mismatch `1179/2500 (47.16%, 37/50 tasks)` | seed-matched `2354` pairs: `1412->1422` (`+0.42 pp` pooled, `+0.45 pp` task-eq, boot 95% CI `[-1.19, +2.09]`), only-A/only-B = `177/187` (flips `364`, `15.5%`), McNemar `p=0.6372`
- **22k+8k vs +6k (20 ep) [demo_clean]**: index mismatch `271/1000 (27.10%, 25/50 tasks)` | seed-matched `945` pairs: `791->777` (`-1.48 pp` pooled, `-1.33 pp` task-eq, boot 95% CI `[-3.17, +0.48]`), only-A/only-B = `50/36` (flips `86`, `9.1%`), McNemar `p=0.1606`
- **22k+8k vs +6k (20 ep) [demo_randomized]**: index mismatch `308/1000 (30.80%, 27/50 tasks)` | seed-matched `925` pairs: `563->557` (`-0.65 pp` pooled, `-0.77 pp` task-eq, boot 95% CI `[-3.47, +1.91]`), only-A/only-B = `67/61` (flips `128`, `13.8%`), McNemar `p=0.6587`

## 3. Early 10-Task Progression (Old Protocol, 20 ep/task)

- `main30k`: C2C `144/200 (72.0%)`, C2R `54/200 (27.0%)`
- `main40k`: C2C `140/200 (70.0%)`, C2R `41/200 (20.5%)`
- `strong40k10k`: C2C `154/200 (77.0%)`, C2R `80/200 (40.0%)`
  - Seed-paired `30k->40k` [demo_clean]: `173` pairs, `124->119` (`-2.89 pp`, only-A/only-B `17/12`, p=`0.4583`)
  - Seed-paired `30k->40k` [demo_randomized]: `172` pairs, `46->39` (`-4.07 pp`, only-A/only-B `27/20`, p=`0.3817`)
  - Seed-paired `40k->40k+10k` [demo_clean]: `174` pairs, `121->136` (`+8.62 pp`, only-A/only-B `12/27`, p=`0.0237`)
  - Seed-paired `40k->40k+10k` [demo_randomized]: `174` pairs, `37->71` (`+19.54 pp`, only-A/only-B `17/51`, p=`0.0000`)

## 4. Training Scalar Curves (TensorBoard Wall-Clock & VLA Loss)

- `early_main40k`: steps `1..40000` (1 segments), wall `1.551 s/step` (median `1.499 s`), total `17.23 h`, VLA loss `0.1501 -> 0.0109`
- `early_strong40k10k`: steps `1..10000` (1 segments), wall `1.621 s/step` (median `1.528 s`), total `4.5 h`, VLA loss `0.0342 -> 0.0134`
- `stage1_scratch22k`: steps `1..22487` (3 segments), wall `1.666 s/step` (median `1.569 s`), total `10.53 h`, VLA loss `0.1678 -> 0.0174`
- `stage2_cont8k`: steps `1..8000` (1 segments), wall `1.915 s/step` (median `1.8 s`), total `4.25 h`, VLA loss `0.0545 -> 0.0141`
- `stage3_v3uni15k`: steps `1..6199` (7 segments), wall `8.48 s/step` (median `8.712 s`), total `15.27 h`, VLA loss `0.0146 -> 0.0142`
