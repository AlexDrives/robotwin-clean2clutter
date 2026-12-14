# Verified Episode & Training Telemetry Exports

All 13 files in this directory are read-only, SHA-256-verified exports of our RoboTwin 2.0 evaluations and TensorBoard training curves. No model weights, cluster hostnames, or user credentials are included.

Verify integrity:

```bash
sha256sum -c SHA256SUMS.txt
```

## File Inventory

| File | Checkpoint | Protocol & Coverage | Outcome Summary |
| --- | --- | --- | --- |
| `s22k8k_8k_long_episodes.csv` | `strong_scratch22k_cont8k` (`global_step_8000`, submitted) | New protocol (cap-5 retries, C2C seen / C2R unseen); 50 tasks × 80 ep (C2C) & 42×80 + 8×90 ep (C2R) | C2C: 3,320/4,000 (83.00%); C2R: 2,386/4,080 (58.675% on 80-ep calibration) |
| `s22k8k_v3uni5k_long_episodes.csv` | `s22k8k_v3uni_15k` (`global_step_5000`, `+5k`) | New protocol; 50 tasks × 50 ep per setting | C2C: 2,060/2,500 (82.40%); C2R: 1,475/2,500 (59.00%) |
| `s22k8k_v3uni6k_20ep_episodes.csv` | `s22k8k_v3uni_15k` (`global_step_6000`, `+6k`) | New protocol; 50 tasks × 20 ep per setting | C2C: 824/1,000 (82.40%); C2R: 588/1,000 (58.80%) |
| `s22k_oldprotocol_10ep_episodes.csv` | `strong_scratch24k` (`global_step_22000`, Stage 1) | Old protocol (uncapped retries, both unseen); 48 clean / 49 rand tasks × 10 ep | C2C: 411/480; C2R: 293/490 |
| `main30k_first10tasks_20ep_episodes.csv` | `main_b200x4` (`global_step_30000`) | Old protocol; first 10 tasks × 20 ep per setting | C2C: 144/200 (72.0%); C2R: 54/200 (27.0%) |
| `main40k_first10tasks_20ep_episodes.csv` | `main_b200x4` (`global_step_40000`) | Old protocol; first 10 tasks × 20 ep per setting | C2C: 140/200 (70.0%); C2R: 41/200 (20.5%) |
| `strong40k10k_first10tasks_20ep_episodes.csv` | `strong_main40k_10k` (`global_step_10000`) | Old protocol; first 10 tasks × 20 ep per setting | C2C: 154/200 (77.0%); C2R: 80/200 (40.0%) |
| `per_task_summary.csv` | All 7 runs above | Per-task aggregated counts | — |
| `train_stage1_scratch22k.csv.gz` | `strong_scratch24k` | Training telemetry (steps 1–22,487) | VLA loss `0.3608 → 0.0163` |
| `train_stage2_cont8k.csv.gz` | `strong_scratch22k_cont8k` | Training telemetry (steps 1–8,000) | VLA loss `0.0567 → 0.0125` |
| `train_stage3_v3uni15k.csv.gz` | `s22k8k_v3uni_15k` | Training telemetry (steps 1–6,199) | — |
| `train_early_main40k.csv.gz` | `main_b200x4` | Early unaugmented 40k telemetry | VLA loss `0.3599 → 0.0106` |
| `train_early_strong40k10k.csv.gz` | `strong_main40k_10k` | Early +10k strong continuation telemetry | VLA loss `0.0394 → 0.0178` |

## Episode Schema

- `episode`: 1-based rollout index within `(task, setting)`.
- `seed`: RoboTwin scene seed (starting at `100000`).
- `success`: binary outcome (`1` success, `0` failure).
- `steps` / `max_steps`: executed action steps and task step limit (blank if `status_note` is `no_scene` or `dual_worker`).
- `skipped_seeds`: number of expert-failed seeds skipped prior to this rollout (`0–4` under the cap-5 protocol).
- `expert_exhausted`: `1` if all 5 expert attempts failed and the policy was still evaluated or scored as failure.
- `status_note`: `no_scene`, `dual_worker`, or `backfilled` when applicable.
- `instruction_type`: `seen` or `unseen` (`instruction_text` was not logged by the original evaluation runner).
