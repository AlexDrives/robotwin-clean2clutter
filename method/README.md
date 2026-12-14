# Clean-Only Training & Evaluation Pipeline (`method/`)

This directory contains the self-contained training, augmentation, sampling, and RoboTwin 2.0 evaluation code used for our **Ant LingBot Embodied VLA Challenge** preliminary submission (`22k+8k`, `strong_scratch22k_cont8k/global_step_8000`).

## Constraints & Provenance

- **Training data:** Strictly the 50 clean tasks of RoboTwin 2.0 `aloha-agilex_clean_50` (50 demos/task = 2,500 trajectories, 549,787 frames at 320×240, 50 fps LeRobot v3.0 video). Zero randomized trajectories were used.
- **Normalization stats:** Computed strictly from clean demonstrations (`configs/norm_stats/robotwin_clean.json`, SHA-256 `92b37257234b37c8642894997847da496c6e6bb550c2968eced4439c8b6bed31`), avoiding the official mixed clean+randomized statistics.
- **Upstream pins:** Built on [Robbyant/lingbot-vla-v2](https://github.com/Robbyant/lingbot-vla-v2) (`be969b8`) and [RoboTwin-Platform/RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) (`13c3c47`).

## Directory Structure

```text
method/
├── train.sh                         # Two-stage clean-only training runner (STAGE=1|2|all)
├── eval.sh                          # Multi-GPU 50-task RoboTwin 2.0 evaluator (C2C + C2R)
├── configs/
│   ├── aug_whitelist.json           # Stage 1 pixel regularization (p_identity=0.30)
│   ├── aug_strong.json              # Stage 2 Fourier spectral modulation + 40% wrist dropout
│   ├── robotwin_clean.yaml          # Training & model hyperparameters
│   ├── robot_configs/robotwin_clean.yaml
│   ├── norm_stats/robotwin_clean.json
│   ├── robotwin_clean.txt           # 50-dataset manifest
│   ├── tasks50.json                 # Official 50-task list
│   └── nvidia_icd.json              # Vulkan ICD for headless SAPIEN rendering
└── src/
    ├── setup_lingbot.sh             # Clones lingbot-vla-v2@be969b8 and applies method.diff
    ├── patches/method.diff          # Minimal 5-file upstream diff (Fourier aug + wrist dropout)
    ├── patch_upstream.py            # Environment-gated runtime hooks
    ├── lingbot_aug.py               # 8x8 symmetric Fourier amplitude modulation & pixel augs
    ├── lingbot_sampling.py          # Uniform task sampling + motion-weighted frame sampling
    ├── make_frame_weights.py        # Computes meta/frame_weights.npy (0.3 if delta < 1e-3 else 1.0)
    ├── make_seen_pool.py            # Extracts seen instruction pools
    ├── convert_robotwin_to_lerobot.py
    ├── prepare_data.sh
    ├── eval_one_task.sh
    ├── patch_eval_client.py
    ├── stage_ckpt.py
    └── make_results_first_n.py
```

## Quickstart

```bash
export CKPT_DIR=/path/to/ckpts
export DATA_DIR=/path/to/data
export ROBOTWIN_DIR=/path/to/RoboTwin
export RUNS_DIR=/path/to/runs
export LINGBOT_DIR=/path/to/lingbot-vla-v2

# 1. Setup pinned upstream codebase + patches
DEST=$LINGBOT_DIR bash src/setup_lingbot.sh

# 2. Download base weights & convert clean-only demos
PYTHON=$(conda run -n lingbotvla which python) bash src/prepare_data.sh

# 3. Run two-stage clean-only post-training (22k -> +8k)
conda activate lingbotvla && STAGE=all bash train.sh

# 4. Evaluate across all 50 RoboTwin 2.0 tasks (C2C + C2R)
EVAL_TEST_NUM=80 bash eval.sh
```
