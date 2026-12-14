# From Clean Demos to Cluttered Scenes: Training and Benchmarking a Bimanual VLA on RoboTwin 2.0

<p align="center">
  <strong>Junhao Liu<sup>1*</sup>, Yixia Yu<sup>2*</sup></strong><br>
  <sup>1</sup>Shanghai Jiao Tong University &nbsp;&nbsp; <sup>2</sup>New York University Shanghai &nbsp;&nbsp; (<sup>*</sup>Equal contribution)
</p>

<p align="center">
  <a href="https://alexdrives.github.io/robotwin-clean2clutter/"><img src="https://img.shields.io/badge/Project-Webpage%20(.io)-2563eb.svg" alt="Project Page"></a>
  <a href="docs/paper/main_control_8p_noauthor.pdf"><img src="https://img.shields.io/badge/Paper-PDF%20(8%20pages)-b31b1b.svg" alt="Paper PDF"></a>
  <a href="https://github.com/YixiaJack/lingbot-competiton-fbfyfbf"><img src="https://img.shields.io/badge/Team%20Challenge%20Repo-YixiaJack%2Flingbot--competiton--fbfyfbf-0f766e.svg" alt="Team Challenge Repo"></a>
  <a href="data/nyu_exports/SHA256SUMS.txt"><img src="https://img.shields.io/badge/Data-SHA256%20Verified-059669.svg" alt="SHA256 Verified"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License"></a>
</p>

---

## Overview

How should a 6B vision-language-action (VLA) policy be modeled as a closed-loop dual-arm controller, how well does **clean-only post-training** transfer to cluttered randomized scenes, and how reliably can short prefix evaluations estimate that performance?

Developed around the **RoboTwin 2.0** preliminary round of the **Ant LingBot Embodied VLA Challenge** (team `fbfyfbf`, **6th / 15 finalists** in independent organizer retesting), this repository provides the paper-focused clean-only training/evaluation recipe, SHA-256-verified 8,000-rollout calibration logs, reproducible analysis scripts, LaTeX manuscript, and static project page ([`alexdrives.github.io/robotwin-clean2clutter`](https://alexdrives.github.io/robotwin-clean2clutter/)).

> **Full Team Challenge Engineering Archive:** For the broader competition engineering codebase, NYU/cluster scripts, and 48-hour Cobot Magic real-robot finals logs maintained by co-first author Yixia (Jack) Yu, see **[`YixiaJack/lingbot-competiton-fbfyfbf`](https://github.com/YixiaJack/lingbot-competiton-fbfyfbf)**.

<p align="center">
  <img src="figures/fig0_control_loop.png" width="94%" alt="Closed-loop VLA-to-actuator control architecture">
</p>

### Key Results at a Glance

| Evaluation Setting / Audit | C2C (Clean) | C2R (Randomized) | Notes |
| --- | :---: | :---: | --- |
| **Organizer Independent Retest (`22k+8k`)** | **82.22%** | **57.26%** | **69.74%** mean · **6th / 15 finalists** |
| **Local Calibration (`22k+8k`, 80 ep/task)** | **83.00%** | **58.675%** | 8,000 rollouts across 50 tasks |
| **10-Episode Screening Prefix (`22k+8k`)** | 84.20% | **65.40%** | **+6.73 pp** C2R bias vs. 80-ep baseline |
| **Stage 1 → Stage 2 (`22k → 22k+8k`, scene-locked)** | +0.67 pp | **+7.21 pp** | 49 tasks, 469 pairs · 95% CI `[+3.15, +11.31]` pp |
| **Episode-Index Seed Mismatch (max)** | 44.3% | **47.2%** | Induced by scripted expert retries |

---

## Repository Structure

```text
├── method/            # Clean-only 2-stage training, Fourier/wrist-dropout aug, sampling & eval scripts
├── analysis/          # Reproducible Python audit & publication figure scripts
├── data/nyu_exports/  # 13 SHA-256-verified episode CSVs & training telemetry (.csv.gz)
├── figures/           # Publication-grade PDF/PNG figures + raw augmentation frames
├── paper/             # Authorless LaTeX source (cccconf.cls) & compiled 8-page PDF
└── docs/              # Static GitHub Pages (.io) showcase site
```

---

## Reproducing Audits & Figures Offline

All statistical audits and paper figures (`Fig. 3`–`Fig. 6`) can be reproduced offline in seconds from the SHA-256-verified exports:

```bash
# 1. Verify data integrity (13 files)
(cd data/nyu_exports && sha256sum -c SHA256SUMS.txt)

# 2. Recompute verified tables, seed-locked CIs, and step telemetry
python analysis/analyze_nyu_exports.py

# 3. Regenerate publication figures into figures/
python analysis/generate_figures.py
```

For full training and RoboTwin 2.0 rollout instructions, see [`method/README.md`](method/README.md).

---

## GitHub Pages (`.io`) & Related Repositories

- **Project Website (`.io`)**: [`https://alexdrives.github.io/robotwin-clean2clutter/`](https://alexdrives.github.io/robotwin-clean2clutter/) (deployed from `main` → `/docs`)
- **Team Challenge Repository (`fbfyfbf`)**: [`https://github.com/YixiaJack/lingbot-competiton-fbfyfbf`](https://github.com/YixiaJack/lingbot-competiton-fbfyfbf) — original open-source competition repository led by Yixia (Jack) Yu, covering both the RoboTwin 2.0 preliminary submission and the real-robot finals.
- **Upstream Base & Simulator**: [`Robbyant/lingbot-vla-v2`](https://github.com/Robbyant/lingbot-vla-v2) and [`RoboTwin-Platform/RoboTwin`](https://github.com/RoboTwin-Platform/RoboTwin).

You can also preview the static site locally with:

```bash
python -m http.server 8000 --directory docs
```

---

## Citation

```bibtex
@inproceedings{liu2027cleanrobotwin,
  title     = {From Clean Demos to Cluttered Scenes: Training and Benchmarking a Bimanual {VLA} on {RoboTwin}~2.0},
  author    = {Liu, Junhao and Yu, Yixia},
  booktitle = {Proceedings of the 46th Chinese Control Conference (CCC)},
  year      = {2027},
  note      = {Under review}
}
```
