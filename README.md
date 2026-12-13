<div align="center">

# DOSE-Innovation-SE
### Innovation-guided feature modulation for compact diffusion speech enhancement

**171.05× conditioning compression · 56.56% fewer model parameters**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Benchmark-VoiceBank--DEMAND-187D83)
![Status](https://img.shields.io/badge/Status-Experimental-64748B)

**Research project · DOSE · Tonmoy Das**

[Parameter audit](#parameter-audit) · [Method](#method) · [Results](#recorded-results) · [Installation](#installation) · [Reproduce](#reproduce) · [Limitations](#limitations)

</div>

---

## Overview

Can a diffusion-based speech enhancer replace its dense timestep-conditioning network with a compact, statistically informed feature operator? This project explores that question using the DOSE (NeurIPS 2023) architecture as a controlled baseline. Proposed replaces the learned timestep embedding and per-block dense projections with analytical corruption/noise statistics and a channel-wise, reliability-inspired observation correction. The original waveform backbone, diffusion dropout, clean-waveform L1 objective and two-pass sampler are retained.

| Conditioning compression | Conditioning reduction | Full-model reduction | Test utterances |
| :---: | :---: | :---: | :---: |
| **171.05×** | **99.415%** | **56.56%** | 824 |

The supplied notebooks record a modest PESQ increase (2.3450 → 2.3605) and a decrease in STOI (0.9230 → 0.9202). This is a parameter-efficiency experiment, not a claim of universal quality improvement or state-of-the-art performance.

## Parameter audit

| Component | Reproduced V0 | Proposed |
|---|---:|---:|
| Timestep embedding, 128→512 | 66,048 | 0 |
| Timestep embedding, 512→512 | 262,656 | 0 |
| Per-block dense timestep projections (30 × 512→64) | 984,960 | 0 |
| Four channel-wise vectors (30 × 4 × 64) | 0 | 7,680 |
| **Conditioning** | **1,313,664** | **7,680** |
| Other registered layers | 995,268 | 995,268 |
| **Whole model** | **2,308,932** | **1,002,948** |

**171.05× applies to conditioning only.** The full model contains 2.302× fewer parameters (56.56% reduction). Both counts include 131 unused legacy parameters for comparability. No speedup or latency reduction has been measured. The `results/parameter_audit.csv` is generated from actual model definitions rather than manually entered totals.

<p align="center"><img src="assets/conditioning_audit.png" alt="Conditioning compression and whole-model registered parameter accounting" width="90%"></p>

```bash
# No dataset or checkpoint needed; run after installing the package
python scripts/audit_parameters.py
```

## Method

```mermaid
flowchart TD
    A[Noisy observation y] --> C[Joint 2-channel projection]
    B[Diffused waveform z_t] --> C
    A --> R[Low-frame-energy proxy R]
    T[Timestep and dropout state] --> P[Corruption proxy P]
    P --> G[Channel-wise bounded gain K]
    R --> G
    A --> O[Shared observation projection]
    C --> M[30 residual blocks]
    G --> M
    O --> M
    M --> S[Normalized skip sum and output projection]
    S --> E[Clean waveform estimate]
```

For each residual block, the model constructs a corruption proxy `P = (1 - alpha_bar) / alpha_bar` for non-dropout states and uses a finite heuristic under dropout. The observation proxy `R` is the 20th percentile of non-overlapping short-frame powers. Four trainable channel vectors control the feature gain and bias. Gain is channel-wise and constant across time for a given utterance and timestep; it is not a sample-wise Kalman gain. See [method details](docs/method.md) for equations, exact variants and sampler.

| Variant | Conditioning | Parameters | Recorded training |
|---|---|---:|---|
| Baseline (V0) | Sinusoidal embedding + dense per-block projection | 2,308,932 | Yes |
| Statistics-only | Gain-based attenuation + bias, no explicit observation injection | 1,002,948 | No |
| Proposed | Gain-based observation correction + bias | 1,002,948 | Yes |

## Recorded results

Both notebook runs used 50,000 optimizer updates, 5,000 training pairs, 1,000 validation pairs, batch size 2, seed 42 and all 824 held-out test utterances. These are the **actual recorded notebook results**, not newly trained models or published DOSE benchmark numbers. Bold denotes the better enhanced mean among the two variants.

| Metric ↑ | Noisy | Baseline |Proposed | Proposed − baseline |
|---|---:|---:|---:|---:|
| SSNR (dB) | 1.6794 | 9.2869 | **9.2938** | +0.0069 |
| PESQ | 1.9720 | 2.3450 | **2.3605** | +0.0155 |
| CSIG | 3.3453 | **3.5432** | 3.5321 | −0.0111 |
| CBAK | 2.4431 | 3.1557 | **3.1575** | +0.0018 |
| COVL | 2.6319 | 2.9358 | **2.9359** | +0.0001 |
| STOI | 0.9211 | **0.9230** | 0.9202 | −0.0028 |
| Best validation L1 ↓ | — | 0.00925 | **0.00916** | −0.00009 |

Proposed SI-SDR (dB): noisy **8.4462**, pass 1 **18.5873**, pass 2 **18.3946**. Baseline SI-SDR was not recorded in the supplied output; pass 2 did not improve this proposed mean. Differences in the table are computed from rounded notebook means.

<p align="center"><img src="assets/recorded_comparison.png" alt="Recorded model sizes, validation curves and metric differences" width="100%"></p>

<details>
<summary><b>Waveforms and spectrograms (notebook output)</b></summary>

<img src="results/innovation/figures/waveforms_spectrograms.png" alt="Clean, noisy and enhanced waveform and spectrogram example" width="100%">
</details>

<details>
<summary><b>Feature gain diagnostics and sampler behavior</b></summary>

| Gain under noisy prior | Counterfactual condition utility |
|---|---|
| ![](results/innovation/figures/gain_heatmap_noisy_prior.png) | ![](results/innovation/figures/condition_utility.png) |
| Relative correction magnitude | Two-pass metrics |
| ![](results/innovation/figures/relative_correction.png) | ![](results/innovation/figures/stage_metrics.png) |

Additional original plots are in `results/innovation/figures/`. These mechanism diagnostics use validation data (stage metrics use test data); they do not establish causal or theoretical optimality.
</details>

## Diagnostic interpretation

| Observation | Interpretation |
|---|---|
| Increasing gain with corruption index | Consistent with the designed monotonic parameterization, not independent proof of optimality. |
| Similar clean-diffused and noisy-prior gains | Expected because these modes share the same gain inputs. |
| Higher gain in higher-SNR diagnostic groups | Consistent with reliability weighting in the observed sample, not a population-level conclusion. |
| Higher L1 under reversed noisy condition | The model uses the observation, but this test cannot isolate the innovation term. |
| Second-pass SI-SDR is 0.193 dB lower than first pass | Additional inference is not always beneficial. |

The detailed [research audit](docs/research-audit.md) interprets all 11 diagnostic/experimental figures, derives the parameter counts, distinguishes recorded evidence from new verification, and lists the necessary next experiments.

## Installation

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install the appropriate CUDA-enabled torch build for your system if needed:
# https://pytorch.org/get-started/locally/
pip install -e ".[dev]"
pytest -q
```

PESQ may require a C compiler and Python development headers. A GPU is recommended for training and full-utterance inference; CPU smoke tests do not require the corpus. Use Python 3.10 or newer. See [dataset setup](data/README.md) for the four paired audio folders.

## Reproduce

Run from the repository root after installation. Use distinct output folders for each experiment. Checkpoints are generated by training, not distributed with this archive.

```bash
# Verify registered parameter counts without data
dose-se count --config configs/baseline.json
dose-se count --config configs/innovation.json
python scripts/audit_parameters.py

# Train independently from scratch
dose-se train --config configs/baseline.json --data-root data --out runs/baseline
dose-se train --config configs/innovation.json --data-root data --out runs/innovation

# Evaluate best validation checkpoint on the test set
dose-se evaluate --config runs/baseline/config.json --data-root data --checkpoint runs/baseline/best_model.pt --out runs/baseline/eval
dose-se evaluate --config runs/innovation/config.json --data-root data --checkpoint runs/innovation/best_model.pt --out runs/innovation/eval

# Enhance your own WAV (resampled to mono 16 kHz)
dose-se enhance --config runs/innovation/config.json --checkpoint runs/innovation/best_model.pt --input path/to/noisy.wav --out runs/demo/enhanced.wav
```

To run the missing parameter-matched ablation:

```bash
dose-se train --config configs/statistics_only.json --data-root data --out runs/statistics_only
dose-se evaluate --config runs/statistics_only/config.json --data-root data --checkpoint runs/statistics_only/best_model.pt --out runs/statistics_only/eval
```

The [original Kaggle notebooks](notebooks/) remain available with recorded textual/plot outputs and executable cells (embedded corpus audio removed). Their paths and dependencies are Kaggle-specific. Use the packaged CLI for local runs. Both original notebooks include visualization code; Proposed also includes validation diagnostics. To generate the combined README figure again, run `python scripts/plot_recorded_results.py`.

## Repository layout

```text
DOSE-Innovation-SE/
├── README.md                  # Research overview, results, quick start
├── src/dose_se/               # Importable Python package
│   ├── models/                # Baseline + innovation/statistics-only
│   ├── config.py              # Experiment settings and seed
│   ├── data.py                # Paired dataset and preprocessing
│   ├── diffusion.py           # Dropout, waveform loss, two-pass inference
│   ├── train.py               # Training and best checkpoint selection
│   ├── evaluate.py            # Test scores, SI-SDR, generated WAVs
│   ├── metrics.py             # Original notebook metrics
│   └── cli.py                 # Train, evaluate, enhance, count
├── configs/                   # Three matched experiment configurations
├── notebooks/                 # Source experiment notebooks
├── results/                   # Extracted logs, tables and figures
├── assets/                    # README summary and parameter audit figures
├── scripts/                   # Result plotting and exact parameter audit
├── tests/                     # CPU model and split tests
├── docs/                      # Method, research audit, reproducibility, release guide
├── data/README.md              # Dataset acquisition instructions
├── .github/workflows/         # CPU smoke-test workflow
├── LICENSES/                  # Preserved Apache license text
├── NOTICE.md                  # Attribution and release restrictions
├── CITATION.cff                # Citation metadata (review authorship)
└── pyproject.toml             # Installable package metadata
```

## Limitations

- Proposed receives an explicit dropout flag in training while V0 does not; the observed differences cannot be attributed uniquely to innovation injection.
- Single recorded seed; no confidence intervals, significance testing or parameter-matched ablation results yet.
- Random utterance validation split is not speaker-disjoint. Training budget is smaller than the original DOSE paper protocol.
- Low-frame-energy power can misestimate noise during continuous speech. The gain is **not** an exact Kalman gain, posterior estimator or total inference error variance.
- Observation features are shared across residual blocks and not necessarily calibrated to deeper hidden representations.
- Registered parameter reduction does not establish proportional speed, FLOP, memory or latency improvements; unused legacy layers remain in both models for count comparability.
- No checkpoint, raw score CSV or dataset was provided. Only notebook-recorded figures, rounded metrics and logs are included. Full GPU training/evaluation has not been rerun for this packaging refactor.

## Verification status

The package passed 9 local CPU tests, covering counts, the 171.05× ratio, the unchanged backbone, both modulation variants, gain bounds/monotonicity, forward/backward propagation, variable-length inference, and deterministic dataset splits. Full GPU reproduction, significance testing, latency measurement and the trained statistical-only ablation remain pending. See [research audit](docs/research-audit.md) for precise limitations.

## Attribution and citation

This is an independent experimental extension of [DOSE](https://github.com/ICDM-UESTC/DOSE), not an official DOSE release. Cite the original work: Wenxin Tai, Yue Lei, Fan Zhou, Goce Trajcevski, and Ting Zhong, [*DOSE: Diffusion Dropout with Adaptive Prior for Speech Enhancement*](https://proceedings.neurips.cc/paper_files/paper/2023/hash/7e966a12c2d6307adb8809aaa9acf057-Abstract-Conference.html), NeurIPS 2023.

Project contact: Tonmoy Das. Review contributor attribution and [NOTICE.md](NOTICE.md) before publication. The included Apache 2.0 text applies to identified inherited LMNT/DiffWave code; this archive does not assert a blanket license for all upstream or new code. Start with a private repository until redistribution rights are confirmed.
