# Research audit — DOSE V2.7

## Evidence and scope

This audit uses the two supplied executed notebooks, `dose-experiments.ipynb` (baseline) and `dose-v2-7-innovation-guided-feature-modulation.ipynb` (innovation). In this repository they are named `notebooks/baseline.ipynb` and `notebooks/innovation.ipynb`. Embedded corpus audio was omitted for redistribution. Counts were independently checked by constructing the packaged models. Numerical quality results are recorded notebook outputs, not a new GPU reproduction. The statistical-only control has code and a configuration but no recorded benchmark.

## 1. What was compressed?

| Component | V0 | V2.7 |
|---|---:|---:|
| 128→512 linear layer | 66,048 | 0 |
| 512→512 linear layer | 262,656 | 0 |
| 30 × 512→64 dense projections | 984,960 | 0 |
| Gain bias vectors | 0 | 1,920 |
| Diffusion slope vectors | 0 | 1,920 |
| Observation slope vectors | 0 | 1,920 |
| Additive feature bias vectors | 0 | 1,920 |
| **Conditioning total** | **1,313,664** | **7,680** |
| Other registered parameters | 995,268 | 995,268 |
| **All registered parameters** | **2,308,932** | **1,002,948** |

Conditioning ratio = 171.05; conditioning reduction = 99.41538%; whole-model ratio = 2.30215; whole-model reduction = 56.56225%. Exactly 1,305,984 parameters are removed. Both variants retain 131 unused legacy parameters (the 1→64 input projection and 2→1 compression projection); excluding these yields 2,308,801 and 1,002,817 forward-used parameters, respectively. These counts exclude non-trainable buffers. The shared observation projection reuses an existing weight column. No new projection parameters are counted for this reuse. The conditioning count includes the additive feature biases, making the comparison conservative and consistent.

For L blocks and C channels, baseline conditioning count is (128+1)×512+(512+1)×512+L×(512+1)×C; proposed count is 4LC. At L=30 and C=64, the ratio is 171.05. This is a parameter count ratio, not a FLOP ratio, speedup, or total memory ratio. FP32 registered weight storage alone would be about 9.236 MB versus 4.012 MB (decimal); checkpoint size, activations, optimizer states and end-to-end latency are distinct.

## 2. What the mechanism really does

The baseline adds a projected timestep embedding before each dilated convolution. V2.7 replaces it with a bounded reliability-inspired feature mixture. The gain depends on the analytic diffusion corruption ratio and an utterance-level low-energy noise proxy. Each residual block has channel-wise coefficients; its gain is constant over time within a given utterance and timestep. The same projected observation feature is reused across blocks. The residual bypass is not replaced. The operation is inspired by an innovation correction but is not a derived Kalman filter: P and R are proxies, the latent features are not calibrated physical measurements, and no covariance recursion exists.

The gain is strictly between 0 and 0.25 (except numerical saturation). Since the slopes use softplus, gain is nondecreasing with log P and nonincreasing with log R by construction, apart from clipping. Observed monotonicity verifies the intended behavior, not independent discovery of a physical law. The clean reference is used only for diagnostic SNR and scoring, never to calculate the inference gain. R can confuse low-energy speech or silence with actual noise. The dropout P expression is heuristic. Baseline does not receive an explicit dropout flag; V2.7 does during training. Thus the comparison changes both the conditioning representation and how dropout state is communicated. Isolating innovation injection requires the parameter-matched control and, ideally, an additional matched no-dropout-flag run.

## 3. Experimental protocol

Both runs: VoiceBank–DEMAND, 5,000 train and 1,000 validation utterance pairs sampled from training files, all 824 test pairs, 16 kHz mono, 2-second synchronized train crop/right pad, center validation crop, full utterance evaluation, Adam with learning rate 0.0002, batch size 2, 50,000 updates, seed 42, validation every 500 updates, clean-waveform L1, dropout rate 0.5, two calls at indices 35 and 15. Both select the best validation checkpoint. A common seed/configuration does not guarantee identical random draws after model construction; controlled paired seeds and independent repeat training are required for uncertainty estimates. Validation split is utterance-based, not speaker-disjoint. This is not the full original paper protocol. All reported six metric means cover 824 valid pairs per notebook summary.

## 4. Quality results

| Metric | Noisy | V0 | V2.7 | Delta vs V0 |
|---|---:|---:|---:|---:|
| SSNR (dB) | 1.6794 | 9.2869 | 9.2938 | +0.0069 |
| PESQ | 1.9720 | 2.3450 | 2.3605 | +0.0155 |
| CSIG | 3.3453 | 3.5432 | 3.5321 | −0.0111 |
| CBAK | 2.4431 | 3.1557 | 3.1575 | +0.0018 |
| COVL | 2.6319 | 2.9358 | 2.9359 | +0.0001 |
| STOI | 0.9211 | 0.9230 | 0.9202 | −0.0028 |
| Best validation L1 (lower is better) | — | 0.00925 | 0.00916 | −0.00009 |

PESQ improves by 0.0155 (approximately 0.661% of the baseline score; absolute difference is more meaningful). COVL and CBAK remain nearly unchanged. CSIG decreases. STOI decreases relative to both baseline and noisy input. The SSNR difference between enhancers is tiny. Best validation L1 is about 0.973% lower, but waveform L1 does not determine intelligibility. This supports a preliminary parameter–quality trade-off, not a statistically demonstrated quality improvement. Composite metrics are estimates, not human listening scores. Deltas computed from rounded means may differ slightly from averaged raw deltas.

V2.7 SI-SDR (means, dB): noisy 8.44616; first pass 18.58734; second pass 18.39457. Gains over noisy: +10.14118 and +9.94841 dB. Pass 2 reduces mean SI-SDR by 0.19277 dB. Baseline SI-SDR not recorded. The two-pass sampler is inherited, so no novel sampler or superiority of pass 2 is demonstrated.

## 5. Figure-by-figure interpretation

All original plots are retained under `results/innovation/figures/`. The observations below are visual readings, not reconstructed underlying arrays; raw diagnostic CSVs were not uploaded.

| Figure | Evidence and interpretation | Caveat |
|---|---|---|
| `parameter_comparison.png` | Conditioning dominates V0; almost disappears in V2.7; backbone count stays fixed. | Count is not measured latency. |
| `training_curves.png` | Train and validation waveform L1 fall quickly, then level off. | One seed, no independent uncertainty. |
| `metric_comparison.png` | Clear noise-to-enhanced gains in SSNR, PESQ and composite scores. | STOI slightly decreases; plot alone does not compare to V0. |
| `waveforms_spectrograms.png` | One utterance shows reduced background energy and visible speech structure. | One qualitative example, no general guarantee or proof of phase accuracy. |
| `gain_heatmap_clean_diffused.png` | Gains rise with diffusion index and vary across residual blocks. | Monotonicity is designed into the gain; not proof of optimality. |
| `gain_heatmap_noisy_prior.png` | Similar patterns to clean-diffused input. | Expected: both use same P, R and dropout flag for each utterance/index; gain does not directly use current hidden state or diffused waveform. |
| `gain_heatmap_dropout.png` | Gain appears comparatively elevated and fairly stable across indices. | Training-dropout heuristic; no claim about exact posterior variance. |
| `relative_correction.png` | Non-dropout RMS correction ratio rises approximately 0.027 to 0.067; dropout approximately 0.065 to 0.070. | Ratios are visual approximations from 16 validation utterances, not exact extracted numbers. Small RMS correction does not imply negligible downstream effect. |
| `gain_vs_snr.png` | Higher reference SNR groups have higher mean gain in these examples. | Reference SNR is for analysis only; R is a low-frame-energy proxy. Group counts unavailable, cannot generalize. |
| `condition_utility.png` | Reversing the noisy waveform increases clean-target L1 on diagnostic cases; difference rises with t for non-dropout. | Both original input and explicit correction use observation; reversal is an artificial mismatch. Does not isolate innovation or prove causal benefit over V0. |
| `stage_metrics.png` | Most noise reduction achieved at pass 1; second stage offers metric-dependent changes. | Exact intermediate objective means are not available except SI-SDR; don't invent values from bars. |

Diagnostics used first 16 validation pairs at 10 indices and three modes (clean-diffused, noisy prior, dropout). The wrong condition is time-reversed noisy audio; the artificial noise draw is held fixed for the correct/wrong comparison. These are mechanism checks, not a substitute for held-out paired evaluation. `relative_correction` is RMS of K(o−x) divided by hidden RMS; it excludes additive bias. The dropout diagnostic uses pure Gaussian input and is not a complete simulation of the training data-generation distribution across all random variables.

## 6. Priority experiments before a paper claim

1. **Parameter-matched statistics-only**: independent training with same configuration and no explicit observation injection. Report paired outcomes vs innovation and baseline. This separates architectural shrinkage from the innovation term. Note that statistics-only still uses original noisy waveform through joint input projection and R.
2. **Dropout-state control**: match flag exposure across proposed variants; consider removing the explicit flag from V2.7 or adding equivalent information to baseline and document counts. Keep all other settings fixed.
3. **Multi-seed repeat**: at least 3 independent training seeds; report mean/std and paired utterance-level uncertainty (speaker-cluster resampling if possible). Fix or repeat inference noise seeds. Avoid selecting based on test.
4. **Noise-proxy and gain sensitivity**: vary quantile/frame size, cap and initialization on validation only; report SNR bins, noise types, continuous speech and nonstationary noise cases.
5. **Pass 1 vs pass 2**: report all quality metrics and real-time factor for both variants; choose any new sampler on validation before final test.
6. **Deployment cost**: measure wall-clock latency/real-time factor, peak memory and FLOPs/MACs on the same hardware, precision and durations. Include quantile/reuse overhead. Report warmup and distribution, not parameter-count-as-speedup.
7. **Comparability and novelty**: reproduce the original full DOSE protocol where feasible and investigate related statistical conditioning, feature modulation, diffusion compression and observation-guided estimation literature before making originality or SOTA claims.

## 7. Safe release statement

> In a matched-budget, single-seed VoiceBank–DEMAND experiment, V2.7 replaces dense diffusion conditioning with 7,680 channel-wise parameters, yielding 171.05× conditioning compression and 56.56% fewer registered parameters overall. The model records PESQ 2.3605 versus 2.3450 for the reproduced baseline, while STOI declines from 0.9230 to 0.9202. The contribution of explicit innovation injection remains to be established through parameter-matched ablations.

Do not claim 171× whole-model compression, speedup, no loss in intelligibility, statistical significance, optimal Bayesian estimation, or superiority to the published DOSE paper.
