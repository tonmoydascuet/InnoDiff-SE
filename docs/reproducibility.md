# Reproducibility and evidence

## Recorded runs

The notebook introduction of the baseline mentions 20,000 updates and 100 validation pairs; the **executed configuration and outputs** instead show 50,000 updates and 1,000 validation pairs. We use executed values. Both runs use 5,000 training pairs, 824 test pairs, 2-second crops, 16 kHz audio, FP32, Adam, seed 42 and validation every 500 updates. Validation is randomly held out at utterance level. Test uses full utterances. The baseline notebook is a reduced-budget reproduction, not the published DOSE result.

The archived metric summaries and training histories are reconstructed directly from the displayed outputs (rounded to four and five decimal places respectively). Figures are extracted PNGs, not simulated. V2.7 logs contain stage SI-SDR means only; no baseline SI-SDR is reported. The original per-file scores, diagnostics CSVs, environment lockfile, checkpoints and training corpus were not supplied.

## Packaging changes

- Extracted model and metric code from notebooks into an importable package; added configurable paths, CLI, split manifest, checkpoint config and tests.
- Moved global gain settings to constructor/config arguments; preserved model state-dict names and the default mathematical computation. The model counts were tested locally.
- Evaluation CLI reports pass 1 and SI-SDR for both variants, which extends the baseline notebook's output schema; recorded baseline values were not retroactively filled in.
- Original notebook code and execution settings retained; removed embedded audio and stale progress widgets from outputs. Audio examples can be regenerated locally.
- No exact GPU bitwise determinism promised; environment and GPU kernels can change outputs. The supplied notebook package versions are pinned for audio libraries; other versions are ranges.

## Before making stronger claims

1. Train the statistics-only control independently on the same split, then compare V2.7 against it to isolate observation injection.
2. Repeat all variants across several seeds, publish paired test scores and uncertainty estimates, and evaluate speaker-disjoint validation.
3. Compare first and second passes and evaluate input SNR strata. Test on unseen noise conditions and longer audio.
4. Profile parameter storage, peak memory, MACs, real-time factor and latency on identical hardware and audio lengths. Parameter count alone does not prove runtime savings.
5. Verify metric implementation against a trusted reference; archive exact software and hardware details. Record failure counts and test-pair intersections.

## Validation scope

CPU tests check exact model counts, finite forward/backward paths, nonzero gradients in the four modulation vectors, variable-length inference and deterministic split behavior. They are not a replacement for a full training/evaluation run. PESQ was unavailable in the packaging environment, so end-to-end metric execution was not verified locally.
