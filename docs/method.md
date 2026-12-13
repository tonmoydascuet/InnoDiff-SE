# Method and mechanism

## Baseline and controlled change

V0 uses sinusoidal 128-dimensional timestep features, 128→512→512 learned projections, and a 512→64 projection in each of 30 dilated residual blocks. V2.7 removes these learned timestep layers. Both variants use a 2→64 waveform input convolution, 30 gated residual/skip blocks, dilations 1–512 repeated three times, normalized skip accumulation and a 64→1 waveform output. Legacy unused parameters are retained in both for registered-count comparability.

## Statistical conditioning

The 50-step schedule is linearly spaced from 0.0001 to 0.035. Define cumulative alpha as $\bar\alpha_t = \prod_{i=0}^t(1-\beta_i)$.

For non-dropout states:

$$P_t=\frac{1-\bar\alpha_t}{\bar\alpha_t}.$$

For training examples whose clean waveform is replaced with Gaussian noise, use the heuristic $P_t=1/\bar\alpha_t+\operatorname{mean}(y^2)$.

For observation $y$, divide into complete, non-overlapping frames of up to 320 samples, compute frame mean square and take their 0.2 quantile. Clamp to a minimum of $10^{-8}$ to form $R$. Both logs are clipped to [-12,12]. The gain in block $l$ is:

$$K_l=0.25\,\sigma(a_l+\operatorname{softplus}(b_l)\log P_t-\operatorname{softplus}(c_l)\log R).$$

Four trainable vectors per block: gain bias $a_l$, diffusion slope $b_l$, observation slope $c_l$ (each initialized to −2) and additive bias $d_l$ (zero). The observation representation $o$ uses the noisy column of the existing two-channel projection with ReLU and no bias. The input to the dilated convolution is:

$$h_l=x_l+K_l\odot(o-x_l)+d_l.$$

The statistics-only control instead computes $h_l=x_l-K_l\odot x_l+d_l$. It retains all four vectors and the original joint waveform projection. This is a **parameter-matched control**, not a trained result in the supplied notebooks. The residual bypass retains the original $x_l$. No additional teacher, checkpoint, or learned observation encoder is used.

## Training and inference

For every example, sample a timestep uniformly and replace the clean signal with independent Gaussian noise with probability 0.5 before the forward corruption. Train against the original clean waveform with mean absolute error. Adam, lr 0.0002, batch size 2, 50,000 optimizer updates. Use validation L1 for checkpoint selection.

Pass 1: corrupt the noisy waveform at index 35, predict clean waveform, clip to [-1,1]. Pass 2: average this estimate and original noisy waveform with equal weights, corrupt at index 15 and predict again. Inference uses the original noisy observation in both calls and no dropout flag. Random Gaussian draws make inference stochastic unless seeded.

## Parameter accounting

| Component | Baseline | V2.7 |
|---|---:|---:|
| Conditioning | 1,313,664 | 7,680 |
| All other registered layers | 995,268 | 995,268 |
| Total | 2,308,932 | 1,002,948 |

This is a reliability-inspired operator, not a derivation of an optimal Bayesian/Kalman estimator. The observation noise proxy and dropout proxy require empirical validation.

The conditioning ratio is **171.05×** (99.41538% reduction); overall registered parameter reduction is **56.56225%** (2.30215× ratio). Run `python scripts/audit_parameters.py` to verify. See [research audit](research-audit.md) for detailed evidence and diagnostic limits.
