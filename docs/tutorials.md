# Runnable synthetic tutorials

Install the package from this checkout as described in the [installation guide](getting-started.md), then run the scripts below. They use fixed random seeds and small generated observations; no research data or external downloads are needed.

## R-MSRM: fit and held-out prediction

```sh
python examples/r_quickstart.py
```

The [R example](https://github.com/ljchang/multimodalsrm/blob/main/examples/r_quickstart.py) generates two participants and two training runs with unequal brain/rating clocks. It fits one exact shared latent response per run, uses an Identity reference, and estimates Gaussian lag with width fixed via `estimate=True, fixed={"width": 0.3}`. A new run is used for target-excluded prediction and latent inference. It also calibrates a newcomer from a separate recording with fitted donors, then predicts that participant's independent next run.

The script prints shapes, valid observation counts, fitted response parameters and convergence status. Target observations are present in the synthetic input to demonstrate the API's explicit exclusion rule; they do not inform their predictions. R preprocessing is learned during fitting and reused. Inspect validity masks, especially near response-support boundaries. This is an API example, not a timing/filter recovery experiment or a general convergence guarantee.

## GP-MSRM: MAP and fitted archive replay

```sh
python -m pip install -e '.[bayesian]'
JAX_ENABLE_X64=true JAX_PLATFORM_NAME=cpu python examples/gp_map_quickstart.py
```

The [GP example](https://github.com/ljchang/multimodalsrm/blob/main/examples/gp_map_quickstart.py) creates two native-rate modalities for two participants, fits grouped MAP with a fixed-width/estimated-lag Gaussian response, and conditions a distinct new run with frozen training MAP parameters. It saves the model to a temporary archive, reloads it and checks that predictions and validity masks agree. The archive is removed automatically after the demonstration. Change the destination to a new persistent directory for a real analysis.

The script prints MAP diagnostics. Its conditional Gaussian prediction uncertainty excludes parameter-posterior uncertainty; no MCMC is run. It works in supplied observation units without a learned external standardizer. The Bayesian runtime must enable float64 before fitting. These small examples check usage and replay, not physiological recovery or interval coverage.

## Skin conductance: one response across R and GP

```sh
python examples/scr_quickstart.py
JAX_ENABLE_X64=true python examples/scr_quickstart.py --gp grouped
JAX_ENABLE_X64=true python examples/scr_quickstart.py --gp state_space
```

The [SCR example](https://github.com/ljchang/multimodalsrm/blob/main/examples/scr_quickstart.py) uses `BatemanSCR` in a shared response configuration for R and GP MAP. It checks target-excluded predictions and GP archive replay using synthetic recordings. See the [SCR guide](scr-responses.md) for time-constant bounds, priors, finite-support handling and migration from Bach.

## Frequency-domain response estimation

```sh
python examples/r_frequency_domain.py
JAX_ENABLE_X64=true python examples/gp_frequency_domain.py
```

Both examples request `coupling="blocks"`. The [R example](https://github.com/ljchang/multimodalsrm/blob/main/examples/r_frequency_domain.py) simulates eight participants. A Gaussian response of width 3 s delays the second modality by 2 s. Here are parts of the two summaries.

```text
coupled
slow: coupling test blocks p = 0.0019531, held-out r 0.756 [0.657, 0.855], delay interval [1.375, 2.125] s
  peak delay                1.958 established
  squared-width difference  [8.974] conditional on coupling
  relative width            [2.996] conditional on coupling

uncoupled
slow: coupling test blocks p = 0.71289, held-out r 0.114 [-0.141, 0.369], delay interval unavailable
  peak delay                [-2.273] not established (block test p = 0.71289 exceeds 0.05)
```

The uncoupled recording still gets a lag estimate. Only the first recording supports a delay, so the script uses that recording to fit the model with the estimated responses fixed.

The [GP example](https://github.com/ljchang/multimodalsrm/blob/main/examples/gp_frequency_domain.py) draws a Matérn-3/2 latent for four participants. Here the response leads the reference by 1.5 s. The block interval checks the peak delay. The standard errors come from the Whittle fit.

```text
slow: coupling test blocks p = 0.0019531, held-out r 0.656 [0.487, 0.826], delay interval [-1.625, -0.875] s
  peak delay     -1.460 (SE 0.076) established
  relative width [2.023] conditional on coupling (SE 0.100)
```

Both scripts take seconds. See [how the estimators work](concepts.md#estimating-response-timing-in-the-frequency-domain) and the [settings guide](api-guide.md#estimating-shared-responses-in-the-frequency-domain) for arguments and limits.

## Extending beyond the examples

Consult the [capability matrix](capabilities.md) for full posterior training, response quadrature, a learned shared GP timescale, joint donor updates, posterior participant calibration and joint latent trajectories. These methods need an appropriate sampling budget and per-fit diagnostic assessment; they are deliberately outside the short MAP demonstration. The [migration guide](migration.md) distinguishes fitted archives from source-bound warmup checkpoints and R pickle/joblib artifacts.
