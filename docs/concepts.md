# How the models work

For concrete settings, see the [API choice guide](api-guide.md). For worked visual explanations, see [temporal kernels](temporal-kernels.md) and [model mathematics](model-mathematics.md).

## One shared response, several observation streams

Suppose several people observe the same movie. Brain measurements and behavioral ratings can reflect a shared time-varying signal while having different numbers of features, sampling rates, delays, and noise.

MultimodalSRM represents that signal using `K` latent factors. For each run, the default model shares exactly the same latent response across participants. Individual participant–modality mappings translate those factors into the measured feature space.

The observation model can be read schematically as:

```text
shared latent response for a run
    → modality response filter (smoothing and delay)
    → participant–modality feature mapping
    → predicted observations at the stream's native timestamps
```

Noise and the model's preprocessing or offset terms account for the remaining observation structure. This is a schematic description; the two model families use different objectives and uncertainty assumptions.

`n_factors=K` selects the number of latent factors. It is an analysis choice, not an automatically inferred number of underlying biological processes. Factor coordinates also need conventions: rotations or sign changes can describe equivalent representations.

## R-MSRM: regularized estimation

`MultimodalSRM` represents the latent response on a grid with spacing `latent_dt`. It estimates latent values, participant–modality mappings, and any free response parameters through regularized optimization.

`latent_timescale` says how smooth you expect the latent response to be, in the units of your timestamps (normally seconds). It penalizes fast changes. On a fine grid, a fluctuation with period `2π × latent_timescale` costs about twice as much as a constant of the same root mean square. The [exact multiplier](temporal-kernels.md) depends on grid spacing. Raise it for a smoother latent; lower it to follow faster changes. It plays the role that `length_scale` plays in GP-MSRM. It is a preference rather than a hard limit, so strong, clean data can still show faster structure. This penalty is also what ties neighbouring grid values together, so values between observations are interpolated rather than left at zero. Because the best value depends on noise and on how fast the signal really changes, compare a few values by held-out prediction.

The regularization controls the fitted representation. Multiple initializations can explore different optimization outcomes, but a low objective alone does not establish convergence or correct response-filter recovery. Inspect `converged_` and the fitted diagnostics.

Training alternates between latent values, mappings and response parameters. `converged_` requires a small objective decrement, a successful response optimizer and a settled response: no free response parameter moved by more than `kernel_tol` in the last iteration. The last condition matters because a response width or lag can keep moving by a small, steady step while each objective decrement already looks negligible. Fits with free response parameters can therefore need more iterations than `max_iter=100`; raise it if `converged_` is false, and read `restart_diagnostics_` for the per-iteration `kernel_step`. A parameter resting at one of its bounds counts as settled, so `converged_` can be true while the objective still falls outside the bounds: `fit` warns when that happens, and `optimization_diagnostics_["response_bounds"]` lists the parameters, their gradients and whether the objective decreases beyond each bound. Such a value was chosen by the bound, not by the data.

Once trained, the model can infer latent responses and predict excluded targets on new runs using learned mappings and response parameters. Separate calibration data can estimate a new participant's mapping. R-MSRM does not provide Bayesian posterior uncertainty.

Start with the [R tutorial](tutorials.md#r-msrm-fit-and-held-out-prediction).

## GP-MSRM: a continuous latent process

`BayesianMultimodalSRM` places a Gaussian-process prior on the shared latent response. Its `length_scale` controls the timescale of latent variation; it is distinct from a modality's response-filter width.

Observation covariances follow from the GP prior, response filters, feature mappings, and noise. The latent GP is marginalized when fitting the supported MAP and posterior parameter targets. Latent responses can then be inferred conditionally on observations and fitted or sampled parameters.

**MAP estimation** finds a parameter setting with high posterior density. Frozen conditioning holds those training parameters fixed when incorporating observations from a new run. Its predictive uncertainty is conditional on that MAP estimate and does not include parameter-posterior uncertainty.

**Posterior sampling** retains parameter draws for supported targets. Those draws can propagate parameter uncertainty into predictions and joint latent trajectories. Sampling needs its own convergence and diagnostic checks; it is not implied by using the Bayesian class or obtaining prediction intervals.

`linear_algebra` chooses the computational backend separately from MAP versus sampling. Dense and grouped algebra support the documented posterior workflows. State-space computation is an opt-in MAP backend with response-specific approximation constraints. Consult the [support matrix](capabilities.md) for exact combinations.

Start with the [GP MAP tutorial](tutorials.md#gp-msrm-map-and-fitted-archive-replay).

## Response filters and timing

An Identity response uses the latent signal directly. A Gaussian response can smooth and delay it. Other supported parametric families represent different response shapes. Parameters can be fixed or estimated subject to explicit bounds and supported pooling rules.

For fMRI, [`Response.hrf()`](api-guide.md#fitting-a-haemodynamic-response) shifts the onset and stretches both lobes of a double gamma together. A later peak can come from a later onset or a longer time scale. Compare peak times relative to the reference and check coupling before interpreting them. The block test cannot certify an asymmetric peak from its band-limited lag.

For example, fixing a Gaussian width while estimating lag asks a different question from estimating both. A broad latent GP timescale and a broad response filter can both smooth observations, making their separate interpretation difficult. A chosen reference or factor anchor supplies a coordinate convention; it does not establish physiological timing.

Only the *differences* between modality delays are estimated: delaying every response by the same amount is the same model with the latent shifted in time. You therefore do not need to fix one modality's lag. What you do need is a sensible starting point, because a lag that starts far from the true relative delay can settle in a wrong optimum without any warning. `scan_lags` estimates relative delays directly from the observations before fitting, `MultimodalSRM(lag_init="scan")` uses it automatically, and `timing_report()` on either model states fitted peak delays relative to a reference modality, by default the first one. The reference only sets which modality is shown at zero. See [response timing](api-guide.md#response-timing-lags-and-what-is-identified).

Learned FIR responses are deferred. The presence of an internal kernel type does not imply it supports every inference method.

## Estimating response timing in the frequency domain

Fitting a model is not the only way to estimate a response. Two functions estimate **shared response timing** directly from how the modalities' signals relate across frequencies, and both report whether there is any timing relation to estimate.

The idea is the same in both. A response delays and smooths the latent signal. A delay shifts every frequency's phase by an amount that grows with frequency, and smoothing attenuates high frequencies more than low ones. So one modality's response *relative to another* can be read from how the phase and amplitude of their shared signal differ from one frequency to the next.

| | `estimate_responses` | `whittle_estimate` |
| --- | --- | --- |
| Model | R-MSRM | GP-MSRM (`multimodalsrm.bayesian`) |
| Why use it | In the alternating fit, stronger regularisation can increase or decrease the squared-width difference. Spectral estimation profiles out the latent power at each frequency. Regularisation still affects the cross-fitted loadings | The exact GP likelihood factorizes a run's whole covariance, which limits it to small problems. This likelihood is written one frequency at a time and its cost grows linearly with the number of samples |
| What it returns | Kernels and, relative to a fixed reference, peak delay, squared-width difference and relative width with status and optional participant jackknife standard errors | Each estimated modality's peak delay and width relative to a reference, with standard errors and a status |
| How to use the result | Inspect `result.summary()` and fit with `result.fixed_responses(responses)` | Report the timing, reconstruct the latent time courses with `WhittleEstimator.infer_latent`, or continue to the exact MAP with `WhittleEstimator.exact_map` |

**Only relative timing is identified.** Both need a reference modality and report the others relative to it. With Gaussian responses the data determine the lag difference and the difference of squared widths, not each width separately.

**Check the evidence before interpreting a delay.** People can agree within each modality even if the two modalities have unrelated signals. A model will still find a best-fitting lag. Request `coupling="blocks"` in either estimator to [test the relation across different people](api-guide.md#checking-coupling-across-participants). Each estimated modality is compared with the reference using the original observations.

Different people can also move or change their breathing at the same point in a recording. A shared artefact can pass the test and bias the estimated delay. Check for [shared nuisance signals](api-guide.md#checking-for-a-shared-nuisance) before attributing the alignment to a particular physiological process.

Read `result.peak_delay[m].status`. For Gaussian or identity responses, an established delay requires a settled search, response parameters clear of their bounds and a block test with `p <= 0.05`. The fitted delay must fall in the diagnostic's delay interval, and held-out alignment and agreement within both modalities must each have a positive lower interval limit. Zero can be a well-supported delay. The test cannot establish smoothing, so widths remain conditional. For an asymmetric filter the block lag can differ from the time of its peak. A status of `"timing compatible"` means that passing a smooth common signal through both fitted responses predicts a block alignment inside the observed interval. It leaves the peak unestablished. Choose one lag window per pair in advance. The estimators centre it using the response families, with a 5 s contribution from each double gamma, target minus reference.

With no test requested, a settled interior estimate is untested. The legacy `surrogates=N` test can give small p-values when the signals merely get louder together. See the [comparison on synthetic recordings](api-guide.md#evidence-for-a-fitted-delay).

Both are validated on simulations only, and both require responses shared across participants. Neither is the GP `linear_algebra="spectral"` backend, which is a finite-basis approximation of the same exact likelihood. The [settings guide](api-guide.md#estimating-shared-responses-in-the-frequency-domain) lists arguments, measured accuracy and limits; the [mathematics](model-mathematics.md#frequency-domain-estimation-of-responses) gives the likelihoods; the [tutorials](tutorials.md#frequency-domain-response-estimation) run both on synthetic data.

## Evaluate the claim you want to make

Held-out prediction asks whether available observations predict excluded targets. Response recovery asks whether fitted filter parameters match a known generating mechanism. Convergence asks whether numerical optimization or sampling adequately explored the intended target. These require different evidence.

Use protected training/test splits, explicit target exclusion, appropriate fit diagnostics, and matched synthetic controls where recovery matters. The [capabilities guide](capabilities.md) describes interpretation boundaries for each workflow.
