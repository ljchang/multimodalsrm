# API: choose a model and its settings

Start here when you know what you want to estimate but are unsure which arguments to use. The linked reference pages list every public export, constructor default, and public method defined on those classes. These pages follow the checked-out source; the installed release may have fewer options.

!!! info "Changes in 0.3.0"
    This reference follows the checked-out source. Release 0.3.0 changes several defaults: `BayesianMultimodalSRM` fits a MAP estimate unless `inference="posterior"` is given, `Response` pooling is `"shared"`, edge observations are scored, and R-MSRM latent smoothness is set by `latent_timescale`. The [changelog](changelog.md) lists every change and how to keep the earlier behaviour.

## The choices at a glance

| Question | Setting | Meaning |
| --- | --- | --- |
| How is the common response represented? | `MultimodalSRM` or `BayesianMultimodalSRM` | A regularized latent grid, or a continuous latent GP |
| How many common factors? | `n_factors=K` | Dimension of the shared response, not an inferred count of biological processes |
| What makes the latent response smooth? | R: `latent_timescale`; GP: `length_scale` | The correlation time of a derivative penalty, or the Matérn-3/2 prior timescale |
| How does a modality respond to that signal? | `responses={name: Response(...)}` | Identity, Gaussian, Gamma, DoubleGamma, DilatedDoubleGamma, BatemanSCR, or a fixed sampled curve where supported |
| Which response parameters are learned? | `estimate`, `fixed`, `bounds` | Learn unfixed parameters within their bounds, or fix the entire response |
| Who shares a response filter? | `Response.pooling` | Shared across people by default. R-MSRM can also estimate participant responses, partially pooled toward the group or separate; that needs enough data per participant to determine each response. GP requires `"shared"` |
| Who shares the latent trajectory? | R: `latent_pooling` | Default `"shared"` is exact equality; extensions change the model |
| Do I want GP MAP or posterior sampling? | `inference="map"` / `"posterior"` | Point parameter estimate or parameter draws; **default is `"map"`** |
| Which GP computation? | `linear_algebra` | Dense, grouped, state-space, or spectral; separate from inference |
| How do I evaluate an analysis choice? | Protected runs and target exclusion | Compare held-out prediction on common valid support; inspect recovery and convergence separately |

[Estimator signatures](api/estimators.md) · [Responses and priors](api/responses.md) · [Search and sampling](api/configuration.md) · [Data and results](api/data-results.md) · [Evaluation](api/evaluation.md)

## Data and units

```python
from multimodalsrm import TimeSeries

# Each values array has shape (time, feature); times are strictly increasing.
data = {
    "participant-01": {
        "run-01": {
            "fmri": TimeSeries(values=fmri_values, times=fmri_times, mask=fmri_mask),
            "rating": TimeSeries(values=rating_values, times=rating_times),
        }
    }
}
```

The names and arrays above are illustrative. Use one consistent time unit, normally seconds. Modalities keep their native sampling times. A mask is Boolean, has the same shape as `values`, and marks observed entries with `True`. Omit fully missing streams. Feature counts may differ between participant–modality pairs but must stay fixed across runs for a given pair. See [data preparation](data.md).

## R-MSRM settings

Import `MultimodalSRM` from `multimodalsrm`. `latent_dt` is required. The estimator fits preprocessing on the training data and reuses it for predictions.

| Arguments (defaults) | Choice and interpretation |
| --- | --- |
| `n_factors=10`, `latent_dt` required | Positive factor count and positive grid spacing in timestamp units. A finer grid increases resolution and cost; it is not a response width. |
| `responses=None` | Defaults to fixed Identity for every observed modality. Otherwise supply a `Response` for every observed modality. |
| `latent_pooling="shared"` | One identical latent response per run for all participants. `"population"` softly couples participant trajectories to their population mean; `"neighborhood"` softly couples them using a supplied affinity; `"components"` imposes exact sharing within connected components. |
| `latent_strength=1.0` | Coupling penalty for soft pooling. Does not relax exact equality under `"shared"`. Pass a symmetric nonnegative named graph to `fit(..., affinity=...)` for neighborhood/components. |
| `modality_weights=None` | Equal weights across configured modalities. Explicit nonnegative weights must cover those modalities and sum to one. These control the training objective, not evaluation weights. |
| `loading_ridge=1e-3`, `loading_penalty_scaling="pair"` | Loading shrinkage, averaged by pair. `"feature"` additionally divides each pair's loading penalty by its fitted feature count. |
| `latent_timescale=2.0` | How smooth the latent is assumed to be, in timestamp units (normally seconds). The latent penalty is `latent_ridge * (mean z² + latent_timescale² * mean (dz/dt)²)`, using first differences for the derivative. A period of `2π * latent_timescale` approximately doubles the penalty at equal RMS when the grid is fine compared with that period. See the [discrete multiplier](temporal-kernels.md). Raise it for a smoother latent, lower it to follow faster changes. It is a prior correlation time, not a hard cutoff, and must be rescaled with the time unit. Zero unlinks neighbouring grid nodes, which leaves nodes without an observation at zero: avoid it when `latent_dt` is finer than a stream's sampling, clocks differ, or a response smooths. Compare candidate values by held-out prediction. |
| `latent_ridge=0.1` | Weight of the whole latent penalty; must be positive. Latents and maps trade scale, so its effect depends on its product with `loading_ridge`. |
| `temporal_strength` | Deprecated. The earlier direct derivative strength, `latent_ridge * latent_timescale²`. Passing it reproduces earlier fits, including the earlier `latent_ridge=1e-4` default, and cannot be combined with `latent_timescale`. |
| `balance_scale=True` | Balances loading/latent scale under the regularized objective; does not identify physiological amplitude. |
| `init="random"` | Also `"spectral"` or `"hybrid"`. Hybrid uses a spectral first start and random remaining starts. Repeated spectral starts are redundant. This initializes the alternating fit. Free kernels can still change. |
| `n_init=1`, `n_jobs=1`, `random_state=None` | Restart count, process workers (`-1` uses available CPUs, capped by restarts), and seed. An integer seed makes starts reproducible across worker counts. |
| `max_iter=100`, `kernel_max_iter=50`, `tol=1e-5` | Outer optimization budget, response optimization budget, and stopping tolerance. Inspect `converged_` and `restart_diagnostics_`. |
| `lag_init=None` | `"scan"` estimates relative modality delays from the training observations before fitting, starts every free response lag there and narrows its bounds to that lag ± 2. Use it when the alternating fit estimates lags and the delays between modalities are not already known to within the lag bounds: otherwise a fit can settle in a wrong optimum without any bound being flagged. A precomputed `LagScan` is also accepted. See [response timing](#response-timing-lags-and-what-is-identified). |
| `edge_observations="include"` | Scores every observed row by extending each latent grid before and after its run by the reach of the response support envelope; the extension is dropped from reported latents, as in a "same" convolution. `"exclude"` scores a row only if that envelope lies inside the run ("valid"), which was the behaviour before this option existed. See [edge observations](#edge-observations-and-response-support). |
| `response_penalty_scaling="likelihood"` | How `Response.lag_prior`, `Response.prior` and `pooling_strength` weigh against the data. The default gives each the weight a Gaussian likelihood over the scored observations would imply, so a lag prior's `sd` is in seconds and `pooling_strength` is `1 / sd²` of the spread between participants. It assumes unit residual variance in standardized units, so priors are somewhat tighter than stated when the model explains much of the data, and it counts observations as independent. `"objective"` is the behaviour before 0.3.0: penalties are added unscaled to a normalized loss, which makes them far stronger than their stated values (a `Normal(0, 1)` lag prior can pull a one-second delay most of the way to zero, and `pooling_strength=1` behaves like complete pooling). Fits that use none of these penalties are identical under both. Factors are recorded in `penalty_scale_`. |
| `kernel_tol=1e-4`, `kernel_extrapolation=True` | Convergence also requires that no free response coordinate moved further than `kernel_tol` in the last iteration (seconds for lags, log units for positive parameters); `None` restores the objective-only rule. Extrapolation follows each response step further while the complete objective keeps decreasing; it changes the path, not the objective. |
| `gap_threshold=None` | Default splits integration support above twice the median usable interval. A positive explicit threshold uses timestamp units. |

### Checking response limits and the model selection grid

After `fit`, inspect `model.optimization_diagnostics_["response_bounds"]`.
Its `parameters[modality][parameter]` entry gives the `bounds` and their
`source` for every free parameter. The source is `"default"` for limits derived
from the starting kernel, `"explicit"` for limits in `Response.bounds`, or
`"lag_scan"` for a lag set by `lag_init`. For example, `Response(Gaussian(2.5, 3.0))`
allows widths from 1.25 to 3.75 and lags from 1 to 5. An empty `at_bounds`
means the fit is interior. A scientifically plausible width of 4 would still
be outside this search. Check the limits before interpreting the fit.

`select_model` reports the selected `latent_ridge` and `latent_timescale`
at a grid edge in `result.at_bounds` and `result.notes`. For example,
`{"latent_ridge": "lower"}` means the smallest ridge won. Consider extending
the grid in that direction. The check uses distinct settings from fitted
candidates, including defaults, and skips settings with only one value.
`status="ok"` still means that selection and any requested refit succeeded.

## Response timing: lags and what is identified

Delaying every modality's response by the same amount is absorbed by shifting the latent response in time. Only **differences** between modality delays are estimated; the common offset is set by where the lags start (R-MSRM) or by the lag priors (GP-MSRM). You do not have to fix one modality as a reference, and fixing one does not make the timing absolute.

For **shared response timing in R-MSRM**, choose a fixed reference, [estimate responses in the frequency domain](#estimating-shared-responses-in-the-frequency-domain) on the training data, inspect the timing and coupling tests, then fit with those kernels fixed. With Gaussian responses, report the peak-delay difference and the difference of squared widths. The absolute widths depend on the reference. If you need participant-specific responses or cannot specify a reference, use the alternating fit and check sensitivity to the penalties.

| Tool | What it does |
| --- | --- |
| `scan_lags(data)` | Estimates relative delays from the observations before any fit, by lagged canonical correlation between every pair of modalities. Returns a `LagScan` with one delay per modality, pairwise delays, and `notes` explaining when it is unreliable (no lag stands out, pairwise delays do not add up, best lag at the scan limit). It costs a small fraction of one fit. |
| `LagScan.seed_responses(responses, margin=2.0)` | Returns responses whose free lags start at the scanned delays, with bounds of that lag ± `margin`. `MultimodalSRM(lag_init="scan")` does both steps at fit time. |
| `evaluate_coupling(data, reference, target)` | Tests whether two modalities show a consistent lagged relation across different people. See [checking coupling](#checking-coupling-across-participants). |
| `estimate_responses(model, data)` | Estimates shared response kernels relative to a fixed reference modality in the frequency domain and can test whether any timing relation is detectable. See [below](#estimating-shared-responses-in-the-frequency-domain). |
| `model.timing_report(reference=None)` | Reports fitted **peak delays**, pairwise differences, the clock origin that was subtracted, and lags resting at a bound. `reference` names the modality shown at zero. It only changes how delays are displayed: the fit and the pairwise differences are the same for every choice. By default it is the first modality whose lag is not estimated, or the first modality in `responses` when every lag is estimated. Available on both estimators with the same convention. |
| `model.factor_report()` | R-MSRM only. For each factor, the share of each modality's variance that the factor's fitted signal explains (`explained_variance`), its split across modalities (`modality_share`), and the same values per participant. `specificity` gives the largest and smallest share a modality can take under any rotation of the factors: `most` near 1 with `least` near 0 means the fit holds both a factor specific to that modality and one absent from it. Loading sizes are not comparable across modalities with different responses; these values are. Descriptive of the training fit, not held-out prediction. |
| `gp_model.timing_report(uncertainty="laplace")` | GP-MSRM MAP fits only. Adds `lag_standard_error`: model-based standard errors for each lag relative to the reference and for each pairwise lag difference. Off by default. See [standard errors for GP lags](#model-based-standard-errors-for-gp-lags). |

For the alternating fit, narrow lag bounds matter for two reasons. They keep the optimizer in the scanned basin, and they keep the response's support envelope small: the envelope covers every lag the bounds allow. Observations whose envelope reaches outside the run rest on latent that R-MSRM must estimate beyond the run, and with `edge_observations="exclude"` they are not scored at all, so wide bounds on a short run can discard most of it.

For GP-MSRM, the MAP search starts each lag from its prior, not from the kernel's own lag, so seed the prior as well:

```python
from multimodalsrm import scan_lags
from multimodalsrm.bayesian import BayesianPriors, Prior, lag_priors

responses = scan_lags(training).seed_responses(responses)
priors = BayesianPriors(
    noise=Prior.lognormal(0.0, 1.0),
    filters=lag_priors(responses, sd=1.0),
)
```

Compare modalities on peak delay, not on the `lag` parameter. For Gaussian responses they coincide. For Gamma, DoubleGamma, DilatedDoubleGamma and BatemanSCR, `lag` is the onset and trades off against the shape parameters, while the peak can be better determined; `peak_delay(kernel)` returns it. `BayesianMultimodalSRM.relative_lag_draws()` reports the raw lag parameter.

### Fitting a haemodynamic response

Start with `Response.hrf()` for fMRI and a fixed reference on the same stimulus clock. This learns the onset (`lag`) and one time scale (`peak_scale`) for both the positive lobe and the undershoot. The gamma shapes are 6 and 16. The undershoot ratio is fixed at 1/6. To give the two lobes independent scales, use `DoubleGamma` instead.

```python
from multimodalsrm import Identity, Response
from multimodalsrm.bayesian import BayesianPriors, Prior, hrf_priors, whittle_estimate

responses = {"eeg": Response(Identity(), estimate=False), "fmri": Response.hrf()}
filters = hrf_priors(responses)
priors = BayesianPriors(noise=Prior.lognormal(0.0, 1.0), filters=filters)
fit = whittle_estimate(
    data,
    n_factors=1,
    responses=responses,
    priors=priors,
    reference="eeg",
    response_quadrature_order=32,
    coupling="blocks",
)
print(fit.peak_delay["fmri"])
```

Use the same responses and priors for GP MAP. For quadrature, compare integration orders. The provisional defaults allow for variation in time to peak, with roughly 4–6.6 s as a guide for regional means and 2.7–6.2 s across individuals. These ranges motivate the choice of scale and onset. They are neither bounds on peak time nor a population calibration.

| Parameter | Prior before truncation | Bounds |
| --- | --- | --- |
| `lag` | Normal, mean 0 s and SD 1 s | −3 to 3 s |
| `peak_scale` | Lognormal, median 1 s and log SD 0.2 | 0.4 to 2.5 s |
| `undershoot_ratio`, only with `free_ratio=True` | Lognormal, median 1/6 and log SD 0.5 | 0.001 to 0.6 |

Override individual bounds with `Response.hrf(bounds={"lag": (-2, 2)})`. Change a prior before constructing `BayesianPriors`, for example `filters["fmri"]["lag"] = Prior.normal(0, 0.7)`. Add priors for any other learned families separately. On short runs a free ratio often stays close to its prior. Use `Response.hrf(free_ratio=True)` to check sensitivity when you have enough information about the tail. A bare `Response(DilatedDoubleGamma())` frees all three parameters under the ordinary kernel bounds.

For R-MSRM, use `Response.hrf(r_prior=True)` to add the matching penalty or `Response.hrf(r_prior=True, pooling="partial", pooling_strength=4)` to allow participant differences. With partial pooling the prior applies to the group centre. To customize it, replace `prior` with a `KernelPrior` using `dataclasses.replace`. The default bounds allow a tail extending about 126 s. Check usable rows when dropping edges on short runs. The spectral estimator `estimate_responses` uses the shared response and bounds without a prior on its spectral objective.

When the signals track one another, the relative time to peak can be well determined even when onset and scale trade off. Width intervals are uncalibrated. A narrow model interval alone cannot show that the modalities are coupled. A slow [shared nuisance](#checking-for-a-shared-nuisance) can bias the fitted peak even when the block test sees little of it. Check the block test and held-out alignment separately. Its lag interval measures alignment in a frequency band. For an asymmetric response, `"timing compatible"` means the fitted filters predict the observed alignment. The physical peak can still be wrong.

For example, in a synthetic check with 22 people, 600 s at 10 Hz against a 2.1 s TR, the true positive gamma shape was 8 and the model assumed 6. Only 2 of 6 nominal 95% Whittle peak intervals covered the true peak, both with the ratio fixed and with it free. This small check used all six fits without selecting for compatibility. In a separate simulation with a misspecified undershoot, only 7 of 56 peak intervals covered the truth among fits passing a forward alignment check. That comparison used a single free scale and white-noise fitting. Treat the model interval as conditional on the response family and noise model.

### Checking coupling across participants

People can agree closely in their ratings and also move their faces alike without the two signals tracking one another. Before interpreting a delay, you can ask whether the face signal in one group of people tracks the ratings in another group.

```python
from multimodalsrm import evaluate_coupling

check = evaluate_coupling(training, "face", "rating", rank=2, seed=0)
print(check.summary())
```

Use this [standalone diagnostic](api/responses.md#evaluate_coupling) to inspect the observations directly. To use it in a timing decision, pass `coupling="blocks"` to either frequency-domain estimator. Use only the training fold if the result will guide your analysis.

**Choose the pair and rank in advance.** Use at least four people, with both modalities and the same roster in every run. Use `rank=1` (the default), 2 or 3 principal directions per modality. A strong signal confined to one modality can occupy the first direction and hide coupling in another.

**How people contribute.** Each split uses faces from one group and ratings from a disjoint group. The groups then swap roles. With up to eight people the diagnostic uses every balanced split. With more people it uses 32 balanced partitions in both directions, giving 64 splits. Each person supplies both modalities over the set of splits. The diagnostic learns directions separately in each group, so people can have different feature loadings. No one supplies both sides of a comparison.

Reordering the roster gives the same result. Use stable IDs and the same run order for everyone. The diagnostic sorts IDs by type and representation and uses the first such person's run order. The larger-roster partitions are fixed from this ordering, independently of the data and of `seed`. **Renaming people can change the partitions.** Keep the original IDs throughout the analysis.

**What the test asks.** The null is that there is no consistent signed relation at a common lag in the tested band. Two signals can have loud stretches at the same times. Given the masks, each block or block pair must allow an independent fair sign flip **jointly across all splits**. Zero average correlation alone does not guarantee this symmetry. Splitting removes direct comparisons of a person's two recordings, but correlated private noise can still create dependence across splits.

Use timestamps in seconds, with the true start offsets. Each modality needs one regular clock per run. The two clocks may differ. The diagnostic divides the common duration of each run into equal blocks, aiming for at least 30 s and 16 samples on the slower clock. Frequencies run from two cycles per block up to the smaller of 1/6 Hz and 80% of the slower Nyquist frequency.

**Plan one window per pair before looking at the signals.** The standalone defaults are `lag_center=0` and `lag_half_width=6` in seconds. The test shifts the target clock back by the centre before choosing the overlap and applying the windows. The reported lags include the centre. The half-width must be a positive multiple of 0.25 s. A peak at an endpoint means the search may have cut off the maximum. It cannot locate the delay.

For an EEG reference and an fMRI response at TR 2.1 s, a suitable plan based on a canonical haemodynamic peak is

```python
check = evaluate_coupling(
    data,
    "eeg",
    "fmri",
    lag_center=5,
    lag_half_width=6,
    block_seconds=30,
    line_screen="local",
)
```

`block_seconds` sets a minimum block duration in place of the default rule. Equal blocks use the available overlap. A short block can leave fewer than ten samples or three frequency bins. Choose the window using prior knowledge, never the fitted delay. The sign test accounts for searching one window. Trying several windows and keeping the smallest p-value invalidates that interpretation.

**Gaps.** Keep the timestamps and mark missing samples in the `TimeSeries` mask. A gap in any feature leaves that person out of that block in the affected modality. A split contributes to a block with **at least two complete people on each side**. Each orientation of a partition needs at least six such blocks. If either falls short, both are left out. Blocks without a contributing split are dropped. Avoid interpreting the test if gaps depend on the sign of a response or on how well the modalities agree.

Within each block the diagnostic removes a linear trend and tapers the data. It scales the available Fourier coefficients together to unit norm within each side of each split. Each person's features keep their own columns in the principal component analysis. An absent person's columns are zero for that block. People observed more often have more opportunities to influence the directions.

The diagnostic averages squared cross-covariances over splits **at each delay**, then searches the planned window for the peak (−6 to 6 s by default). It repeats that search using the same target signs across all splits, directions and frequencies. Flipping a block preserves the masks, norms and principal directions. Where possible, blocks at equal distances from opposite ends of a run flip together. With at least six such groups it uses those groups, otherwise individual blocks. Through 12 sign units it enumerates all distinct patterns up to an overall sign. With more units it uses 999 random patterns plus the observation. More splits do not increase the number of independent signs.

| Read from `check` | Interpretation |
| --- | --- |
| `p`, `lag_grid`, `lag_profile` | One p-value for the whole search. The profile shows the average strength of alignment at each delay. It can have competing peaks. |
| `r`, `r_ci` | Mean signed cosine and approximate 95% interval on later blocks. Early blocks determine one common delay and a pair of directions per split. One block is skipped. Scores are averaged across splits within each later block, then over blocks. |
| `lag`, `lag_ci` | Delay from the full profile, in seconds, with an approximate 95% interval from perturbing each block's contributions together across splits. Positive means ratings later than faces in the example. Zero delay is possible even with strong coupling. |
| `predicted_profile`, `predicted_lag` | For an eligible asymmetric pair in an estimator result, the predicted alignment curve scaled to a maximum of one and its interior peak in seconds. |
| `support`, `support_blocks`, `timing_eligible` | With a delay and a positive lower bound for the held-out effect, the diagnostic compares two fixed subgroups within each side of each split. Eligibility requires a positive lower bound for average subgroup agreement in **each** modality. |
| `participants`, `splits`, `clocks` | The full roster, assignments of people to groups, sampling rates and offsets. |
| `block_counts`, `block_splits`, `windows`, `dropped` | For example, `check.block_counts["movie", 0]` counts complete people across the roster in each modality, reference first. `check.block_splits["movie", 0]` gives the number of contributing splits. The windows list retained blocks and frequencies. |

The score can be negative. Squaring it does not tell you how much of either modality's signal comes from a common drive. Even with perfectly measured group signals, a single common drive and independent within-modality signals, two modalities identify only the **product** of their common-drive variance shares at a frequency.

**When to withhold a result.** If `status == "unavailable"`, read `reason`. There is no p-value with incompatible rosters or clocks, no usable partition, insufficient in-band variation or rank, or strong persistent spectral lines. A delay needs at least eight blocks, `p <= 0.05` and an interval no wider than 6 s that stays off the search limits.

The held-out effect needs seven blocks in all. Splits share the same training and scoring periods. Each contributing split needs two training blocks. A later block needs two people seen during training on each side of a contributing split. At least four later blocks must be scorable. Within each group, alternating people form fixed subgroups. Each modality needs at least four scored blocks with subgroup agreement available. See `effect_reason`, `timing_reason` and `support_reason`.

The intervals describe variation across blocks for these people and fitted directions. They do not capture uncertainty from recruiting different people. Treat them cautiously with few blocks, changing groups or dependence between blocks. A single pair can drive detection. The subgroup checks help, but even a passing result does not guarantee that the effect is widespread.

**Smooth signals and tones.** A broad peak can contain a large fraction of total power in a short, smooth recording. The default `line_screen="power"` withholds a test if a peak accounts for 35% of the power in one view or coincident peaks account for 12.5% each. The `"local"` screen keeps the single-view check. For coincident peaks it looks for at least 5% each and checks that at least one peak stands out from the surrounding four Fourier bins on each side. This is a screen for possible artefacts. It does not give an additional p-value. Sign symmetry applies to the planned test. Availability can itself depend on the signal, so the p-values among recordings that passed screening need not be uniform.

Sustained common tones, repeated synchronised artefacts and time-reversed replays can produce small p-values. The automatic checks miss some of these and can also withhold short, high-dimensional recordings. Mask an unresolved artefact before testing. For an intentional within-run reversal, `reverse_control=True` requires six reflected groups and suppresses the effect and delay. Weak coupling can go undetected. Check the clocks and whether one delay makes sense across factors. **This test cannot establish a response width.**

**Synthetic checks.** We compared the joint test against one alternating split on the same recordings. We used 8, 12, 22 or 27 people and runs of 300, 504 or 600 s, with 800 null and 500 coupled datasets per combination and design. Rates below use available tests at 5%, pooled over those 12 combinations. Intervals are 95% Wilson intervals. The coupled designs use a correlation of 0.55 between drives before filtering and a 2.5 s delay.

| Design | Joint rejections / available | Joint rate | Single split rate |
| --- | ---: | ---: | ---: |
| Independent signals | 466 / 9,489 | 4.9% [4.5, 5.4] | 4.9% |
| Common bursts in signal and noise | 465 / 9,566 | 4.9% [4.4, 5.3] | 4.9% |
| Two factors confined to each modality | 424 / 9,042 | 4.7% [4.3, 5.1] | 4.7% |
| Only private noise, correlation 0.95 within person | 502 / 8,997 | 5.6% [5.1, 6.1] | 4.9% |
| Coupled, one factor | 5,244 / 5,800 | 90.4% [89.6, 91.1] | 86.0% |
| Same coupling with a random 10–30% gap per person | 5,048 / 5,810 | 86.9% [86.0, 87.7] | 79.5% |
| Two coupled factors, 10 Hz and TR 2.1 s | 5,612 / 5,716 | 98.2% [97.8, 98.5] | 96.6% |

Reordering participants left all 1,440 checked results unchanged. With very strong correlated private noise, rejection was a little high and the screen for spectral lines withheld more tests. Across the null designs the held-out effect interval excluded zero in 4.6–5.9% of available cases. For one coupled factor, 2,749 of 6,000 recordings returned a delay interval and 2,674 included the true 2.5 s. With zero delay, 2,891 of 2,920 returned intervals included zero.

**Weak signals need particular care.** In a separate check with 27 people, 504 s at 1 Hz, 19 and 16 features and two weak factors, the earlier single-split decision changed across five roster orders in 158 of 794 fully testable null datasets. The joint result was unchanged by reordering. Renaming IDs changed the decision in 24 of 795 null datasets. With random gaps and a true delay of 2.5 s, the joint test detected 232 of 1,485 available coupled datasets. Only 119 of 1,500 returned a delay interval, 85 included the true delay and none passed all timing checks. Treat a delay without supporting evidence as exploratory.

Earlier single-split checks also found that erasing a 0.78 s clock offset reduced coverage to 118 of 326 returned intervals despite detection on all 450 datasets. In an independently written check (12 people, 600 s, 1 Hz against a 2.1 s sampling interval, a strong signal confined to each modality and autocorrelated private noise, about 400 datasets per design), the joint test rejected 23 of 398 uncoupled datasets and 25 of 400 with a common loudness envelope. It detected 312 of 400 coupled ones (233 of 399 with the envelope) and released a delay interval for 119 of those 312, of which 114 contained the true delay. One alternating split had rejected 17 and 14, and detected 200 and 140. These simulations do not establish calibration on real recordings.

### Checking for a shared nuisance

A supported alignment tells you that the recordings track each other. It cannot tell you why. Before interpreting a delay as a physiological response, check which signals could have reached both instruments.

| Possible source | What to check |
| --- | --- |
| Each person's movement or breathing affects both measurements | Each block comparison uses different people on its two sides. This protects against a direct same-person contribution. The Whittle fit still uses both measurements from each person. Compare the fitted delay with and without a measured nuisance. |
| An event affects everyone at the same time, such as a scanner artefact or a stimulus-locked change in arousal | The block test can detect this shared event. Decide in advance whether it belongs to the response of interest. If two possible sources have the same timing and loadings, the recordings alone cannot separate them. Seek an independent measurement or a control condition that changes one source. |
| A disturbance is confined to one modality | It can dominate that modality's estimated direction or distort its spectrum. Even when the block test behaves well under independence, the fitted delay interval can be too narrow. |

**Check for aliasing.** Compare the nuisance spectrum on the original clock and at the actual observation times. For example, at a TR of 2.1 s, a 0.35 Hz oscillation can appear near 0.126 Hz, inside the block test's band. Check acquisition filters and clock offsets before ruling out a faster source.

**When you have a measured nuisance.** Remove it during preprocessing, on each modality's own clock, and use the corrected series for **both** the block test and the response fit. Check that the trace measures the nuisance accurately: a noisy proxy can leave shared contamination, and a regressor that tracks the response of interest can remove it. Regressing on the analysis run costs degrees of freedom that the sign test and model intervals do not account for.

**Before making a claim.** Prespecify the primary analysis and report the raw and corrected p-values, held-out effects, delay estimates and intervals together. Check the clocks, frequency overlap and sensitivity to plausible nuisance strengths. Repeat on another run that changes the suspected nuisance. A reproducible artefact can pass on both runs. If the conclusion depends on preprocessing, or the two sources cannot be distinguished, describe the alignment and withhold the physiological attribution. Neither participant-robust errors nor a participant jackknife account for variation shared by everyone.

**Synthetic check.** With 22 people and 600 s on two 2.1 s clocks, a simultaneous nuisance with 1/f power up to 0.10 Hz and the same standard deviation as the signal led to 111/200 block rejections for otherwise independent drives. Two delays were labelled `"established"`. After removing an accurately measured trace, the counts fell to 9/200 and 0/200. With a noisy trace the fitted peak stayed biased. In a separate sensitivity check, restricting the statistic to frequencies above 0.12 Hz required longer blocks (60 s). Only 2/100 strongly coupled 600 s EEG–fMRI recordings with that nuisance passed the resulting timing checks in the diagnostic. Removing low frequencies can discard much of the information needed to locate a delay.

### Evidence for a fitted delay

We recommend `coupling="blocks"` in `estimate_responses`, `WhittleEstimator.fit` and `whittle_estimate`. The estimator runs `evaluate_coupling` once for each estimated modality against the reference. It uses the original data, with times in seconds, rank `min(3, features)` and the diagnostic's default seed 0. The diagnostic has no effect on the fit and is skipped in jackknife and bootstrap refits. Each pair gets its own test. There is no adjustment for testing several modalities.

**Estimator defaults.** Each DoubleGamma or DilatedDoubleGamma contributes a canonical 5 s and every other family contributes zero. Subtract the reference contribution from the target contribution to set the centre. The half-width stays at 6 s. Two double gammas cancel, and Gaussian pairs keep the symmetric window. When 16 slow samples span more than 30 s, the estimators use a minimum of 30 s or 14 slow samples, whichever is longer, and the local line screen. Otherwise they keep the standalone block length and power screen. These rules use only clock spacing and family names. A custom standalone calculation does not replace the estimator's recorded evidence.

Read `result.peak_delay[m].status` and `result.coupling_results[m].summary()`. The status follows these checks in order.

1. An unsettled final search gives `"not converged"`. A response parameter on a bound gives `"at bound"`. With Whittle this includes the reference if its response is estimated. The reference's delay relative to itself cannot be established.
2. With no test requested, a settled interior delay is `"untested"`. If the block test cannot run, the status is `"unavailable (...)"` with the reason.
3. The block p-value must be at most 0.05. For Gaussian and identity pairs the fitted relative peak delay must lie within −6 to 6 s. Wider model bounds do not widen the search.
4. The diagnostic must release a delay interval and a held-out effect interval. The lower limit of the effect interval must exceed zero. Both modalities must pass the subgroup agreement checks (`timing_eligible`).
5. With Gaussian or identity filters on both sides, the fitted relative peak delay must lie inside the block interval, including its endpoints. A pass gives `"established"`. With any other filter, the predicted **block alignment** must have an interior maximum inside the interval. A pass gives `"timing compatible"` and `established` stays false.

For the asymmetric comparison we pass a common smooth drive through both fitted filters and sample it on the two clocks. The calculation integrates the expected cross-spectrum using the same local trend removal, taper, frequencies and lag grid. It uses a fixed drive spectrum proportional to $[1+(2\pi f)^2]^{-2}$ for frequency $f$ in Hz, with expected block powers in the normalization. It weights each block by the number of contributing splits. This approximates the alignment of a shared signal. It cannot reproduce every source of private noise or the learned directions. We compare the predicted maximum to the interval from perturbing the observed profile. This checks the location of the maximum only. A compatible fit can have an incorrect shape or peak time.

Missing intervals or support checks give `"unavailable (...)"`. Failed checks give `"not established (...)"` with a reason. An established delay can be zero. The model's standard error and the block interval describe different uncertainties. Neither accounts for selecting estimates that passed these checks.

**Widths stay conditional.** When the delay is established or timing is compatible, `relative_width[m]` and the spectral `squared_width_difference[m]` say `"conditional on coupling"`. Otherwise they carry the delay's limitation. Their `established` properties are always false on the block route. Changes in how much signal is common at different frequencies can mimic smoothing.

**Legacy comparisons.** To reproduce older analyses use `surrogates=N` alone. Combining it with `coupling="blocks"` raises an error. The legacy [phase test](model-mathematics.md#legacy-phase-surrogates) compares an estimated modality with all the others together. It keeps the original `result.coupling[m]` fields (`p_value` for spectral or `p` for Whittle, and `z` for both) and applies the old coupling decision to delays and widths alike. That label on a width is not independent evidence about smoothing. The block route stores only `coupling_results`, leaving `coupling` at its untested default.

**How often did the estimators establish a delay?** We fitted both models to the same 300 simulated recordings per row, once with blocks and once with 19 surrogates. Each recording had six people, 504 s at 1 Hz and two modalities. We fixed the reference Gaussian (width 0.7 s) and estimated the second Gaussian (true width 1.65 s) with lag bounds ±6 s. There was one factor and one feature per modality except in the two-factor row, which used three features. Spectral used three rounds and three lag starts. Whittle used white noise and a 6 s scan step.

Each entry counts recordings out of 300, including those with unavailable evidence in the denominator. Paired counts give **spectral / Whittle**. The block p-value is the same for both. In the first five rows there is no common drive across people and modalities. The step is a shared artefact. Only the last row has a shared drive.

| Recording | Block p ≤ .05 | Legacy p ≤ .05 | Established with blocks | Established with surrogates |
| --- | ---: | ---: | ---: | ---: |
| Independent shared signals | 21 | 14 / 16 | 0 / 0 | 7 / 14 |
| Common loud stretches | 20 | 118 / 230 | 0 / 0 | 60 / 163 |
| Two factors confined to each modality | 15 | 167 / 14 | 0 / 0 | 117 / 10 |
| Private noise only, correlation 0.95 within person | 19 | 300 / 300 | 0 / 0 | 298 / 0 |
| One synchronised step | 14 | 83 / 268 | 0 / 0 | 35 / 229 |
| One common drive, delay 2.5 s | 297 | 300 / 300 | 285 / 286 | 300 / 300 |

With common loud stretches in both signal and noise, the legacy test rejected 39.3% and 76.7% of recordings and the estimators established false delays in 20.0% and 54.3%. With correlated private noise it rejected every time, but all Whittle fits hit a response bound. **A small p-value alone can mislead.** The full block decision gave zero false claims in each row (95% Wilson interval 0–1.3% per row). It established 95.0% and 95.3% of the strongly coupled delays. Three recordings failed the periodicity screen. Another 12 spectral and 11 Whittle estimates fell outside the block interval.

Among established delays on the block route, mean error was under 0.002 s in magnitude for each model. Normal 95% model intervals covered the true delay in 265 of 285 spectral fits (participant jackknife) and 191 of 206 Whittle fits with finite Hessian errors. **The Hessian gave no standard error for 80 of 286 established Whittle delays.** A settled search does not guarantee usable curvature. These simulations do not measure performance for weak signals, other kernels or real recordings.

### Model-based standard errors for GP lags

A GP-MSRM MAP fit gives one value per lag. `timing_report(uncertainty="laplace")` adds a standard error for each, from a Laplace approximation: the negative log posterior (latent GP marginalized) is expanded to second order at the MAP, and the inverse of its Hessian is taken as the covariance of the parameters.

```python
report = model.timing_report(reference="brain", uncertainty="laplace")
errors = report["lag_standard_error"]
errors["relative_lag"]["face"]  # {"estimate": ..., "standard_error": ...}
errors["pairwise_lag_difference"]["rating - face"]
```

| Field | Meaning |
| --- | --- |
| `relative_lag`, `pairwise_lag_difference` | Estimate and standard error of each lag minus the reference lag, and of each difference between two lags. Both use the covariance between lags (`var_a + var_b - 2 cov`); a fixed lag contributes no variance. |
| `lag_model_clock` | The same for each lag on the model clock. When every lag is estimated the common offset is set by the priors, so these are much wider than the differences. |
| `applies_to_peak_delay` | Errors are for the `lag` parameter. That is the peak delay for Identity and Gaussian responses and for any response whose only free parameter is its lag. It is `False` for a modality with free shape parameters (for example a Gamma scale), where the reported peak delay also depends on them and has no standard error here. |
| `lags_at_bounds`, `parameters_at_bounds` | A lag resting on a bound has no valid standard error: it and every difference that uses it are `NaN`. Parameters at a bound are held fixed, so the remaining errors are conditional on them. |
| `null_directions` | Number of directions along which the model is exactly unchanged, which are removed before the Hessian is inverted. Rotating the factors is one for each pair of factors (`features * (features - 1) / 2`, none for one factor); lags do not depend on them. They are computed from the fitted loadings, not detected from small eigenvalues. When every lag is estimated under flat (uniform) lag priors, a common shift of all lags is one more. |
| `null_direction_residual` | How far those directions are from flat at the fitted point, relative to the largest Hessian eigenvalue. It is zero at an exact optimum and shrinks as the fit is tightened (`SearchConfig(gtol=..., ftol=...)`); in a small two-factor test fit it was about 5e-9 at default tolerances and 2e-10 after tightening, with identical standard errors. A value that is not small means the fit stopped short of an optimum. |
| `positive_definite`, `min_eigenvalue` | Checked on the remaining directions only. `False` means the Hessian has a zero or negative eigenvalue there: the fit is not at a local optimum and the errors should not be used. |
| `not_identified` | Quantities that depend on a removed direction; they are `NaN`. With flat lag priors and every lag estimated these are the lags on the model clock, while their differences keep their errors. |
| `hessian_seconds`, `parameters` | Time spent on the Hessian, and its size. |

**These are model-based errors.** They describe uncertainty if the model is right, and they are too narrow when it is not. In one simulation study (three modalities, two factors, 244 parameters, about 24 datasets per condition) the Laplace standard deviation of each lag was 1.01 to 1.04 times that of a validated Gibbs posterior, and on data generated from the model its 90% intervals contained the true lag 87% and 96% of the time for the two estimated lags. On deliberately misspecified data (autocorrelated heavy-tailed noise, a private signal in each participant, and lags that varied between participants) the same intervals contained it 79% and 54% of the time. These are results from that study, not guarantees for other data. On real recordings, treat the errors as a lower bound and also report how the lags change with model settings.

**Response widths are left out.** The approximation centres a Gaussian on the MAP. For lags that was close to the posterior. For widths the marginal posterior sits far from the MAP, so a standard error around the MAP width would describe the wrong place. Fit with `inference="posterior"` when width uncertainty matters.

**Cost and limits.** The Hessian takes one Hessian-vector product per parameter, computed 32 at a time to bound memory, then a dense eigendecomposition. With grouped algebra, 458 parameters (eight participants, three modalities, two factors, 9,600 observed values) took 6.4 s on the first call including compilation and 1.6 s on a repeat on a laptop CPU, and about four times that when the machine was busy. Dense and state-space algebra are slower per product: with 62 parameters and 1,200 observed values, dense took about 10 s and state-space tens of seconds. Fits with more than 2000 parameters raise an error. The option needs a MAP fit with dense, grouped or state-space algebra that has not been re-conditioned with `mode="frozen"`. Posterior fits raise an error because their draws already give a standard deviation in the default report.

### Fast frequency-domain estimation of GP response timing

`whittle_estimate` fits the same model as a GP-MSRM MAP fit with shared responses, but writes the likelihood one frequency at a time, so its cost grows linearly with the number of samples. It takes the same `features`, `responses`, `priors` and `length_scale`, and reports each estimated modality's timing relative to a reference modality.

```python
from multimodalsrm.bayesian import whittle_estimate

result = whittle_estimate(
    data,
    n_factors=2,
    responses=responses,
    priors=priors,
    noise="diag_ou",
    coupling="blocks",
)
print(result.summary())
result.peak_delay["rating"]  # Timing(value, se, status)
result.relative_width["rating"]
result.kernels["rating"]
```

| Argument or field | Meaning |
| --- | --- |
| `noise="diag_ou"` | Private noise is white plus one slowly varying process per feature, with a variance per participant and modality. `"white"` is the exact model's noise. |
| `noise="lowrank_ou"` | Adds a private Matérn-3/2 process to `"diag_ou"` for each participant and modality. Features within that group have separate loadings and must share one missing-sample pattern per run. `result.noise[modality]` reports `private_length_scale` and `private_variance`, the median across participants of the summed squared loadings. A private variance above zero is not evidence of a private process: fitted to data without one it still takes up some of the noise. Choose between this and `"diag_ou"` by comparing fits, for example held-out likelihood. |
| `coupling="blocks"` | Request [evidence for each fitted peak delay](#evidence-for-a-fitted-delay). The default is `None`. |
| `surrogates` | Number of phase-randomized surrogates per modality for the legacy test. Zero skips it. At least 19 are needed to reach `p = 0.05`. Every surrogate repeats the whole search. |
| `bootstrap` | Number of parametric-bootstrap replicates for standard errors; 0 skips them. |
| `uncertainty="robust"` | Replace the response covariance and standard errors by participant-clustered estimates. `Timing.interval(0.95)` uses Student t with `result.participant_df` degrees of freedom (participants minus one). Requires at least two participants and `bootstrap=0`. Errors are unavailable if the Hessian drops any direction. |
| `uncertainty="none"` | Skip the Hessian at the estimate (the default, `"hessian"`, computes it). This leaves the inverse-Hessian standard errors and `covariance` as nan and skips the check that the estimate is a minimum; the estimate, the bootstrap and the coupling test are unchanged. On the recordings below the Hessian was 27 s of a 100 s fit. |
| `covariance`, `hessian` | After adjusting for factor rotations, the estimator solves for just the free response columns of the inverse Hessian when a shifted Cholesky factorization puts all eigenvalues safely above the cutoff. The solve uses the unshifted matrix. Otherwise an eigendecomposition discards eigenvalues at or below `1e-9` times the largest. `hessian["dropped"]` counts discarded directions and `hessian["negative"]` counts strictly negative eigenvalues. Any negative eigenvalue makes the Hessian standard errors undefined. |
| `n_jobs=1` | Worker processes for the surrogate searches and bootstrap refits, which are independent of one another; `-1` uses every core. Results do not depend on it. Each worker builds and compiles its own copy of the model, so it pays off when one search takes longer than a few seconds. Leave it at 1 on a GPU. |
| `peak_delay`, `relative_width` | A `Timing` per estimated modality. The peak delay is relative to `reference`; the relative width is the signed root of the difference of squared widths. Only these relative quantities are identified. |
| `Timing.status` | See the [delay checks](#evidence-for-a-fitted-delay). For legacy surrogates both observed searches must settle, both relevant responses must be interior and both tests must pass when the reference is estimated too. `alpha` applies only to that legacy route. |
| `at_bounds`, `nonfinite`, `notes` | Parameters resting on a bound, rejected non-finite objective evaluations, and conditions that limit the estimate. |
| `search` | `stop` records why the optimizer stopped. It is `"converged"` (gradient or objective decrease tolerance), `"budget"` (iterations ran out), `"line search"` (no acceptable step) or `"non-finite"`. `settled` requires a usable endpoint with `gradient`, the largest absolute gradient entry in unconstrained coordinates, at most `max(0.001, 1e-6 * abs(objective))`. With one factor the sign anchor must also be away from zero. A small objective decrease alone can give `"converged"` with `settled=False`. `unsettled` counts scans and releases that did not settle, including discarded attempts. |
| `coupling` (legacy) | An unsettled main estimate or a finite but unsettled coupling search on the observed data gives a note and `"not converged"` timing. The latter still has a p-value. A failed main search has no standard errors, and a failed coupling search on the data has `p = nan`. The coupling test's `unsettled` count includes the observed data and usable surrogates. An unsettled surrogate alone does not veto timing. |
| `WhittleEstimator(...).fit(data)` | Describes the model once and fits any number of datasets. The model compiles on the first fit and is reused for datasets with identical participants, features and sample times; another layout compiles again. `exact_map(result)` continues to the exact MAP from the estimate. |
| `WhittleEstimator.infer_latent(result, ...)` | The latent time courses at the estimate, which `fit` does not return because the likelihood integrates the latent out. `participants="all"` (default) gives the group latent, `"each"` one latent per participant conditioned on that participant's data alone, and a list of names conditions on that subset; all are in the same latent space. `modalities=` restricts what is conditioned on. `times=` evaluates anywhere inside a run; the default is each run's grid at its finest sampling interval, and a finer grid interpolates without adding information. `shrink=False` drops the prior and returns the noise-weighted projection of the data through the loadings, the analogue of a shared response model's `W.T @ X`; it is unstable where the selected data barely constrain a factor. The group latent is not the mean of the per-participant ones, which are each shrunk by the prior on their own. Values are conditional on the fitted parameters, `std` is one value per factor, and a run is treated as periodic, so its first and last few length scales also carry information from its other end. |

**Which interval to report.** By default, `result.peak_delay["rating"].interval(0.95)` gives a model-based normal interval. Use `uncertainty="robust"` to ask how sensitive the estimate is to which participants were sampled. The fit measures the influence of each participant across all modalities and runs without refitting. This interval conditions on the recording. It cannot capture variation shared by everybody, such as a different stimulus or a common artefact. Both intervals can miss badly with weak coupling or a misspecified response. Neither corrects for selecting fits that pass the coupling test.

**Slow sampling.** When even the fastest sampling interval exceeds half the GP length scale, the likelihood uses a finer internal grid. For an estimated length scale this rule uses the lower prior bound. Different frequencies of the latent can look identical at the observed times but be filtered differently. Resolving those frequencies improves the model for relative timing. It costs more as the sampling interval grows relative to the length scale. The default output times stay the same. With `shrink=False`, several frequencies can be indistinguishable and the projection underdetermined. A finer output grid alone cannot recover those frequencies.

**One-factor fits.** One loading is constrained to be positive to fix the
latent's sign. If the other loadings take the opposite orientation, the
optimizer can push this anchor close to zero and stop with a small gradient.
At or below 0.01% of its starting magnitude, the search resets the anchor to
its starting value and reverses the other loadings. If the best fit still
has a near-zero anchor, it tries once more. The lowest usable objective wins.
The same check applies to surrogate searches and bootstrap refits.
`search["anchor_restarts"]` counts the extra attempts in the main fit.
If the anchor stays near zero, `at_bounds` names it, `settled` is false and
timing is `"not converged"` even if an SE is available. The optimizer rejects
steps where the positive anchor would underflow to zero and counts them
in `nonfinite`.

A one-factor fit can also get the sign of one modality wrong and compensate
with a different delay or response shape. The search reverses that modality's
shared loadings and refits all parameters twice, starting once with the fitted
responses and once with the free response parameters at their prior medians.
It keeps the better fit and repeats the check after an improvement. Objective
differences within `sqrt(machine epsilon) * max(1, abs(objective))` count as
ties. The original fit wins a tie unless the lower objective also resolves
a convergence failure. With two modalities there is one relative
sign. With more, the search checks each modality in turn, reversing all the
others instead if needed to keep the anchor positive. This checks individual
reversals without trying every combination.

`search["relative_restarts"]` counts these extra releases in the main fit.
`search["relative_updates"]` lists the modalities whose reversal led to a
better fit, in order. An unusable endpoint in the final check leaves
`settled` false. The same search applies to surrogates and bootstrap refits.
Fits with several factors skip both sign checks.

**Speed.** A fit is a few thousand evaluations of the likelihood, so its cost is the cost of one evaluation. On recordings of 27 participants with 36 features and 504 samples each (3,876 parameters), one evaluation with its gradient took 0.24 s on eight CPU cores and 0.004 s on an NVIDIA RTX PRO 6000, with the same value; a complete fit with standard errors took 466 s and 100 s, with the same estimates. JAX uses a GPU when its CUDA build is installed and one is visible; nothing in the call changes. Only the legacy surrogate test and bootstrap repeat the search. For these refits on CPUs pass `n_jobs`.

Each modality's samples must lie on a regular grid within a run, and the slowest sampling interval must be a whole multiple of every other one (1 s with 2 s, not 2 s with 3 s). Every modality must be present in every run. Missing samples are simply absent. Responses are shared across participants.

**What the validation showed.** All figures are from simulations with 12 participants and 500 s per run, 20 datasets per condition unless stated.

| Condition | Result |
| --- | --- |
| Complete data, eight conditions (160 datasets) | No wrong optimum, no parameter at a bound. Where the exact MAP was also computed (100 datasets), every estimate lay within 1.13 standard errors of it. |
| Accuracy on complete data | Peak delay: bias at most 0.03 s, standard deviation 0.04 to 0.10 s. Relative width: bias at most 0.06, standard deviation 0.05 to 0.20. The largest values are for a one-feature modality. |
| 90% intervals on complete data, pooled | Covered the truth 88% (peak delay) and 91% (width) of the time from the Hessian, 91% and 90% from the bootstrap. Single conditions ranged from 75% to 100%. |
| Legacy test on uncoupled data, 19 surrogates | 15 of 270 datasets reached `p <= 0.05` (5.6%) across near-unit-root noise, white noise, a 30% missing block, mixed missingness and two sampling rates. |
| Legacy test on coupled data | The smallest attainable p-value in 43 of 43 tests. |
| Time for search and standard errors, one laptop process | 3 to 8 s for two modalities, 60 s with missing samples, 64 to 82 s for three modalities at two rates. The legacy test took 35 to 120 s for two modalities and 28 to 43 minutes for three. |

**Missing blocks are the weak point.** A contiguous block of missing samples biases the relative width upward and makes the Hessian standard errors too small. `whittle_estimate` warns whenever samples are missing.

| Missing block | Width bias | Width error relative to the exact MAP | Width 90% coverage, Hessian / bootstrap |
| --- | --- | --- | --- |
| 15% | +0.06 | 2.4 times | 65% / 75% |
| 30% | +0.16 | 4.0 times | 30% / 75% |
| 50% | +0.48 | 5.5 times | 10% / 40% |

Peak delays are much less affected (error 1.1 times the exact MAP's at 15% and 30%, 1.6 times at 50%), but their intervals still under-cover (65% to 85%). At a 50% block, 1 of 20 datasets ended in a wrong optimum with inflated loadings and a wide response. With missing blocks, use bootstrap standard errors, treat widths as unreliable, and prefer the exact MAP when it is affordable.

**Not established by these runs.** Calibration of the legacy test with three or more modalities, more than two factors, a one-feature modality or sampling intervals that are not multiples of each other; power below 5% shared variance; the cost of `exact_map` at realistic sizes; and behaviour on empirical recordings, where the method has not been validated. A test that does not reject is not evidence of no coupling. The method does not choose the number of factors.

The scan locates a basin; it is not itself a timing estimate. It needs modalities that are measurably coupled within participants. When it finds no reliable delay, `lag_init="scan"` warns and leaves the configured lags and bounds unchanged, and a `LagScan` reports `reliable=False` with the reasons.

The evidence is mixed and should set expectations. On synthetic recordings with large relative delays the scan turned silent wrong-optimum fits into correct ones. On the one empirical recording tested (five participants, one 8-minute film, 2 s sampling; brain parcels, facial action units and emotion ratings) it found no reliable delay for any pair of modalities, and ordinary fits reached the same lag from starts 12 s apart, so the scan was neither usable nor needed there. In that recording the fitted brain lag also changed with the number of factors (about 1.2 s after the face and rating streams at two, 6.9 s at four) while the objective differed by under 1% across lags from 0 to 12 s: report such lags with their sensitivity to model settings.

### Experimental GP alignment of simultaneous recordings

Use `GPAlign` when one person's modalities can share activity even if
different people have nothing in sync, for example in simultaneous EEG
and fMRI at rest. Import it from `multimodalsrm.gp_align`. The name and
interface are experimental.

```python
from multimodalsrm.gp_align import GPAlign

model = GPAlign(n_factors=2, responses={"eeg": "identity", "fmri": "hrf"})
fit = model.fit(data, uncertainty="robust")
print(fit.summary())
maps = fit.maps["sub-01"]["fmri"]  # features by factors
latent = fit.time_courses["run-01"]["sub-01"]  # times by factors
times = fit.times["run-01"]
delay = fit.mean_delay["fmri"]  # average delay; fit.peak_delay for the peak
interval = delay.interval(0.95)
report = fit.report(bands={"slow": (0, 0.05), "faster": (0.05, 0.15)})
```

Name each modality's response, for two or more modalities:

| Response | What it is | Learned |
| --- | --- | --- |
| `"identity"` | Follows the latent with no delay, for example EEG | nothing |
| `"hrf"` | Haemodynamic response (`Response.hrf()`) | onset and time scale |
| `"pupil"` | Pupil dilation (`Response.pupil()`), starting from Hoeks and Levelt (1993): a gamma shape peaking at 0.93 s | shape and scale |
| `"eda"` | Skin conductance (`Response.eda()`), starting from the time constants of Benedek and Kaernbach (2010), 0.75 and 2 s, with an onset of 1.5 s | onset and decay |

**One modality.** A single modality can be aligned across people when they
share a time course, for example fMRI of people watching the same film:

```python
fit = GPAlign(n_factors=3, latent="shared", responses={"fmri": "identity"}).fit(data)
maps = fit.maps["sub-01"]["fmri"]  # that person's features by factors
```

Use `latent="partial"` when part of each person's time course is their own.
There is no delay to learn, so the response must be fixed and
`fit.peak_delay` and `fit.mean_delay` are empty.

**Average and peak delay.** `fit.mean_delay` holds the average delay of each
response, its centre of mass over time (`mean_delay(kernel)`), and
`fit.peak_delay` the time of its peak. Both are relative to the reference and
have an interval. Report the average delay unless you need the peak itself: a
slow latent determines the average delay, and the peak only through the shape
of the response. For skin conductance with faster latents the peak was the more
accurate of the two in simulations. The two differ for any skewed response, so
compare like with like. The built-in pupil response peaks at 0.93 s and has an
average delay of 1.02 s. The haemodynamic response peaks at 5 s and its undershoot brings the
average delay forward to 4 s. A response with a parameter at a bound
(`fit.search["bounds"]`) has no interval for its peak, and keeps the one for
its average delay if its onset is not at a bound and another parameter is
free.
If the recordings keep pulling a parameter past its bound, the errors
may exist only with that parameter held there. `fit.hessian["held"]` then
names it, its response has no interval at all, and the other modalities keep
theirs. Those take the held response as right, so treat a bound that is
reached as a sign that the response does not describe that modality.

**The 95% intervals are slightly too narrow.** In simulations with 12 people,
those of the fMRI's average delay held the truth about 91% of the time: in 219
of 240 datasets with EEG, pupil and fMRI (10 s latent, no coupling), and in 216
of 240 with EEG and fMRI (1, 3 and 10 s), both without coupling and with
`"across_subject"` maps on the same data. Read an interval that only just
excludes a value with that in mind.

Pass a `Response` for anything else. Without `priors`, the noise variance
gets a lognormal(0, 1) prior and each learned response parameter gets a
weak prior centred on the response you gave (`response_priors`). The
reference is the first fixed modality unless you name one. `fit.screen` holds the outcome of the cross-modal screen when
maps are coupled, and `fit.infer_latent()` separates the shared and
idiosyncratic parts of the time courses.

The constructor describes the model and `fit(data)` takes the
recordings, as in scikit-learn. The model compiles on the first fit and
is reused for later data with the same participants, feature layout
and clocks; a different layout compiles again. Use the Whittle input,
kernel and prior conventions above. Check that recordings actually overlap
on a common clock. Different rates are fine under the Whittle sampling rules.

**Incomplete recordings.** Leave out what was not recorded:

```python
blinks = TimeSeries(values, times, mask)  # missing samples
data = {
    "sub-01": {"run-01": {"eeg": eeg1, "pupil": pupil1, "fmri": fmri1}},
    "sub-02": {"run-01": {"eeg": eeg2, "pupil": blinks, "fmri": fmri2}},
    "sub-03": {"run-01": {"eeg": eeg3, "fmri": fmri3}},  # no eye tracking
}
```

- **A modality or a run.** Each participant needs two or more modalities
  recorded together in at least one run, and each run needs every modality from
  somebody. `fit.summary()` lists how many participants have each modality.
  In simulations with 12 people, 4 of them without pupil, keeping their EEG and
  fMRI lowered the error of the fMRI's average delay by 12% compared with
  dropping them.
- **Missing samples.** The mask is `True` where a sample was observed. Samples
  that are masked, or whose times are left out, do not enter the fit. The
  default intervals then come from participant scores, as with
  `uncertainty="robust"`, if two or more people have each modality. This was
  checked in simulations with idiosyncratic latents only.
- **When to fill gaps instead.** For blinks and a few lost volumes, a straight
  line across each gap was as accurate in simulations and 4 to 5 times faster.
  With 20% of the volumes missing in bursts of up to 5, it made the fMRI's
  average delay 0.05 to 0.23 s too early, and leaving them out kept it within
  0.05 s.
- **One long gap** is harder. With a fifth of the recording missing in one block
  and a slow latent (10 s), the fMRI's average delay came out 0.12 s too early
  with the gap left out and 0.18 s with it filled. If all modalities stop at the
  same time, split the recording into two runs there.
- **Linked maps.** `"across_subject"` learns the common map from the people who
  have each pair of modalities, and needs eight or more people with each
  modality. `"within_subject"` links the modalities that a person has, in the
  runs where two or more were recorded together. The maps need an unbroken
  series, so gaps are bridged by a straight line to learn them, and left out
  again when the delays are fitted.
  In simulations with 12 people, average delays stayed within 0.03 s of the
  truth on average with 20% of the pupil and fMRI samples missing, or with 4
  people lacking pupil or a run.
- **The pupil's peak needs complete recordings.** In the same simulations with
  20% of the samples missing, it came out 0.11 to 0.13 s late, and its 95%
  intervals held the truth in only 63 to 69% of datasets (82 to 90% with
  complete recordings). Report its average delay.

`private=` and `response_delay="partial"` need complete recordings.

Three options say what people have in common. Each has a default that
assumes the least.

| `latent` | The hidden time courses |
| --- | --- |
| `"idiosyncratic"` (default) | Independent time courses for each participant, common to that person's modalities. |
| `"shared"` | One set of time courses synchronized across participants. |
| `"partial"` | A sum of shared and idiosyncratic time courses with the same loadings and filters. Each part has its own time scale. |

| `cross_modal_coupling` | How the spatial maps tie the modalities together |
| --- | --- |
| `"none"` (default) | Every map is fitted freely. |
| `"within_subject"` | Each person has maps of their own, learned from the other parts of their recordings. Factors that move together more than chance are kept. Features need not match across people. Needs stronger coupling than `"across_subject"`. |
| `"across_subject"` | Keep directions whose cross-modal map repeats across people. Everyone has the same map, learned from the other people, and a strength of their own. Needs the same features in everyone, in every modality, and eight or more people with each modality. |

| `response_delay` | The response of each estimated modality |
| --- | --- |
| `"shared"` (default) | One response for the group. |
| `"partial"` | Each person's lag and scale deviate from the group response, with the spread estimated. |

**Which coupling to use.** If people have the same features and their maps
plausibly repeat, use `"across_subject"`: it pools the maps and finds much
weaker coupling. We added a known response to real resting fMRI (NATVIEW, 21
people). When a quarter of the variance along one map was coupled, the typical
error was 0.03 s with `"across_subject"` and 0.1 s with `"within_subject"`. At
5% it was 0.07 s, while `"within_subject"` found the coupling in 10 of 30
data sets and its delays were unreliable.

`"within_subject"` learns each map from part of a recording and reads out
another part, so the maps must hold for the whole recording. They are learned
at the starting response first, then again at the fitted delays until these
settle. If a recording holds several related signals, the delay belongs to the
one reached from the starting response. To check a delay, move one modality in
time by a known amount and refit: the delay should move by the same amount,
within its interval. `fit.search["relearned"]` tells whether the delays settled.
With eight or more people with each modality its default intervals come from leaving out one
person at a time.

`"across_subject"` does the same with the pooled maps. The screen, its rank
and its p-value use the starting responses. Each pass then moves the starting
responses to the fitted peak delays and learns the maps again there, with that
rank, until the fit returns the delays that its maps were learned at.
`fit.search["relearned"]` has the passes, whether the delays settled, and the
peak delay after each pass. Only the delays move: the maps keep the shape of
the starting responses, as they do for `"within_subject"`. Without
this step a delay stayed part of the way back to the starting response when
features differed in timing: about a fifth of the way in resting EEG and fMRI.

`latent="shared"` and `"partial"` go with `cross_modal_coupling="none"`.
`latent="idiosyncratic"` goes with any coupling. The one further
combination is `latent="shared"` with `"across_subject"`, for shared time
and shared space together.

The default fit links people through parameters. Each person has their
own trajectories, even if several people happen to respond in sync.
The fit uses no temporal alignment between people. The two time-locked
options are explicit reference models for comparison. By default the
model fits one response per modality across participants and factors.
In the partial model, `fit.idiosyncratic_fraction` estimates one fraction of
latent variance across all factors, runs and frequencies. The logit has
a Normal(0, 3) prior. In the other models this fraction is fixed at zero
or one. The partial search includes the two pure models as separate
candidates. This matters because the logit penalty grows without limit
as the fraction approaches either endpoint. The pure fits have no logit
penalty. `fit.latent` names the selected model and `fit.search["requested"]`
records the request. `fit.search["objectives"]` gives the penalized
objectives for comparison. Smaller is better. A winning pure model gives
exactly zero or one, with intervals and reconstruction from that model.
This comparison is a search rule. The scores are not model probabilities.

The search keeps the original start from principal directions projected
through the initial responses. Each pure model also scans the lag grid
used by `WhittleEstimator` (or a scale grid if lag is fixed), then
releases the best grid fit. The idiosyncratic model starts the scan from
each person's own spatial directions. The partial search also starts
from each fitted pure model, with the logit one prior standard deviation
toward that endpoint. This can cost many more optimizations, especially
with wide lag bounds. Reuse the compiled model for repeated fits. The
search checks one-factor signs and restarts a collapsed sign anchor.
Even a lower objective can favor the wrong timing when one view has
strong internal structure or many weak features.

**Shared time and shared space.** With time-locked recordings and
matching features in every modality, `latent="shared"` can be combined
with `cross_modal_coupling="across_subject"`. The spatial screen and the
loading lines are the across-subject ones. The fit then estimates each person's signed amplitudes
for a single drive common to everyone, instead of one drive per
person. Private factors, the partial model and within-subject coupling
are not available with a shared latent.

```python
model = GPAlign(
    n_factors=3,
    responses=responses,
    priors=priors,
    latent="shared",
    cross_modal_coupling="across_subject",
)
```

The screen relates each person's modalities to each other, so it does not
use the time-locking and passes just as well at rest. After the fit, each
person's recordings along the maps are compared with the other people's.
`fit.search["agreement"]` gives the mean correlation and an approximate
p-value for each modality and factor, and a warning says so when people do
not agree in every modality. Anything synchronized across people along the
retained lines enters the shared drive, including a shared artefact.

**Check for a dominant recording.** A shared latent weights each recording
by its loadings over its noise. A broken recording whose features all move
together looks free of noise, and can set everyone's time course alone.
`fit.search["dominant"]` lists people who hold over half of one modality's
weight, and the fit warns about them. Inspect such a recording before you
interpret the fit.

**Align voxels within parcels first.** The experimental
`cross_modal_coupling="across_subject"` screen looks for spatial associations that recur
across people. Every feature space must correspond. If only the parcel
boundaries correspond in one view, you can estimate a rotation inside
each parcel from that view's connectivity.

```python
model = GPAlign(
    n_factors=3,
    responses=responses,
    priors=priors,
    cross_modal_coupling="across_subject",
    within_modality_alignment={"fmri": labels},
)
fit = model.fit(data, uncertainty="none")
info = fit.report()["alignment"]
print(info["reference"], info["iterations"], info["before"], info["after"])
print(info["parcels"])
```

Use one label per feature in native order. Supply a shared vector or a
dictionary keyed by participant if the feature order differs. Parcels
can differ in size. Each label must have the same count in every person
and the layout must stay fixed across runs. Singletons keep their values.
The other modalities still need common feature order, units and polarity.
Leave `align` unset to use the original feature spaces. For large voxel
sets, `uncertainty="none"` avoids the separate, potentially large parameter
covariance calculation.

For each person the alignment centers features within runs, stacks the
runs and measures each voxel's covariance with that person's standardized
parcel means. Use comparable voxel units. The first orthogonal fit uses
the profiles of the first participant sorted by `repr`. Three more use
the mean aligned profiles of the other people. This matches profiles
without comparing time points across people. The same rotations enter
the initial and fitted-response screens. Common and private loadings
and the latent reconstruction use native coordinates. The block for
a participant and label is `fit.alignment.transforms[person][label]`.
Use `fit.alignment.to_aligned(person, values)` for time-by-feature data
and `fit.alignment.to_native(person, loadings)` for feature-by-factor maps.

Agreement is the average cosine between pairs of flattened parcel
profiles, weighted across parcels by size. A parcel's `min_rank` is the
smallest rank of the final profile product across people. A value below
the parcel size means some rotation directions are undetermined.
Agreement can improve even when alignment obscures the coupled signal.
The method assumes the coupled source follows the same spatial change
as the dominant connectivity. Choose whether to align before looking
at the pooled result. Trying both and reporting whichever passes
invalidates the nominal screen threshold.

**Check which kind of coupling the data support.** Several features
of a person can move together within one modality. The individual
latent can spend its capacity on that single view. A large improvement
over the shared model, a fraction near one and sizeable modality shares
can all occur with independent modalities.

```python
from multimodalsrm import evaluate_coupling
from multimodalsrm.gp_align import evaluate_pairing

# For example, two simultaneously recorded views at 1 Hz.
individual = evaluate_pairing(data, "face", "rating", rank=1, max_lag=15)
shared = evaluate_coupling(data, "face", "rating")
print(individual.p, individual.peak_lag, shared.p)
```

- `evaluate_coupling` asks whether different people show a consistent
  cross-modal relation. Shared activity can pass this test even if the
  participant identities do not matter.
- `evaluate_pairing` asks whether the real pairing aligns the views
  better than random assignments of whole people. It needs complete,
  coincident regular clocks, a common sampling rate across runs and
  equal feature counts across people within each modality. Choose
  `rank` and `max_lag` before seeing the results. Each run needs at
  least eight samples and must be longer than the full lag window.
- `model.test_pairing(data)` runs
  that same check against the reference for each estimated target and
  returns a result per target. It uses `rank=n_factors`, ±15 s and
  seed zero. It does not change the fitted parameters. Each p-value
  covers the lag scan for one pair. Account separately for testing
  several pairs or trying several ranks.

Within each view the check smooths over one sample (Gaussian standard
deviation), downweights dominant spatial directions and estimates
`rank` pooled time courses across participants. It removes those
courses from the smoothed observations and whitens the residuals again
with a ridge of 5% of mean feature variance. It then compares patterns
of similarity between separated time points across views. A feature
rotation or an overall change of units leaves this comparison unchanged.

`lag_profile` gives mean matched similarity minus the mean over all
pairings at each shift in `lag_grid`. Runs get equal weight. The test
repeats the maximum over shifts for each reassignment, keeping all runs
of a person together. It enumerates all permutations for up to seven
people. For larger groups it counts the observation and 999 uniform
random permutations. Some matches can remain by chance. Restricting
the randomizations to derangements would invalidate this reference
distribution. `peak_lag` gives the largest excess on the sample grid,
positive when the target is later. It exists even under independence.
A boundary peak leaves the location unresolved.

**Interpretation depends on exchangeability.** Under the null the
target identities must be interchangeable given the reference data.
A person's movement or physiology measured in both views can pass the
test. So can matched traits, recording sites or person-specific strengths
of synchronized signals. Removing group time courses helps with the
last problem, but missing a shared direction can still inflate rejection.
For simultaneous synthetic 1 Hz recordings with 25 people, 504 samples
and 20 and 16 features, 12 null designs gave 3.4–6.8% rejection at 5%
(500 datasets each). With three shared directions, matched gains and
only one direction removed, 35 of 300 rejected. With three removed,
12 of 300 rejected. Check sensitivity on independent recordings.

**When preprocessing varies by person, use a fixed template.** Regressing
the same time courses out of two views leaves a recognizable pattern in
both residuals, even for independent recordings. Shuffling those residuals
can identify the regression design alone. Use the following test in place
of the lag scan. It can also compare different sampling rates.

```python
from multimodalsrm import DilatedDoubleGamma
from multimodalsrm.gp_align import evaluate_pairing

# Pick a response from the reference clock to the target clock in advance.
template = DilatedDoubleGamma()
designs = {
    s: {r: {"face": face_regressors[s][r], "brain": brain_regressors[s][r]} for r in runs}
    for s, runs in data.items()
}
check = evaluate_pairing(data, "face", "brain", template=template, designs=designs)
print(check.p, check.pc_excess, check.ridge_excess, check.groups)

# Equivalently, for a model with reference "face" and one target "brain"
check = model.test_pairing(data, templates={"brain": template}, designs=designs)["brain"]
```

Supply every participant and run (`"run-01"` for short-form data).
Each matrix has one row per sample of that view, with a column per
regressor. Omit a view key for intercept only, or omit `designs` for
intercepts throughout. Use raw inputs or residuals from exactly these
ordinary least squares designs. Include all earlier projections in the
design only if their combined action is accounted for. Unknown filters,
different censoring or designs chosen using the association can invalidate
the test. Design arguments affect only the evidence. The model fits the
observations you supply. With several estimated targets, give a fixed
template for each and correct for multiple tests.

The test sorts IDs by type name and representation and forms adjacent
pairs with a final triple for odd rosters. Fix IDs before analysis.
Within each group and view it removes the combined span of the group's
regressors and an intercept from **every** member. This removes the
specified regressions again under every reassignment and sacrifices
extra directions to keep the comparison fair. A complete, regular
reference clock and common clocks across people within each view are
required. The template filters the reference onto the target clock.
Unsupported endpoints are dropped. Target regression applies on the
retained rows to both predictions and observations.

The first score is the fraction of target energy explained in sample
by the leading time course of the filtered reference. The second
measures normalized overlap across all ridge-weighted directions
(5% of mean feature power). The excesses subtract the mean over
assignments. They describe identity alignment and can be negative.
The test takes the larger standardized excess, repeating that choice
under every reassignment. It weights runs equally and keeps all runs
of a person together. It enumerates up to 65,536 assignments and
otherwise counts the observation and 9,999 uniform draws. With six
people there are only eight assignments, too few to reject at 5%.

Conditional on the designs, at least one view must have exchangeable
residuals within groups given the other. Account for personal motion
in the clock and form in which it occurs. A delayed artefact can survive
contemporaneous regression. Matched signal strengths, sites, arousal
and other personal effects can still give a positive result. A shared
source alone is a separate question for `evaluate_coupling`. Global
regression can affect its block assumptions and reduce power too.
No positive result here establishes physiological origin or peak timing.
Never choose the template from the fitted response on the same data.

In synthetic tests with 17–25 people and 16–100 features the fixed
template test rejected at most 6.8% across 58 null conditions at 5%
(500 or 1,000 draws each). The 95% Wilson interval for that highest
rate was 5.4–8.5%. It detected at least 98.6% of strong individual
signals (500 draws per condition). Regression can still cost substantial
power. At an intermediate signal level with 300 seconds of 10 Hz and
TR 2 s observations, detection fell from 220/300 to 101/300 after
removing unrelated regressors from both views. A negative test after
regression alone cannot localize the original association to a nuisance.

A shared time course can also identify people if each person's strength
is matched across views. With that trait alone, 295/500 synthetic
recordings gave positive tests, compared with 22/500 for independently
assigned strengths. The matched case violates exchangeability. Treat a
positive as evidence for identity alignment only. Even renaming IDs can
change which pairs contribute. In a weak projected signal example it
changed 179/500 decisions. Never try different groupings for significance.

**Timing remains conditional.** A settled interior timing is `"untested"`.
Read the separate pairing result from `model.test_pairing(data)[target]`. Its p-value
never changes the peak status. Check convergence and bounds first. A positive check provides evidence of a pairing effect
of any origin. It cannot validate a kernel peak. Compare the alignment
profile with the fitted delay and investigate discrepancies, clock errors
and nuisance signals before interpreting either. `uncertainty="robust"` measures
roster sensitivity conditional on the recording and selected model.
It cannot capture all recording-level variation or correct model bias.
`uncertainty="none"` skips intervals and the curvature check.


**Reading the report.**

- `explained_variance` gives each factor's fitted signal variance relative
  to observed variance per modality. It uses filtered posterior means and
  averages feature ratios within participants, then participants equally.
  `modality_share` divides each value by its sum across modalities.
  **Share is not coupling.** `total_explained_variance` uses the combined
  fitted signal including cross terms. These are training-fit summaries.
- `synchrony` gives per-factor `shared` and `idiosyncratic` fractions and
  overall `total_shared` and `total_idiosyncratic`. With idiosyncratic latents,
  `fit.idiosyncratic_fraction` is fixed at one by construction. Use the
  report to ask how much synchrony the fitted trajectories exhibit.
- `bands` repeats these summaries and the modality shares for positive
  frequencies below each run's slowest Nyquist. Bands include their
  lower edge and exclude their upper edge. Default cuts are .05 and
  .15 Hz. Each entry's `power` gives one-sided latent power
  by factor, averaged over the represented duration across runs.
  `total_power` is its sum. Divide by
  `report["synchrony"]["power"]` to get fractions of each factor's
  common-band power. Band contributions use full observed variance
  as the denominator. Overall fitted contributions also include
  frequencies unique to faster views. Empty bands have undefined ratios.
- `paths[run]["shared"]` and `paths[run]["idiosyncratic"][person]` are
  time-by-factor posterior means. Add them for a person's total latent.
  An absent component is zero. Use `paths[run]["times"]` for the fine
  grid. Reconstruction uses an untapered periodic window. Treat edges
  and interpolation beyond an observed bandwidth with care.

**How post-fit synchrony works.** With idiosyncratic latents the report aligns
signs or orthogonal factor rotations after fitting. For each six-bin
group it uses the other frequencies, excluding one more bin on each
side. It projects the leading eigenvectors of the across-person
coefficient Gram matrix onto orthogonal frames, then orders the axes
by pooled loading energy. The report estimates shared power from
different people's cross-products and total power from their individual
energies. It corrects for attenuation of the reconstructed signals,
including contributions from frequencies folded together by sampling.
This assumes comparable synchrony across aliases and a stable
orientation across frequency. Weak reconstructions, tied directions
and different underlying spectra can make the estimate unreliable.
The fractions can fall outside [0, 1]. Without another person or
frequencies to orient the comparison, synchrony is undefined.

For plots, multiply individual trajectories on the right by
`report["rotation"][person]`, the orientation from all frequencies.
Factor identities can change when bins are excluded. Prefer the
totals in that case. The reference models use a single
`report["rotation"]` matrix. They report ratios of fitted component
powers including posterior uncertainty, ignoring the conditional
cross term. The partial model orders directions by synchrony after
diagonalizing excess shared power. A shared-only fit has shared
fraction one by definition.

**Time scales.** You do not need to say how fast the latent varies.
`GPAlign` learns it: shared and idiosyncratic latents mix a short and a
long time scale with learned shares, and the partial model learns one for
the shared part and one for each person's own part. `summary()` prints
them. To choose otherwise, use `length_scale`:

| `length_scale` | Time scales |
| --- | --- |
| left out (default) | several, learned |
| `3.0`, or any number of seconds | one, fixed. 3.0 is the model of releases up to 0.4.1 |
| `"single"` | one, learned |
| `Prior.uniform(lo, hi)` | one, learned on your range |

The default is there because a wrong time scale biases the delay. In
simulation (a haemodynamic response peaking at 6.5 s, 12 people, 147 s,
20 datasets), a slow latent of 10 s fitted at a fixed 3 s came out 0.32 s
early, with 95% intervals that held the truth in 45% of datasets. The
default was 0.07 s late, with 90%. One learned time scale does as well for
such a latent, but not when a latent mixes fast and slow activity: with 1 s
and 10 s parts and 24 people it was 0.16 s early (55%), and the default
within 0.01 s (75%).

Short records of slow activity remain the hardest case. At 147 s a 10 s
latent came out 0.19 s late with 6 people and 0.07 to 0.09 s with 12 to
24, and 0.02 s at 294 s.

A slow latent also says little about a response's shape, so its peak then
rests partly on the shape you start from. In simulation (12 people, 300 s,
20 datasets) with a 10 s latent and a pupil response broader than the
starting one, the pupil peak came out 0.14 s late, with 95% intervals that
held the truth in 80% of datasets. The average delay hardly depends on that shape: in
60 such datasets it came out 0.01 s late, and its intervals held the truth in
95%. If you know the response in your recordings, pass it as a `Response`.

For the partial model, separate time scales keep the split between shared
and own activity from being misplaced. With half the variance in each part
(12 people, 294 s, 20 datasets), a slow shared part and fast own parts gave
an `idiosyncratic_fraction` of 0.95 with one fixed time scale and 0.59 by
default, and the reverse 0.04 and 0.49. The fraction is the own part's share
of total latent variance. `report()` gives the share by frequency band.

`fit.spectrum` holds the fitted `"lengths"` in seconds, their
`"variances"` (shares), the `"ranges"` they were learned on and the names
of the `"parts"`. By default the ranges are 0.75 to 3 s and 3 to 24 s, and
0.75 to 12 s for each part of the partial model. They shift up when the
fastest sampling interval or a wide Gaussian response cannot resolve such
short lengths. A length that ends at an edge of its range is marked in
`summary()` and listed in `fit.search["bounds"]`. Read the two lengths as a
description of the latent's power, not as two sources. All factors share
them, and `fit_conditional()` fixes one (`length_scale`, or 3 s).

**Fit time.** Seconds for one fit on one laptop (one factor, one run):

| Recording | `length_scale=3.0` | default |
| --- | --- | --- |
| EEG and fMRI, 150 s, 6 people | 6 | 8 |
| EEG and fMRI, 300 s, 12 people | 9 | 16 |
| EEG and fMRI, 1200 s, 12 people | 33 | 54 |
| the same 300 s, `latent="partial"` | 22 | 39 |
| EEG, skin conductance and fMRI, 300 s, 12 people | 45 | 53 |
| EEG, pupil, skin conductance and fMRI, 300 s, 12 people | 74 | 93 |

The search runs with one fixed time scale and learns the time scales at the
end, starting from both the fitted and the initial responses.

**Synchrony cannot identify a source.** A synchronized nuisance alone can
produce stronger intersubject correlation than a partly shared neural
signal. Agreement across models does not establish a neural delay.

#### How many directions reach both views?

The likelihood can improve by fitting activity confined to one view.
For a pair with a fixed reference and at least three people, use
`model.select_rank(data)` **before** choosing the number of common factors.
This is an exploratory comparison of zero, one and two directions.
It takes the same individual-drive model and data as `fit()`. The
maximum rank screened is independent of the `n_factors` argument.

`choice = model.select_rank(data)` returns the suggested `choice.rank`,
the predictive log gain over independent relative phase in
`choice.scores[rank][person]` and the full-roster PC indices in
`choice.directions[rank]`. Indices start at zero, reference first.
Rank two uses each index and its successor. The additional
`"rotated"` entries describe one common direction allowed to turn
within an adjacent pair in each view. A zero recommendation means
there was too little predictive gain to choose a common factor.
For a positive recommendation, compare fits with that many factors
and neighboring counts, especially if the proposed directions are
far down either PC list. The screen does not change `n_factors` or
constrain the loading maps.

The score holds out one person at a time, keeping every run intact.
Each person's own principal components use only information within
each view. On the remaining roster the procedure chooses a pair
from the first six directions per view, a lag across the configured
bounds and a phase concentration. It also considers adjacent pairs
containing those directions. It scores the held person's relative
phase with the initial response shapes, integrating over sign or
two-dimensional orientation. The comparison uses a working circular
density at common positive frequencies. Power confined to one view
does not itself earn a gain. Each comparison requires an average
gain above 1.64 participant standard errors. Either one-direction
model can beat independence. Rank two must beat independence and
both one-direction alternatives. This guards against counting a
single direction between two PCs as two factors.

The margin is a selection heuristic. The training rosters overlap,
frequency bins can be dependent and similar components can exchange
places across people. Weak or varying maps and different personal
responses can mislead the search. Adding a factor can still degrade
personal estimates when private structure is strong. Either a
synchronized source or a personal nuisance reaching both views can score well. Use the
separate pairing test for a claim about participant identity.

#### Learning personal responses

For one free Gaussian or `DilatedDoubleGamma` target, use
`response_delay="partial"` with idiosyncratic latents. Keep the reference
and all other responses fixed. Free only lag and a positive scale
(Gaussian width or HRF peak scale). Supply finite bounds with a
strictly positive minimum scale. Leave the `Response` objects at their
usual sharing setting. The `response_delay` option belongs to `GPAlign`.

```python
model = GPAlign(
    n_factors=1,
    reference="eeg",
    responses=responses,
    priors=priors,
    response_delay="partial",
)
fit = model.fit(data, uncertainty="robust")
group = fit.peak_delay["fmri"]
group_interval = group.interval(0.95)
person = next(iter(data))
personal = fit.individual_peak_delay[person]["fmri"]
personal_interval = personal.interval(0.95)
spread = fit.spread["fmri"]
```

The initial common fit supplies maps, private noise and the latent
spectrum. Holding those estimates fixed, the estimator evaluates each
person's full Whittle likelihood on a grid in lag and log scale.
Each coordinate has a Gaussian distribution around its population
center, truncated at the supplied bounds. The group center uses
the supplied filter priors. Each SD has a 65% prior probability of
exact pooling, with the remaining probability approximating a
half-normal on seven positive values. The half-normal scales are
0.6 s and 0.22 log units. The largest SDs considered are 1.4 s and
0.40 log units. These experimental priors favor a common response
when the evidence for variation is weak. Small spreads can be
underestimated.

The estimator integrates over personal responses, group centers and
both spreads. `fit.spread` gives posterior mean SDs in `lag` and
`log_scale`. `fit.zero_probability` gives their probabilities of
exact pooling. `fit.kernels` and `fit.peak_delay` describe the group
center, evaluated at mean lag and exponentiated mean log scale.
This peak can differ from the average personal peak.
`fit.individual_kernels` and `fit.individual_peak_delay` use the same
convention per person. Reconstruction and reporting use the personal
filters. The objective, search, parameter vector `x` and bound checks
describe the initial common fit. Hierarchical fits skip the full
Hessian check. Check the initial search status before using either
the population or the personal responses.

Group and personal intervals use local propagation of the conditional
posterior covariance. With `uncertainty="robust"` the group interval uses the
sensitivity of the integrated group center to participant weights and
a Student t quantile. Personal intervals remain conditional posterior
approximations. These intervals omit first-fit nuisance uncertainty
and can be too narrow. Very sharp or boundary solutions can be
sensitive to quadrature. Compare with `response_delay="shared"`, the default,
especially for width, weak maps or activity specific to one view.
The conditional parcel regression only supports `response_delay="shared"`.


#### Timing with many weak parcels

With only a few minutes per person, fitting a separate loading for each
parcel can reward a response that fits accidental correlations. Adding
people adds more loadings too. If the main question is **peak timing** and
one strong direction in the fast recording is plausible, try the experimental
conditional fit alongside the full model.

```python
from multimodalsrm import Identity, Response
from multimodalsrm.bayesian import BayesianPriors, Prior, hrf_priors
from multimodalsrm.gp_align import GPAlign

responses = {"eeg": Response(Identity(), estimate=False), "fmri": Response.hrf()}
model = GPAlign(
    n_factors=1,
    responses=responses,
    reference="eeg",
    priors=BayesianPriors(noise=Prior.lognormal(0, 1), filters=hrf_priors(responses)),
    latent="idiosyncratic",
    noise="diag_ou",
    length_scale=1.5,
)
result = model.fit_conditional(data, uncertainty="robust")
print(result.peak_delay, result.peak_delay.interval(0.95))
```

Use a single complete run with matching participant clocks and at least two
channels per view. Each view needs the same channel count across people.
The slow sampling interval must be a whole multiple of the fast one. Use
a fixed Identity reference and free only onset and common scale in the HRF.

The regression takes each person's first fast principal component and
filters it using a fixed GP length scale (3 s unless `length_scale` is a
number; a `Prior` raises) and a noise spectrum estimated from
the other components. It estimates first-order autocorrelation per person
and view, filters the predictor through each candidate response and
normalizes it after whitening. It integrates over independent Gaussian
parcel loadings with one variance learned from the data. No common map
is required. Only the response priors enter this fit. It returns timing
and a kernel, without latent paths or a synchrony estimate.

`loading_weight` is the fraction of an unregularized parcel coefficient
retained after shrinkage. At zero the result has no kernel or delay.
**A positive weight provides no test of coupling.** In simulations with
independent modalities, 1,575 of 1,920 fits still returned a finite peak.
Interior estimates remain `"untested"`. Check that the fast component is
reproducible and examine motion and other shared artefacts before
interpreting any delay.

Both interval choices condition on the estimated predictor and noise.
For 22 simulated participants with a single weak drive, 10 or 30 fast
channels at 10 Hz and 400 parcels every 2.1 s, peak RMSE was 0.59 s
over 258 s and 0.25 s over 600 s. Participant intervals covered the
true peak in 224/240 and 228/240 fits respectively. The corresponding
curvature intervals covered in 210/240 and 221/240. These results assume
the right response family and independent sensor noise across channels.
Neither interval accounts for bias when another source drives both views.


### Estimating shared responses in the frequency domain

In the alternating fit, the latent and a wider response can both explain smooth signals. The fitted widths depend on `latent_timescale` and on the product `latent_ridge * loading_ridge`, because the latent and loadings trade scale. Increasing regularisation can move the squared-width difference **in either direction**, depending on the latent spectrum.

For timing, we recommend estimating shared kernels first with `estimate_responses`. It reads relative delay from phase and relative smoothing from attenuation across frequencies. It profiles out the latent power at each frequency. The spectral objective has no direct latent penalty, but a small dependence on regularisation remains through the cross-fitted loadings. Use the same training fold for both steps and repeat both steps in each validation split.

```python
from multimodalsrm import Gamma, Gaussian, MultimodalSRM, Response, estimate_responses

responses = {
    "face": Response(Gaussian(1.0, 0.0), estimate=False),  # the reference
    "rating": Response(Gaussian(2.0, 0.0), bounds={"lag": (-10, 10), "width": (0.2, 15)}),
    "bold": Response(
        Gamma(4.0, 2.0, 0.0), fixed={"lag": 0.0}, bounds={"shape": (1, 20), "scale": (0.1, 10)}
    ),
}
model = MultimodalSRM(n_factors=3, latent_dt=1.0, responses=responses)
result = estimate_responses(model, training, noise_bands=4, coupling="blocks")
print(result.summary())  # inspect the timing and tests before proceeding
fitted = model.set_params(responses=result.fixed_responses(model.responses)).fit(training)
```

The Gaussian rating delay can be checked directly. The Gamma response for `bold` can be timing compatible while its physical peak remains exploratory. `fixed_responses` preserves the configuration and fixes every kernel at its value in `result.kernels`. The final call updates `model` in place. Setting `init="spectral"` alone still lets the alternating fit change free responses.

Each estimated modality `m` has three `SpectralTiming` results relative to `result.reference`.

| Quantity | Definition |
| --- | --- |
| `result.peak_delay[m]` | Time of the largest positive response minus the reference peak time, in timestamp units. For a causal kernel this can differ from the onset. |
| `result.squared_width_difference[m]` | `d = spread(m)² − spread(reference)²`, in squared timestamp units. Spread is the standard deviation of time weighted by the absolute kernel on 8,193 equally spaced support points, zero for Identity. This also covers Gamma, DoubleGamma, DilatedDoubleGamma and BatemanSCR. For Gaussians it agrees with the width parameter up to support truncation and quadrature. |
| `result.relative_width[m]` | `sign(d) * sqrt(abs(d))` in timestamp units. A negative value means the estimated response is narrower. |

Each has a `value`, a `status` and a standard error `se` that defaults to NaN. Read the timing's status separately from `result.status`. In order of precedence, an unsettled final search gives `"not converged"`, a parameter of that modality in `result.at_bounds` gives `"at bound"`, and skipping the coupling test gives `"untested"`. With `coupling="blocks"` use the [delay checks](#evidence-for-a-fitted-delay). With legacy surrogates the p-value alone decides the remaining cases at 0.05. The summary brackets timing that has yet to be established.

**Participant jackknife.** With at least three participants, use `estimate_responses(model, training, jackknife=True)` to get standard errors such as `result.peak_delay["rating"].se`. Each refit omits one participant across all runs and modalities, starts at the full-data estimate and repeats all rounds of cross-fitting. It skips the lag grid and the coupling test. The full-data estimates and timing status stay the same.

`result.jackknife` is `None` by default. When requested, it and `summary()` report `usable` and `failed` counts. A refit is excluded if a round ends with a non-finite objective or gradient, or if the omission removes an entire modality. Usable fits include finite early stops and fits at a response bound. The counts `unsettled` and `at_bounds` flag these cases. For each quantity, the standard error is `sqrt((n - 1) / n * sum((value - mean) ** 2))` over the `n` usable refits, or NaN if fewer than three remain. These errors describe variation across participants conditional on the shared signal. Like the participant-robust Whittle errors, they cannot capture recording-level variation shared by all participants. They do not establish coupling.

| Point | Detail |
| --- | --- |
| A reference is required | At least one modality must have a fixed response. Only responses relative to it are identified: with two Gaussian responses the data determine the lag difference and the difference of squared widths, so the reported width depends on the width you give the reference. |
| Check `result.peak_delay[m].status` | Overall `result.status == "tested"` indicates that a test was requested. A pair can still lack usable data. Read `result.coupling_results[m]` for block evidence. |
| Choosing among lag starts | The response fit and the legacy test (data and surrogates) choose the lowest objective among starts with a finite objective and gradient. An unsettled start can win. If all starts fail, `search["failed"]` is true and the estimate is unusable. |
| Check `search` and `notes` | `search["stop"]` records how the final response search ended (`"converged"`, `"budget"`, `"line search"` or `"non-finite"`). A finite endpoint can settle on a small gradient even after an early stop. An unsettled final search takes precedence with `status="not converged"`. Notes flag problems in earlier rounds too. |
| Check the legacy test fits | In `coupling[modality]`, `search` describes the separate search on the data. `surrogates` counts usable fits, `unsettled` counts early stops among them that did not settle, and `nonfinite` counts fits excluded for a non-finite objective or gradient. If the data search failed or no usable surrogates remain, `p_value` and `z` are `NaN`. |
| Loadings and responses use different halves | Each run is split in two; loadings are fitted on one half and the response is estimated on the other, both ways. Without this, loadings fitted under an assumed lag carry that lag into the estimate when a modality's shared signal is weak. Each half therefore needs enough data for a fit. |
| `noise_bands` | Lets each modality's noise level differ across frequency bands. Use a few bands when noise is autocorrelated, as in smoothed or imputed series. One band assumes white noise. |
| `n_jobs` | `estimate_responses(..., n_jobs=8)` runs surrogate fits and participant jackknife refits in eight worker processes (`-1` for every core). |
| Low-feature modalities | A modality may have fewer features than the model has factors (one skin-conductance channel with three factors, for example). Features are modelled directly, so such a modality is one more set of equations. |
| Three free parameters | When onset, shape and scale are all free (a `Gamma` or `BatemanSCR` with nothing fixed), they trade against each other. Compare `result.peak_delay[m]` relative to the reference. The peak can be better determined than the individual parameters. |
| Limits | Estimated responses must be shared across participants (`pooling="shared"`); participant-specific responses stay with `fit`. Missing samples are replaced by the feature mean. |

#### Timing and held-out prediction in simulations

We compared the two workflows on 20 paired seeds (2000–2019), with ten participants, two factors, 20 fast and 16 slow features and 500 s at 1 Hz per run. We fixed the true fast Gaussian and estimated the slow Gaussian from width 2 s and lag 0 s, with width bounds 0.05–20 s and lag bounds ±10 s. We used a 1 s latent grid, one hybrid start, `loading_ridge=0.001`, `tol=1e-6` and up to 300 iterations. Light and heavy settings used `(latent_timescale, latent_ridge)` of (2 s, 0.01) and (8 s, 1). We kept all estimates, with no coupling test in this comparison.

The entries are mean Gaussian squared-width differences in s², from light to heavy. Signal fractions were 30% and 60% except in F (5% and 50%). Latents were Matérn-3/2 processes with the indicated length scales.

| Cell | Widths and lag difference (s) | Latent scale (s) | True d | Alternating | Spectral then fixed |
| --- | --- | --- | --- | --- | --- |
| B | 1, 4 and 3 | 4 | 15 | 14.696 → 11.215 | 14.938 → 14.965 |
| C | 2, 2 and 0 | 4 | 0 | −0.289 → 2.656 | 0.016 → 0.023 |
| F | 1, 2 and −1.5 | equal mixture of 4/3 and 12 | 3 | 2.564 → 10.537 | 3.067 → 3.065 |
| S | 1, 4 and 3 | 12 | 15 | 16.327 → 22.508 | 14.846 → 14.875 |

Mean spectral d changed by at most 0.03 s². Lag RMSE was at most 0.11 s for either workflow. Better width estimates did **not** guarantee better prediction. We predicted the slow modality from fast data alone on an independent run with the same participant maps. Under heavy regularisation, mean held-out R² in F was 0.350 for alternating fitting, 0.297 for spectral then fixed and 0.297 for the true kernels fixed. In S it was 0.581, 0.583 and 0.583. Choose regularisation separately by held-out prediction.

Earlier simulation checks averaged 12 datasets per row (8 to 10 participants, 300 to 400 s).

| Check | Result |
| --- | --- |
| Difference of squared widths (true 15, fixed reference) at `latent_ridge` 0.01, 0.1, 1 with `latent_timescale` 2, 4, 8 s | 14.89, 14.88, 14.95 |
| Lag (true 3 s) at the same settings | 3.00 each time |
| `Gamma` response sampled every 2 s (true shape 6, scale 1) | shape 5.90, scale 1.03 |
| One-feature modality with two or three factors, Gaussian (true width 3, lag 2) | width 2.96 and 2.93, lag 1.97 and 1.96 |
| One-feature modality, `Gamma` (true shape 3, scale 1.5) | shape 3.13, scale 1.44 |
| `DoubleGamma` sampled every 2 s (true peak delay 5.00 s) | 5.00 |
| `BatemanSCR` with one feature (true peak delay 2.33 s) | 2.38 |

In an earlier set of simulations with the same true values, `fit` returned differences of squared widths of 14.7, 13.1 and 11.2 at the three penalty settings, a width of 0.30 to 0.32 for the one-feature Gaussian, and a shape at its upper bound for the one-feature `Gamma`.

A window mixes neighbouring frequencies, so on a short recording a wide response looks more attenuated than it is and its width comes out too narrow. Each modality's response is therefore taken as the part of its windowed signal that is coherent with the windowed latent, with the latent's spectrum fitted from the previous round. Lags do not change. Width bias for a true width of 4 s, over 200 simulated datasets per length:

| Recording length | Without the correction | With it |
| --- | --- | --- |
| 600 s | −0.02 | 0.00 |
| 300 s | −0.11 | −0.04 |
| 200 s | −0.24 | −0.08 |

The legacy coupling test used 40 surrogates and `p <= 0.05` (nominal rate 4.9%).

| Simulated data | Reached `p <= 0.05` |
| --- | --- |
| Uncoupled, two modalities | 131 of 2,400 (5.5%) |
| Uncoupled, one-feature modality | 9 of 200 (4.5%) |
| Uncoupled, estimated response started at a 3 s lag | 12 of 300 (4.0%) |
| Coupled, 0.5% shared variance | 78 of 100 |
| Coupled, 1% shared variance | 100 of 100 |
| Coupled, one-feature modality with 2% shared variance | 31 of 35 |

Each surrogate randomizes both halves of every run and re-pairs each half's loadings to its surrogate, because loadings fitted on one half pair the modalities' factors by that half's chance agreement. The test is not calibrated for more than two factors, more than three modalities, several runs, or participants missing a modality; it runs in those cases, but its false-positive rate there is unmeasured. For participant-specific lags in a weak modality, `fit` with `pooling="partial"` was 10 to 30% more accurate than a frequency-domain variant, which is why that case is not offered here. On the one empirical recording tried (facial action units and continuous ratings), an earlier version of the test found no coupling; it has not been rerun.

## Edge observations and response support

A response reads the latent over its **support envelope**: every lag its bounds allow, plus the response's full tail. Near the start or end of a run that envelope reaches outside the run. The two settings correspond to the modes of a convolution:

| `edge_observations` | Convolution mode | What is scored | Reported latent |
| --- | --- | --- | --- |
| `"include"` (default) | "same" | Every observation in the run | The run, on its own grid |
| `"exclude"` | "valid" | Only observations whose envelope lies inside the run | The run, on its own grid |

How `"include"` works:

- **R-MSRM** extends each latent grid before and after its run by the envelope's reach, in whole grid cells, fits with that longer latent, and then drops the extension. `training_latents_`, `population_latents_` and `infer_latent` cover the run only, on the same grid as `"exclude"`. `run_grids_` keeps the extended solve grid and `edge_reach_` records the reach.
- **GP-MSRM** simply does not exclude: the latent process is stationary and already defined outside the run. Dense, grouped and state-space algebra agree with one another on edge observations, so the default `"auto"` includes for all three. Spectral algebra represents the latent on the padded run only, so a response reaching past the padding would read an extrapolated latent; `"auto"` excludes there and `"include"` is rejected.

Unlike a convolution, the padding is not zeros. It is latent that the model estimates from the edge observations and the smoothness penalty alone, so rows near the start of a run rest on less information than interior rows and are predicted less well. In synthetic recordings with a 25 s causal response, held-out error on rows that both settings predict was the same or slightly lower with `"include"`, and the rows only `"include"` predicts had about three times the interior error, still far below predicting the mean.

`"exclude"` costs more as responses lengthen, lag bounds widen and runs shorten:

| Response (default bounds) | Envelope | Rows scored by `"exclude"` in a 60 s run | 120 s | 300 s |
| --- | --- | --- | --- | --- |
| Gaussian, width 1.2 fixed, lag free ± 2 | (−9.2, 9.2) s | 69% | 84% | 94% |
| Gaussian, width 1.2 and lag free | (−12.8, 12.8) s | 57% | 79% | 91% |
| Gamma(3, 1), shape fixed, scale and lag free | (−2, 38.3) s | 33% | 66% | 87% |
| DoubleGamma, fixed | (0, 49.4) s | 18% | 59% | 84% |
| BatemanSCR, fixed | (0, 90) s | 0% | 25% | 70% |

Narrow lag bounds remain worthwhile under either setting: they shrink the envelope, and with it the latent R-MSRM must estimate outside the run. Use `"exclude"` to reproduce fits made before this option existed, or when only fully supported observations should inform the fit. Saved models keep the setting they were fitted with, and `model.configuration_` records it.

## GP-MSRM settings

Import `BayesianMultimodalSRM`, `BayesianPriors`, and `Prior` from `multimodalsrm.bayesian`. The GP consumes supplied units without internal standardization. Set `JAX_ENABLE_X64=true` before starting Python/JAX for fitting.

| Arguments (defaults) | Choice and interpretation |
| --- | --- |
| `priors` required | `BayesianPriors(noise=..., loading_sd=..., offset_sd=..., filters=...)`. Noise is **variance**. Filter priors map modality names to free parameter names. |
| `n_factors=1` | Number of factors; multifactor posterior fits require explicit training `factor_anchors`. |
| `responses=None` | Fixed Identity by default. Explicit responses must use `pooling="shared"`; GP priors go in `BayesianPriors`, not `Response.prior` or `lag_prior`. |
| `length_scale=3.0` | Positive fixed Matérn-3/2 timescale, or a `Prior` with finite positive bounds to learn one common timescale in supported dense/grouped workflows. GP variance stays one. No alternative latent covariance family selector exists. |
| `inference="map"` | MAP point estimate by default. Choose `"posterior"` explicitly to also draw parameters with NUTS, which is experimental and can take hours on full recordings. Sampling and MAP optimize/use the same physical parameter density, with the latent GP marginalized. |
| `linear_algebra="dense"` | `"grouped"` reduces repeated modality/time functionals without changing the modeled likelihood. `"state_space"` is opt-in MAP with response restrictions. `"spectral"` is an explicit finite-basis approximation. See the [support matrix](capabilities.md#estimation-and-numerical-backends). |
| `anchor=None`, `factor_anchors=None` | Training feature tuples `(participant, modality, feature_index)` define reporting orientation. Multifactor anchors contain one tuple per factor. They do not establish physiological timing. |
| `reference_modality=None` | Optional modality with a fixed lag to report other lags against. A reporting convention only: it does not change the likelihood, and `timing_report(reference=...)` can use any modality after fitting. Without it, an existing fixed lag is used if available; all-free lags need proper priors. |
| `search=None`, `sampler=None` | Use default `SearchConfig()` and `SamplerConfig()`; see below. |
| `sample_blocks=None` | Full target by default. A nonempty unique subset of `"filter"`, `"loading"`, `"offset"`, `"noise"`, `"gp"` samples conditional on remaining parameters; this is not the full posterior. |
| `random_state=0` | Reproducibility seed, or `None`. |
| `edge_observations="auto"` | `"include"` scores every observation in a run; `"exclude"` only those whose response support envelope lies inside it. `"auto"` includes for dense, grouped and state-space algebra and excludes for spectral algebra, where `"include"` is not supported. The resolved choice is `edge_observations_`. See [edge observations](#edge-observations-and-response-support). |
| `max_observations=800` | Per-run size guard on what the backend factorizes: eligible scalars for dense and spectral algebra, exact modality/time nodes times factors for grouped algebra, and nodes for grouped state-space filtering. Run baselines, correlated noise and noise priors admitting zero keep the scalar count. Raising it permits a larger problem but does not guarantee feasible runtime. |
| `covariance_tolerance=1e-7` | Error tolerance for supported analytic/response approximation checks. Does **not** certify response quadrature or spectral accuracy. |
| `response_quadrature_order=None` | Explicit integer order 8–1024 per panel for dense/grouped structured response integrals. Needed for Gamma, DoubleGamma, DilatedDoubleGamma and BatemanSCR on those paths. Compare orders for numerical qualification. |
| `state_space_gaussian="auto"` | Also `"rational"` or `"laguerre"`; selects a Gaussian response approximation for state-space MAP. |
| `spectral=None` | `SpectralConfig(rank=..., padding=...)` is required only for `linear_algebra="spectral"`. Padding is per side in timestamp units; rank/padding need joint accuracy checks. |
| `run_baseline_sd=None` | Optional fixed per-modality Gaussian run-offset prior SDs. These are marginalized observation offsets, not private latent trajectories. Outside the full posterior workflow. |
| `noise_timescales=None` | Optional fixed per-modality OU residual timescales for dense/grouped MAP, without run baselines. Distinct from the shared latent timescale and response width. |

Fixed- and learned-response state-space filtering and smoothing automatically group exactly matching modality/time observations when noise support is strictly positive. This is separate from selecting `linear_algebra="grouped"`; no new switch is needed. See [grouped state-space computation](grouped-state-space.md).

### Search and sampling

[Exact defaults and signatures](api/configuration.md) are generated from source.

| Object | Main choices | Interpretation |
| --- | --- | --- |
| `SearchConfig` | `starts=16`, `maxiter=1200`, `n_jobs=1` | Independent MAP starts; positive thread count. |
| `SearchConfig` | `ftol=1e-12`, `gtol=1e-6`, `physical_gradient_tolerance=1e-3`, `relative_gradient_tolerance=1e-6` | Objective/optimizer stopping and physical-gradient diagnostic thresholds. A MAP point passes when its largest projected gradient meets the absolute limit or the relative limit times `abs(objective)`; `relative_gradient_tolerance=0` keeps the absolute gate only. |
| `SearchConfig` | `refine_maxiter=0`, `polish_max_parameters=256` | Optional serial refinement budget and dimension limit for polishing. |
| `SearchConfig` | `conditioning="none"` or `"diagonal"` | Optional coordinate scaling for supported full multifactor dense/grouped MAP targets. |
| `SamplerConfig` | `chains=4`, `warmup=1000`, `draws=1200` | Chain count, warmup transitions, retained draws per chain. These are budgets, not convergence guarantees. |
| `SamplerConfig` | `target_accept=0.99`, `max_tree_depth=10` | NUTS adaptation target and trajectory limit. |
| `SamplerConfig` | `chain_method="sequential"` | Also `"parallel"` or `"vectorized"`; execution choice subject to available devices/runtime. |
| `SamplerConfig` | `mass_matrix="dense"`, `max_dense_parameters=1024` | Dense or diagonal metric and dense-metric capacity guard. |
| `SamplerConfig` | `start_objective_window=5.0`, `start_jitter=0.08` | Selection/jitter of sampling starting points. |
| `SamplerConfig` | `orientation_refresh="none"` or `"haar"` | Optional common rotation/reflection refresh for supported full multifactor targets with isotropic unbounded Gaussian loading priors. |

`SearchConfig(r_init=True)` opts in to seeding the first MAP restart from a bounded R-MSRM fit; the default `r_init=False` keeps the historical start. See the [GP-MSRM installation example](getting-started.md#gp-msrm-example).

### A GP MAP configuration with a learned Gaussian lag

This creates a configuration; it does not fit data. Prior scales below are illustrative and must be chosen in the supplied measurement units.

```python
from multimodalsrm import Gaussian, Identity, Response
from multimodalsrm.bayesian import BayesianMultimodalSRM, BayesianPriors, Prior

responses = {
    "rating": Response(Identity(), estimate=False, pooling="shared"),
    "fmri": Response(
        Gaussian(width=1.0, lag=2.0),
        pooling="shared",
        estimate=True,
        fixed={"width": 1.0},
        bounds={"lag": (0.0, 5.0)},
    ),
}
model = BayesianMultimodalSRM(
    n_factors=1,
    inference="map",
    linear_algebra="grouped",
    responses=responses,
    length_scale=3.0,
    priors=BayesianPriors(
        noise=Prior.lognormal(-2.0, 0.7),
        loading_sd=1.0,
        offset_sd=1.0,
        filters={"fmri": {"lag": Prior.normal(2.0, 1.0)}},
    ),
)
```

The `Response` bounds truncate and renormalize the corresponding GP filter prior. See [tutorials](tutorials.md) for runnable fits and [temporal kernels](temporal-kernels.md) for fixed, lag-only and shape-learning examples.

## Methods: which operation do I need?

| Task | R-MSRM | GP-MSRM |
| --- | --- | --- |
| Train parameters | `fit(data)` | `fit(data)`; MAP unless `inference="posterior"` |
| Infer shared latent signal | `infer_latent(data, times=...)` | `infer_latent(times=...)` on fitted/conditioned model; returns marginal moments/mixtures |
| Predict excluded targets | `predict(data, targets=..., source="within"/"across"/"both")` | `condition(donors, targets=..., mode="frozen")` for MAP, then `predict(times=...)` |
| Jointly update a posterior with new runs | Not a posterior method | `condition(..., mode="joint")`; **joint is the default**, and repeated calls replace the donor batch |
| Calibrate a new participant | `calibrate(data, reference=...)` | MAP `calibrate(...)` or supported joint `calibrate_posterior(...)` |
| Decode each participant independently | Select R donor source for prediction | `transform(data, times=...)` for MAP; `condition_participants(...)` for supported posterior updates |
| Draw a joint latent trajectory | Not available | `sample_latent(...)`; request all correlated query times in one call |
| Estimate shared response timing quickly | `timing_report` after `fit` | `whittle_estimate(data, ...)`, a frequency-domain approximation with a coupling test ([details](#fast-frequency-domain-estimation-of-gp-response-timing)) |
| Report relative response timing | `timing_report(reference=None)` | `timing_report(reference=None)`; MAP fits can add model-based (Laplace) lag standard errors with `uncertainty="laplace"`, which are too narrow under misspecification and exclude widths ([details](#model-based-standard-errors-for-gp-lags)) |
| Inspect response curves | `kernel(...)`, `plot_kernels(...)` | Consult fitted parameters and posterior summaries; R inspection methods are not shared GP methods |

[Full method signatures](api/estimators.md) include progress, query and calibration options. Consult the [capability guide](capabilities.md) before combining advanced options. A finite objective, narrow interval or successful call does not establish convergence or recovery.
