# Changelog

All notable changes to `multimodalsrm` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.10] — 2027-01-01

### Fixed

- **`"across_subject"` maps follow the fitted delays and no longer the fitted
  shape.** Since 0.4.9 the pooled maps were learned again at the whole fitted
  response. With a response whose shape is learned, such as
  `Response.hrf(free_ratio=True)`, the maps and the shape could then feed each
  other. In resting EEG and fMRI (NATVIEW, 21 people) the undershoot ratio ran
  to its bound and the peak delay moved from 5.2 s to 4.3 s; in one film
  recording the passes alternated between 4.1 s and 6.6 s for 20 passes and
  the fit still recorded the delays as settled. Each pass now moves the
  starting responses to the fitted peak delays and keeps their shape, as
  `"within_subject"` does, with half the step after a turn back. The delays
  count as settled when the fit returns the delays that its maps were learned
  at. The same recordings give 5.23 s to 5.24 s from three starting onsets,
  the film recording settles in two passes at 5.39 s, and every end point has
  a lower objective than in 0.4.9. Fits with the default fixed undershoot
  change little: the resting peak delay stays at 5.03 s and a 2.1 s move of
  the fMRI is recovered as 2.1 s.

## [0.4.9] — 2027-01-01

### Added

- **`GPAlign` accepts one modality.** With `latent="shared"` or `"partial"` and
  a fixed response such as `"identity"`, a single modality is aligned across
  people through the time course they share, each person with maps of their
  own. There is no delay to learn, so `peak_delay` and `mean_delay` are empty
  and no uncertainty is computed. `latent="idiosyncratic"`, a learned response,
  `cross_modal_coupling`, `response_delay="partial"` and `private=` still need
  two or more modalities and say so.

### Fixed

- **`"across_subject"` delays no longer lean toward the starting response.**
  The pooled maps were learned at the starting responses and then held. A map
  learned through a response favours the features whose timing fits it, so
  where features differed in timing the fitted delay stayed part of the way
  back to the start. In resting EEG and fMRI (NATVIEW, 21 people) the peak
  delay ran from 4.63 s to 5.64 s over starting onsets 4 s apart, and moving
  one modality by 2.1 s moved the delay by 1.5 to 1.7 s. The maps are now learned
  again at the fitted responses until the peak delays settle, as
  `"within_subject"` does. The same recordings give 5.08 to 5.10 s from every
  start, and the 2.1 s move is recovered as 2.2 s. The screen, its rank and
  its p-value still use the starting responses. `fit.search["relearned"]` has
  the number of passes, whether the delays settled, and the peak delay after
  each pass. Fits along one strong map change little: the checkerboard delay
  moved from 5.43 s to 5.44 s.

## [0.4.8] — 2026-12-29

### Added

- **`GPAlign` accepts incomplete recordings.** Leave out what was not recorded:
  a participant can lack a modality or a whole run, and a `TimeSeries` mask (or
  a left-out time) marks missing samples, which no longer have to be filled in.
  There is nothing to set. Each participant needs two or more modalities
  recorded together in at least one run. `summary()` and
  `fit.search["recordings"]` give the number of participants with each modality
  and the share of samples missing. `"across_subject"` maps are learned from
  the people who have each pair of modalities and need eight or more people
  with each modality. `"within_subject"` maps link the modalities that a person
  has. `private=` and `response_delay="partial"` still need complete recordings
  and say so.
  In simulations with 20% of the fMRI volumes missing in bursts, filling the
  gaps by a straight line made the fMRI's average delay 0.05 to 0.23 s too
  early. Leaving them out kept it within 0.05 s.
  With such gaps the pupil's peak delay is unreliable, so report its average
  delay, and fits take 4 to 6 times as long.

### Changed

- With missing samples the default intervals of `GPAlign` come from participant
  scores, as with `uncertainty="robust"`, when two or more people have each
  modality. The Hessian's were too narrow there: they held the truth in 86% of
  simulated datasets with idiosyncratic latents, against 94% for the
  participant scores.
- Robust intervals of a modality that some participants lack count only the
  participants who have it.

## [0.4.7] — 2026-12-28

### Fixed

- **A response at a bound no longer removes the intervals of the other
  modalities.** When the recordings kept pulling one of its parameters past the
  bound, every delay lost its interval and those of the other modalities read
  "not converged", although the fit had converged. That parameter is now held at its bound for
  the errors, and `fit.hessian["held"]` names it. The response itself reads "at
  bound" and has no interval. Estimates do not change, nor do the intervals of
  other fits. In simulations with EEG, pupil and fMRI, the 95% interval of the
  fMRI's average delay held the truth in 85 of the 91 fits that needed this.

### Documentation

- The guide now says that the 95% intervals of `GPAlign` delays are slightly
  too narrow: in simulations with 12 people, those of the fMRI's average delay
  held the truth about 91% of the time, both without coupling and with
  `"across_subject"` maps.

## [0.4.6] — 2026-12-27

### Added

- **`fit.mean_delay`, the average delay of each response with its own
  interval**, beside `fit.peak_delay`. It is the centre of mass of the response
  relative to the reference's, and `summary()` lists it first. A slow latent
  determines the average delay, and the peak only through the shape of the
  response. We simulated EEG, pupil and skin conductance, some with fMRI, with
  a 10 s latent and 12 people. The 95% intervals of the pupil's average delay
  held the truth in 109 of 120 datasets with `"within_subject"` maps, 134 of
  140 with `"across_subject"` maps and 57 of 60 without coupling. Those of its
  peak did in 63, 99 and 44. For skin conductance and fMRI the intervals of the
  two do about equally well, but with a latent of 1 or 3 s the average delay of
  skin conductance has a larger error than its peak. **Report the average delay
  of a pupil response unless the activity is fast.** Fitted responses and peak delays have not changed.
- `mean_delay(kernel)` gives the average delay of any response.

### Changed

- A response with a parameter at a bound has no interval for its peak, which
  was far too narrow there. Its average delay keeps an interval unless the
  onset is at a bound or no other parameter is free.

## [0.4.5] — 2026-12-26

### Fixed

- **Delays with `cross_modal_coupling="within_subject"` depend much less on
  the starting response.** The maps were learned once, at the starting
  response, and held the delay back near it. They are now learned again at the
  fitted delays until these settle. We moved the fMRI by 2.1 s in real
  recordings (NATVIEW). With EEG, pupil and fMRI during a checkerboard the
  delay used to move by 1.2 s and now moves by 1.6 to 1.8 s, with a standard
  error of 0.5 to 0.8 s. With pupil and fMRI during a movie, moving the fMRI
  earlier shortened it by 1.1 s and now by 2.0 s. **Refit results that use this
  coupling.** The fits take about 1.7 times as long.
- The intervals include that leaving a person out also moves the delay at which
  the maps are learned. With a known response added to real resting fMRI at 15,
  25 and 50% of the variance along one map, the 95% interval held the true
  delay in 84 of 90 data sets. The typical error fell from 0.41 to 0.34 s at
  15% and from 0.17 to 0.12 s at 25%, and stayed at 0.10 s at 50%.
  There is no interval, and a warning, if the delay moves at least as far as
  the delay that the maps are learned with.

### Added

- `fit.search["relearned"]` has the number of passes, whether the delays
  settled and what still changed. A warning says so if they did not settle.

## [0.4.4] — 2026-12-25

### Fixed

- **Delays with `cross_modal_coupling="within_subject"` lean less towards
  the starting response.** Each person's maps were learned from the
  recording that was then fitted, so they picked up noise that agreed with the
  starting response. Each quarter of a recording is now read out with maps
  learned from the rest. **Refit results that use this coupling.** Fits with
  `private` factors still use the earlier maps. A lean can remain, and the
  interval does not include it: in one real movie data set (pupil and fMRI),
  moving the fMRI 2.1 s earlier shortened the delay by only 1.1 s.
- **Its intervals cover the true delay more often.** The errors took the
  learned maps as known. With eight or more people they now come from
  leaving out one person at a time. We added a known response to real resting
  fMRI (NATVIEW, 21 people), at 15, 25 and 50% of the variance along one map.
  The 95% interval held the true delay in 85 of 90 new data sets built from the same people. These fits
  take about three times as long. `uncertainty="none"` skips the interval.

### Changed

- `"within_subject"` tests whether the held-out coupling is above chance across
  people, or across parts of the recordings with fewer than eight. It needs 16 or
  more samples of the slowest modality in every run, 20 if there is only one.
  `fit.screen` has the p-values.

## [0.4.3] — 2026-12-25

### Fixed

- **Delays with `cross_modal_coupling="across_subject"` no longer lean
  towards the starting response.** Each person's map came partly from their
  own recording, where it picked up noise that agreed with the starting
  response, and the fit then found that response's delay again. Maps now
  come from the other people alone. We added a known response to real
  resting fMRI from other people (NATVIEW, 21 or 22 people), a tenth of the
  variance along one map. True peaks of 3, 5 and 7 s came out at 3.5, 4.7 and
  6.5 s in 0.4.2, and at 3.1, 5.0 and 7.0 s now. **Refit results that use this
  coupling.** The repeated recomputation of the directions added in 0.4.1
  is gone, and with it `report()["spatial_screen"]["refinement"]`.
- **The across-subject screen finds strong common activity.** It divided each
  view by its full covariance on both sides, so a common drive that dominated
  the recordings was divided by its own variance and missed.
- **Fits with thousands of features finish.** The default interval built the
  full matrix of second derivatives, 24 GB at 55,000 parameters. Above 5,000
  parameters it now solves for the few columns it needs. The two agree to
  eight digits.
- **One nearly noiseless recording no longer distorts the intervals.** The
  cutoff for singular directions was set by the largest curvature, so genuine
  directions of the other recordings were dropped. In one test the standard
  error was 8% too small.
- **Wider response bounds work with the learned time scales.** A
  haemodynamic onset range beyond about ±3 s raised an error.
- A response at the edge of its range is reported as `at bound` even where
  the curvature there is negative, without further searches.

### Added

- **A warning when one recording dominates a shared latent.** A broken
  recording whose features all move together looks free of noise. One of 22
  such recordings held 97% of the EEG weight or more and replaced the
  group's time course. `fit.search["dominant"]` lists them.
- **A warning when people do not share a time course.** With
  `latent="shared"` and `"across_subject"`, each person's recordings along the
  maps are compared with the other people's. `fit.search["agreement"]` has the
  correlation and an approximate p-value for each modality and factor.

### Changed

- **With `"across_subject"` everyone has the same map**, apart from a small
  leave-one-out difference, and a strength of their own in each modality. Maps
  used to differ between people. For maps of each person's own, use `"none"`
  or `"within_subject"`.
- **The search holds the BLAS libraries to one thread.** Their threads mostly
  waited for each other. Several fits on one server could take many times as
  long.

## [0.4.2] — 2026-12-24

### Added

- **`GPAlign` names responses for pupil and skin conductance.** `"pupil"`
  (`Response.pupil()`) learns the shape and scale of a gamma response that
  starts at the values of Hoeks and Levelt (1993). `"eda"`
  (`Response.eda()`) learns the onset and decay of a Bateman response that
  starts at the time constants of Benedek and Kaernbach (2010).
- **Shared maps for any number of modalities.** `"within_subject"`,
  `"across_subject"`, `within_modality_alignment` and `private` took exactly
  two. With two, the selected directions are unchanged.
- **`length_scale="single"`** learns one time scale.

### Changed

- **`GPAlign` learns the latent's time scales by default.** Releases up to
  0.4.1 fixed one of 3 s. Shared and idiosyncratic latents now mix a short
  and a long one with learned shares, and the partial model learns one for
  the shared part and one for each person's own part. **To get the earlier
  model, pass `length_scale=3.0`.** A wrong fixed time scale biased the
  delay. In simulation (12 people, 147 s, 20 datasets) a 10 s latent fitted
  at 3 s put a haemodynamic peak 0.32 s early, with 95% intervals that held
  the truth in 45% of datasets; the default was 0.07 s late, with 90%. In
  the partial model a slow shared part with fast own parts gave an
  idiosyncratic fraction of 0.95 against a true 0.50, and the reverse 0.04;
  the default gives 0.59 and 0.49. A default fit takes 1.2 to 1.8 times as
  long as one with a fixed time scale.
- **A learned response needs no priors.** `GPAlign` raised unless the
  response was haemodynamic. Each learned parameter now gets a weak prior
  centred on the response given (`response_priors`).
- **`GPAlign` and `WhittleEstimator` run up to 200 times faster on a graphics
  card.** Each evaluation searched for the end of the response with nested
  loops, 0.2 s whatever the size of the problem. On an NVIDIA RTX PRO 6000
  Blackwell, an evaluation with EEG and fMRI (300 s, 12 people, 8 features
  each) now takes 1 ms, from 225 ms, and 10 ms on 16 CPU cores. With 1000
  features each, 20 people and 600 s it takes 33 ms, and 2 s on those cores.
- **The `bayesian` extra now needs JAX 0.12.1** (0.11.2 before), and
  `bayesian-cuda` its matching CUDA build. Estimates agree: in six `GPAlign`
  fits delays moved by less than 0.001 s.
- **`spectrum=` is deprecated** in favour of `length_scale`.
  `spectrum="single"` keeps its meaning. `spectrum="two_matern"` now fits the
  default, whose range is wider.
- **Three or more modalities fit about three times faster.** Twelve people
  and 300 s took 131 s with three modalities and 254 s with four on one
  laptop, and now take about 50 and 90 s.
- **Intervals for responses with a learned gamma shape use exact second
  derivatives.** They came from numerical differences, which took two
  evaluations per parameter and could report a converged fit as not
  converged.
- **`report()["spatial_screen"]["reversed"]`** lists people whose map in one
  modality opposes everyone else's under `"across_subject"`, and `summary()`
  names them. Check the polarity of those recordings.
- `GPAlignResult.spectrum` also names its parts and says whether the time
  scales were learned and on which ranges. `summary()` prints them. Its
  `"family"` is `"two_lengths"`, `"by_part"` or `"single"`.

### Fixed

- **Fits no longer hang on machines with few cores.** With two or three
  cores, or four and several scans at once, XLA's Fourier transforms could
  all wait for one another and `GPAlign` and `WhittleEstimator` never
  returned, using no CPU. JAX 0.12 does not show it, and the compiled
  functions also use a setting that avoids it, at no measurable cost.
- **A search can no longer keep a rounding error as its best fit.** With next
  to no noise, as in a long trial step, the objective could come out
  impossibly low. Values below the noise's own part are now rejected.
- **Large fits on a graphics card no longer fail with "Connection refused"**
  when their scan workers all connect at once.
- **Whittle peak delays no longer lean early for latents that vary fast or
  slowly.** The likelihood compared tapered data with an untapered latent
  coefficient. In simulation (12 people, 294 s) the peak delay was 0.10 s
  early for a 1 s latent fitted at 3 s, and 0.2 s early for a 10 s latent
  fitted at its true time scale. Both are now within 0.03 s. This affects
  `WhittleEstimator` and `GPAlign`.
- **Shared maps no longer bias the delay of a modality with few features.**
  `"within_subject"` and `"across_subject"` fixed the modalities' relative
  strengths from their total variances, noise included, and the response
  absorbed the error. With two pupil or skin conductance features beside
  EEG the delay was off by up to 0.6 s at a standard error of 0.03 to
  0.07 s. Each person's strength in each modality is now fitted. A
  modality with many features moves little. **Refit coupled models from
  earlier releases that have a modality with few features.**

## [0.4.1] — 2026-12-21

### Added

- **"How GPAlign works, visually" in the documentation.** A new page walks
  from a Gaussian-process latent to its spectrum, the Whittle likelihood,
  responses as gain and delay, mixed sampling rates, alignment within a
  person and what people can share, with six synthetic illustrations built
  by `scripts/build_gp_align_figures.py` and three panels with sliders for
  the length scale, a response's lag and width, and aliasing.

### Fixed

- **`GPAlign` across-subject delays no longer lean toward the starting
  response.** With `cross_modal_coupling="across_subject"` the screen
  filtered each view through the other view's starting response and the
  delay was then fitted with those directions held fixed. In simulation
  with a true peak delay of 6.5 s and the default haemodynamic response
  (peak 5.0 s) the estimate was 0.13 s early and its 95% interval covered
  the truth about half the time, and a true delay of 3 s came out 0.11 s
  late. The directions are now recomputed at the fitted responses
  and the fit repeated until no peak delay moves by more than 1 ms, up to
  eight passes. In the same simulations the bias is within 0.02 s and
  fits started at the default and at the true response agree. The screen's rank and p-value are still those of the
  starting responses. `report()["spatial_screen"]["refinement"]` records
  the passes and the delay after each. Delays from 0.4.0 with this coupling
  should be refitted. `latent="shared"` with this coupling is corrected the
  same way. `"within_subject"` is unchanged.

## [0.4.0] — 2026-12-20

### Added

- **Experimental `GPAlign` for simultaneous recordings.**
  `multimodalsrm.gp_align.GPAlign` fits recordings in which each person's
  modalities share activity that need not be time-locked across people.
  The name and options may change.
  - *What people share.* `latent="idiosyncratic"` (default) gives each
    person an independent drive, `"shared"` one drive for everyone and
    `"partial"` both. `cross_modal_coupling` is `"none"` (default),
    `"within_subject"` or `"across_subject"`. `response_delay="partial"`
    estimates personal responses and group spreads for one Gaussian or
    dilated HRF target, conditional on the common fit.
    `within_modality_alignment={"fmri": labels}` aligns voxel profiles
    within parcels. `spectrum="two_matern"` learns two timescales with one
    response.
  - *Responses.* `"identity"` and `"hrf"` are accepted by name, with
    default priors when none are given.
  - *Results.* Conditional timing intervals, `maps`, `time_courses`,
    `times`, modality shares and `summary()`. Synchrony is measured after
    fitting, by factor and frequency band, accounting for reconstruction
    attenuation and aliasing. Fits scan timing before the released fit and
    record the candidate objectives.
  - *Further methods.* `fit_conditional()` estimates haemodynamic timing
    from a fast reference and many weak target channels; it integrates over
    participant-specific target loadings and leaves coupling untested.
    `select_rank()` compares zero, one and two cross-modal directions on
    held-out people. `test_pairing()` and `evaluate_pairing` test
    person-specific cross-modal alignment by permuting participant
    identities, on coincident clocks or, with a fixed prediction template
    and participant-specific regression designs, across sampling rates.
    Neither pairing check establishes a response delay.

- **`uncertainty` option for Whittle and GPAlign fits.** `"robust"` gives
  participant-clustered standard errors and Student t intervals conditional
  on the recording. `"none"` skips the Hessian when only the estimate,
  bootstrap standard errors or the coupling test are wanted; standard errors
  and `covariance` are then nan, and nothing checks that the estimate is a
  minimum. The inverse Hessian (`"hessian"`) remains the default.

- **Timing evidence for asymmetric responses.** Both frequency-domain
  estimators can report `"timing compatible"` when the fitted filters
  predict the observed block alignment. The physical peak remains
  unestablished. `evaluate_coupling` accepts a prespecified lag centre,
  half-width, block duration and local check for periodic artefacts.
  The estimators use shorter blocks and the local check for slow clocks.

- **Haemodynamic response with a common time scale.** `Response.hrf()` learns
  onset and a single scale for both lobes of `DilatedDoubleGamma`, with an
  optional free undershoot ratio. Use `hrf_priors` for GP and Whittle fits
  or `r_prior=True` for R-MSRM, including partially pooled responses.
  `KernelPrior` accepts a separate strength for each named parameter.

- **Cross-participant coupling diagnostic.** `evaluate_coupling` tests for a
  consistent lagged relation between modalities across different people.
  It combines balanced participant splits in one block sign test. Each
  person contributes both modalities across splits, and reordering the
  roster leaves the result unchanged. `CouplingResult` reports a p-value,
  held-out alignment, delay intervals and agreement within each modality,
  or explains why an estimate is unavailable. The diagnostic supports
  different sampling rates and start times. Each block uses the people
  with complete data in their assigned modality, with at least two per
  group. `block_counts` and `block_splits` report availability by block.
- **Block evidence for peak delays.** Pass `coupling="blocks"` to
  `estimate_responses`, `WhittleEstimator.fit` or `whittle_estimate`.
  Each estimated modality is checked against the reference. The result
  stores the diagnostics in `coupling_results`. A settled, interior
  Gaussian delay must agree with a supported block delay to be established.
  Widths remain conditional. The default still skips testing, and
  `surrogates=N` retains the legacy phase test and its original statuses.
- **Participant jackknife for `estimate_responses`.** With at least three
  participants, `jackknife=True` refits the model once per omitted participant
  and reports standard errors for all three relative timing quantities.
  `result.jackknife` and `summary()` count usable and failed fits, including
  how many usable fits reached a bound or did not settle.
  In simulations with eight participants and autocorrelated private noise,
  nominal 95% intervals covered the true delay in 52 of 60 runs and the true
  squared-width difference in 58 of 60, against 39 and 48 for intervals from
  a numerical Hessian of the same fit. A fit took about eight times as long.
- **Relative timing from `estimate_responses`.** `SpectralResponses` reports
  `peak_delay`, `squared_width_difference` and `relative_width` for each
  estimated modality relative to the reference. Each `SpectralTiming` gives
  the value and its status. By default `se` is NaN.
  `at_bounds` lists response parameters at a limit and `summary()` shows the
  timing, coupling tests, bounds and notes.
- **`noise="lowrank_ou"` for `whittle_estimate`.** Private noise is white plus one
  Ornstein-Uhlenbeck process per feature, as under `"diag_ou"`, plus one
  Matérn-3/2 process per participant and modality that its features share
  through their own loadings, with a length scale per modality. It is for
  modalities whose features move together within a participant apart from the
  shared latent. Mixed sampling rates, missing stretches, `infer_latent` and the
  bootstrap are supported; the features of one participant and modality must
  share a missing-sample pattern. `result.noise` reports the private variance and
  length scale. `"white"` and `"diag_ou"` are unchanged.

### Changed

- **Breaking: `features` is now `n_factors`.** The number of latent factors
  is `n_factors` in `MultimodalSRM`, `BayesianMultimodalSRM`,
  `WhittleEstimator` and `whittle_estimate`, and fitted estimators expose
  `n_factors`. Models pickled with the old attribute do not load.

- **Breaking: `WhittleEstimator` takes the recordings in `fit(data)`,** not
  in the constructor, like the other estimators. The model compiles on the
  first fit and is reused for data with the same participants, features and
  sample times.

- **Guidance on shared nuisance signals.** The guide now describes what to
  check before attributing a cross-modal delay to a physiological response.
  A slow signal common to all participants can pass the block test and bias
  the fitted peak.

- **Faster timing scans in large Whittle and GPAlign fits.** From 10,000
  parameters, the pinned scan fits of a CPU fit run in separate processes.
  In threads of one process their optimizers waited on the interpreter lock.
  On a public simultaneous EEG-fMRI recording (22 people, 54,915 parameters,
  Apple M5) a GPAlign fit went from 260 to 183 s with the same objective and
  response peak. Smaller fits keep the threaded scan.

- **Batched timing scans on a GPU.** From 10,000 parameters, a fit on an
  accelerator evaluates every pinned scan point in one batched call, which
  costs about as much there as one point. The optimizers run in worker
  processes that ask the fitting process for values and gradients. The same
  GPAlign fit on an RTX 3090 went from 941 s with the scan one point at a
  time to 455 s, against 762 s on that workstation's CPU (1181 s before
  these two changes), with the same objective and response peak.

- **Faster R-MSRM fits with different gaps per participant.** The latent
  solver combines loading Grams by observation row when participants share
  an operator and latent coordinates. This also handles feature-specific masks.
  On synthetic data with 500 samples at 1 Hz, 20 and 16 features, three shared
  factors and a different 50-sample gap per participant, fitting one Gaussian
  response with the other fixed went from 3.11 to 0.97 s for 27 participants
  and from 7.08 to 1.91 s for 60. With the second modality sampled at 0.5 Hz
  over the same interval, fits went from 3.23 to 0.87 s and from 6.54 to
  1.47 s, respectively (medians of three single-threaded runs).
- **Whittle standard errors need only part of the inverse Hessian.** When
  a shifted Cholesky factorization rules out any discarded directions,
  `whittle_estimate` solves for the free response columns. Other fits keep
  the eigendecomposition and its diagnostics. On synthetic data with 27
  participants, 20 and 16 features, 500 samples at 1 Hz, three factors and
  `noise="diag_ou"` (4,000 parameters), the inverse step went from 3.03 to
  0.21 s and the whole fit from 11.69 to 10.29 s (medians of three warm CPU
  fits in separate processes). Relative covariance differences were below
  6e-15 in Frobenius norm.
- **Guidance for shared response timing in R-MSRM.** The API guide recommends
  estimating responses spectrally and then fitting with the kernels fixed.
  It compares timing and held-out prediction across penalty settings. The
  latent penalty documentation now gives the discrete frequency multiplier.
- **R-MSRM reuses temporal Grams and conditions once for `predict(source="both")`.**
  Participants with the same observation operator and per-row weights share
  the temporal part of the latent solve. On synthetic data with 27 participants,
  20 and 16 features, 500 samples at 1 Hz and three shared factors, fitting
  one Gaussian response with the other fixed went from 9.79 to 2.28 s.
  Predicting the second modality for all 27 participants went from 2.43 to
  0.10 s (medians of three single-threaded runs).
- **`whittle_estimate` solves each set of frequencies in the latent's
  coordinates.** A set's system had one row per window and factor, and it was
  solved and its determinant taken separately. It is now one Cholesky factor with
  one row per alias and factor, so its cost no longer grows with the number of
  distinct missing-sample patterns. Values, gradients and Hessian-vector products
  agree with the earlier ones to rounding. On recordings of 27 participants with
  36 features and 504 samples (3,876 parameters, 11 windows), one evaluation with
  its gradient went from 24.1 to 8.7 ms on eight CPU cores and from 4.05 to
  3.17 ms on an NVIDIA RTX PRO 6000. With two windows and complete data it is
  unchanged.
- **Responses integrated by quadrature are cheaper in `whittle_estimate`.** For
  Gamma, DoubleGamma and Bateman responses the moments with the latent summed
  over the response's nodes at every separation; they now look the nodes up. With
  a Gamma response at two sampling rates (4 participants, 240 s), one evaluation
  went from 1.1 to 0.33 ms together with the change above. Values are unchanged.
- **`whittle_estimate` no longer prepares what only the exact density reads.**
  The grouped model's table of time separations takes time and memory
  proportional to the square of a run's time nodes and was built for every fit
  and bootstrap refit; it is now built when the exact density is first evaluated
  (`exact_map`). Preparing one dataset of 27 participants with 504 samples in two
  modalities went from 0.59 s and 134 MiB to 0.14 s and 32 MiB. The window
  correlations between every pair of blocks, which only the full expected
  periodogram uses, are built on first use too.
- **State-space `predict` and `infer_latent` run one smoother per run and output
  modality.** They ran one per feature, each compiled separately, and returned
  the same factor moments every time. Target participants that ask for the same
  modality share a smoother, up to 512 features at a time. Predicting 36 features
  for 27 participants with 504 samples and three factors went from about 7 s to
  0.2 s per call on a CPU; means and variances agree to rounding (4.4e-16).

### Fixed

- **Whittle fits with slow sampling in every modality.** The likelihood now
  resolves distinct latent frequencies that fold into one observed bin,
  and limits the taper at each end of the run. This corrects overly precise
  timing on slow clocks. The default latent output grid is unchanged.

- **A one-factor Whittle fit could settle at the wrong relative sign.**
  A change in response shape or delay could mask a reversal of one
  modality's shared loadings, even with a healthy sign anchor. The search
  now checks each distinct single-modality reversal with both fitted and
  reset responses, including in surrogate and bootstrap refits. The
  `search` record counts these releases and lists which improved the fit.
- **A one-factor Whittle fit could lose its sign anchor.** The loading
  constrained to be positive could collapse toward zero, leaving a worse
  fit and sometimes undefined standard errors. The search now retries
  with the other loadings reversed and keeps the lowest usable objective.
  If the anchor stays near zero, `at_bounds` names it and timing is
  `"not converged"`. In 300 synthetic fits the restart improved 121
  objectives, restored all 85 missing delay standard errors and left
  the other 179 fits unchanged. Multi-factor searches are unchanged.
- **A Whittle search could settle with a large gradient.** With three
  participants, two features per modality, 100 samples, one factor and
  white noise, 29 of 30 releases with log-width prior standard deviations
  of 1e-6, 1e-9 or 1e-12 reported convergence despite large gradients.
  `search["stop"]` keeps the optimizer's reason. `settled` now requires a
  small gradient, and timing also requires the coupling search on the data
  to settle. All 678 ordinary searches across the three noise models
  retained their status. Point estimates are unchanged.
- **`estimate_responses` could select a failed lag start over a usable one.**
  A lower objective could win even with a non-finite gradient. Response fits
  and coupling tests now prefer starts with a finite objective and gradient,
  then choose the lowest objective, even if the search stopped early.
  Estimates change only in fits where a search failed.
- **A spectral search that never left its start was reported as converged.**
  When the first line search of L-BFGS-B finds no acceptable step it returns the
  start and reports the zero decrease as convergence. `estimate_responses` now
  reports that as `"line search"` and the estimate as `"not converged"` unless
  the gradient there is small. No estimate changes.
- **R-MSRM now reports where response bounds came from.** Even for an
  interior estimate, `optimization_diagnostics_["response_bounds"]["parameters"]`
  shows the limits on each free parameter and whether they came from the
  starting kernel, explicit bounds or a lag scan.
- **`estimate_responses` now marks untested timing.** With the default
  `surrogates=0`, the result says the estimates are conditional on coupling.
  `search` records how the optimizer stopped and an unsettled final estimate
  has status `"not converged"`.
- **The spectral coupling test counted failed surrogates against the null.**
  It now reports and excludes searches ending with a non-finite objective or
  gradient. The p-value and z-score are undefined when the search on the
  data failed or no usable surrogates remain.
- **`select_model` now flags a selected ridge or timescale at the edge of
  the candidate grid.** `at_bounds` and `notes` identify the parameter and
  the edge. A setting with only one distinct value has no edge.
- **`whittle_estimate` could report an estimate from a search that had not
  finished.** A search counted as failed only when its objective was not finite,
  and why the optimizer stopped was discarded, so a search that ran out of
  iterations or found no acceptable step was reported like a converged one. The
  result now has `search` (`stop`, `gradient`, `settled`, `unsettled`); an
  estimate that is not settled gets a note and its timing has status
  `"not converged"`. A scan point whose search failed can no longer be chosen as
  the best one, a failed estimate has no standard errors, and a coupling test
  whose search on the data failed reports `p = nan` in place of a p-value that
  could read as significant. `exact_map` returns `stop`, `gradient` and
  `settled` too.

## [0.3.2] — 2026-11-30

### Added

- **`WhittleEstimator.infer_latent` returns the latent time courses of a
  frequency-domain estimate.** The estimator integrates the latent out, so a fit
  returned timing, loadings and noise but no time course. The new method
  reconstructs the latent's posterior mean at the fitted parameters: a linear
  solve per frequency and an inverse transform, in about a second. Options:
  `participants="all"` gives the group latent, `"each"` one latent per
  participant conditioned on that participant's data alone, and a list of names
  conditions on that subset; `modalities=` restricts the modalities conditioned
  on; `times=` evaluates at any times (by default each run's grid at its finest
  sampling interval); `shrink=False` drops the prior, giving the noise-weighted
  projection of the data through the loadings, the analogue of a shared response
  model's `W.T @ X`. Every version is in the same latent space. The group latent
  is not the mean of the per-participant ones, which are each shrunk by the
  prior on their own.

- **`n_jobs` for the coupling tests and the bootstrap.** `whittle_estimate`,
  `WhittleEstimator.fit` and `estimate_responses` take `n_jobs`, which runs the
  surrogate fits (and, for the GP estimator, the bootstrap refits) in that many
  worker processes. They are independent of one another and were run in turn.
  Phases and simulated datasets are still drawn in order in the calling process,
  so results are identical for every `n_jobs`.

### Fixed

- **`whittle_estimate` standard errors needed memory proportional to the square
  of the number of parameters times the data.** The Hessian was differentiated
  along every parameter at once: with 3,876 parameters (27 participants, 36
  features) that asked for 197 GB, which stopped a fit on a 24 GB GPU after the
  search had finished and would do the same on an ordinary workstation. It is
  now built 64 columns at a time. The result agrees with the earlier one to
  rounding error.

## [0.3.1] — 2026-11-29

### Fixed

- **`whittle_estimate(bootstrap=...)` failed on data with masked samples.** The
  simulated datasets the bootstrap refits were built without the recording's
  `TimeSeries` mask, so they no longer matched its layout and the fit stopped
  with "data structure differs from the data the estimator was built with".
  Any masked sample triggered it; data whose missing samples were removed
  outright were unaffected, which is how the tests missed it. Replicates now
  keep the recording's mask and feature columns.

## [0.3.0] — 2026-11-29

### Added

- **`whittle_estimate`: fast frequency-domain estimation of shared response timing
  for the GP model.** The exact GP likelihood factorises every run's covariance,
  which limits it to small problems. `multimodalsrm.bayesian.whittle_estimate`
  takes the same `features`, `responses`, `priors` and `length_scale` and
  maximises a likelihood written per frequency, so its cost grows linearly with
  the number of samples. In simulations with 12 participants and 500 s per run a
  two-modality fit with standard errors took 3 to 8 s, and a three-modality fit at
  two sampling rates 64 to 82 s. On complete data (160 datasets) it found no wrong
  optimum, and every estimate lay within 1.13 standard errors of the exact MAP
  where that was computed. The likelihood keeps only the part of the signal that
  is coherent with the latent's own finite-record coefficient; without that, a
  second optimum with inflated loadings and a wide response appears. Response
  families, mixed sampling rates and missing samples are supported, and private
  noise can be white or white plus a slowly varying process per feature
  (`noise="diag_ou"`). `surrogates > 0` tests each estimated modality's coupling
  against phase-randomized surrogates: 15 of 270 uncoupled datasets reached
  `p <= 0.05` (5.6%) and 43 of 43 coupled ones reached the smallest attainable
  p-value. A lag is labelled established only when that test passes and no
  response parameter rests on a bound. A contiguous block of missing samples is
  the weak point: at 30% missing the relative width was biased by +0.16 and its
  Hessian interval covered the truth 30% of the time, so the function warns when
  samples are missing and offers bootstrap standard errors. Validated on
  simulations only. Returns `WhittleResult`; `WhittleEstimator` compiles once for
  repeated datasets and `exact_map` continues to the exact MAP.

- **`estimate_responses(model, data)`: shared response kernels estimated in the
  frequency domain.** `MultimodalSRM.fit` estimates responses jointly with the
  latent, so the latent penalty takes part: in simulations with a true difference
  of squared widths of 15 and a fixed reference, `fit` returned 14.7, 13.1 and
  11.2 as `latent_ridge` went from 0.01 to 1 and `latent_timescale` from 2 to 8 s.
  `estimate_responses` reads each response relative to a fixed reference modality
  from the phase and amplitude of the modalities' shared signals across
  frequencies, with the latent at every frequency left free, and returned 14.9 at
  each of the same settings. Features are modelled directly, so a modality may
  have fewer features than the model has factors: for a one-feature modality with
  a true Gaussian width of 3 it returned 3.06 where `fit` returned 0.3, and for a
  one-feature `Gamma` it recovered shape and scale where `fit` put the shape at its
  bound. Gaussian, Gamma and Identity responses use closed forms and other
  families are transformed numerically; modalities may differ in sampling rate,
  and `noise_bands` lets noise levels differ across frequency bands. Loadings and
  responses are estimated on different halves of each run, because loadings
  fitted under an assumed lag otherwise carry that lag into the estimate when a
  modality is weak. A window mixes neighbouring frequencies, which makes a wide
  response on a short recording look narrower than it is, so each response is
  taken as the part of its windowed signal coherent with the windowed latent:
  width bias for a true width of 4 s fell from −0.11 to −0.04 at 300 s and from
  −0.24 to −0.08 at 200 s, with lags unchanged. With `surrogates > 0` it also
  tests each estimated modality's timing relation to the others against
  phase-randomized surrogates: 131 of 2,400 uncoupled simulation runs reached
  `p <= 0.05` (5.5%, nominal 4.9%), and 78 of 100 coupled runs with 0.5% shared
  variance and 100 of 100 with 1% were detected. Returns `SpectralResponses`, whose
  `fixed_responses(responses)` gives responses to fit with. Validated on
  simulations only; estimated responses must be shared across participants.
  `transfer_function(kernel, omega)` exposes each family's Fourier transform.

- **`MultimodalSRM.factor_report()`.** Reports how much of each modality every
  fitted factor explains, to show whether a factor is shared across modalities or
  carried by one of them. It works on the fitted signal (latent passed through the
  response, times loadings), because loading sizes are not comparable across
  modalities whose responses have different gain. The result holds per-factor
  explained variance for each modality and participant, each factor's split
  across modalities, and, with one shared latent, a `specificity` range that does
  not depend on the rotation of the factors. On one recording of facial action
  units and ratings with three factors, two factors could be rotated to be about
  90% ratings; after smoothing the action units by 3 s two factors were close to
  evenly split. These are training-fit descriptions, not held-out prediction.

- **Warning and diagnostic for `MultimodalSRM` fits that stop at response bounds.**
  A response parameter resting at a bound no longer moves, so it passes the
  `kernel_tol` test however steeply the objective still falls outside the bound,
  and `converged_` was true with no further signal. In 66 synthetic fits with free
  `Gamma` responses (eight participants, 300 s, two modalities, known kernels), 63
  reported convergence with at least one response parameter at a bound, 108
  parameters in all, and every one had a gradient pointing out of its range. `fit`
  now warns when a converged fit has such parameters and names them, and
  `optimization_diagnostics_["response_bounds"]` (also in each restart's record)
  lists every parameter at a bound with its value, bounds, gradient, and the
  first-order decrease in the objective from extending the range by its own width;
  a parameter is flagged when that decrease exceeds the stopping tolerance.
  `converged_` keeps its meaning: the bounded problem did converge. Each
  iteration's `kernel_extrapolation` record gains `displacement`, the distance
  actually covered in coordinate units, because `scale` is a multiple of that
  iteration's own response step (up to 4095) and says little once coordinates are
  clipped at bounds.

- **`BayesianMultimodalSRM.timing_report(uncertainty="laplace")`.** A MAP fit gave
  lags without any measure of uncertainty. The option adds model-based standard
  errors for each lag relative to the reference modality and for each pairwise lag
  difference, from the inverse Hessian of the negative log posterior at the MAP.
  In a simulation study (three modalities, two factors, 244 parameters) the
  Laplace standard deviation of each lag was 1.01 to 1.04 times that of a Gibbs
  posterior, and 90% intervals contained the true lag 87% and 96% of the time on
  data generated from the model. On deliberately misspecified data they contained
  it 79% and 54% of the time: the errors assume the model is right and are too
  narrow when it is not. Response widths are excluded, because their marginal
  posterior sits far from the MAP. A lag at a bound gets `NaN`, and the report
  states whether the Hessian is positive definite once the factor-rotation
  directions, which are known in closed form, are removed. Off by default; available for MAP fits with
  dense, grouped or state-space algebra and at most 2000 parameters.
- **`MultimodalSRM(response_penalty_scaling="likelihood")`.** `Response.lag_prior`,
  `Response.prior` and `pooling_strength` were added unscaled to a normalized
  reconstruction loss, which made them far stronger than their stated values: in a
  synthetic fit a `Normal(0, 1)` lag prior shrank a one-second relative delay to
  0.33 s, and partial pooling at a strength matching the true 0.3 s spread between
  participants removed more than 80% of that spread. The new option multiplies each
  penalty by the factor a Gaussian likelihood over the scored observations implies
  (unit residual variance in standardized units, observations counted as
  independent). The same prior then left the delay at 1.00 s and tightened smoothly
  as its standard deviation fell, and partial pooling kept more than 80% of the
  participant spread. Calibration uses the same scaling. `"objective"` keeps the
  original behaviour.
- **`edge_observations` on both estimators.** An observation used to be scored
  only if its response support envelope (every lag the bounds allow plus the
  response's full tail) lay inside the run: a fixed `DoubleGamma` scored 18% of a
  60 s run and a fixed `BatemanSCR` none of it. `"include"` scores every
  observation in the run, like a "same" convolution; `"exclude"` keeps the earlier
  "valid" behaviour. R-MSRM extends each latent grid by the envelope's reach in
  whole grid cells and drops the extension from reported latents; GP-MSRM drops
  the exclusion, which a stationary latent process does not need (dense, grouped
  and state-space algebra; not spectral). On an empirical recording split into a 320 s training run and a
  184 s test run, the brain rows scored in training rose from 662 to 784 of 784
  with a fixed `DoubleGamma`, and predictable held-out brain rows from 329 to 454.
- **Lag scan and scan-seeded response lags.** `scan_lags(data)` estimates relative
  modality delays from the observations before fitting, by lagged canonical
  correlation between every pair of modalities, and returns a `LagScan` with
  reliability notes. `LagScan.seed_responses` starts free lags at the scanned delays
  with bounds of that lag ± a margin, and `MultimodalSRM(lag_init="scan")` does both
  at fit time. On synthetic recordings with true relative delays of 2, 5 and 10 s,
  default R-MSRM fits recovered them in 1 of 9 cases with no bound flagged and
  scan-initialized fits in 9 of 9. `multimodalsrm.bayesian.lag_priors` centres GP lag
  priors on the seeded lags, since the GP MAP search starts lags from their priors;
  with it a single GP start recovered delays of 5 and 10 s in 4 of 4 cases against
  0 of 4 from wide bounds. On the one empirical recording tested the scan found
  no reliable delay for any modality pair, and ordinary fits there reached the
  same lag from starts 12 s apart; an unreliable scan warns and leaves the
  configured lags and bounds unchanged.
- **`timing_report()` on both estimators.** Reports each modality's peak delay
  relative to a reference modality, pairwise differences, the clock origin that
  was subtracted, and lags resting at a bound. The reference only sets which
  modality is shown at zero; by default it is the first modality whose lag is not
  estimated, or the first modality when every lag is estimated.
  Only relative timing is identified, so no modality needs a fixed lag. For
  posterior fits it summarizes peak delay per draw. `peak_delay(kernel)` gives the
  peak of any response family; for Gamma, DoubleGamma and BatemanSCR it is better
  determined than the `lag` onset parameter.
- `MultimodalSRM(kernel_tol=1e-4)` adds a response-step condition to convergence:
  no free response coordinate may have moved further than `kernel_tol` in the last
  iteration (seconds for lags, log units for positive parameters). Alternating
  updates can move a response by a small, nearly constant step for hundreds of
  iterations while every objective decrement stays below `tol`. In a synthetic
  eight-participant fit the objective-only rule reported convergence at iteration
  65 with a response width of 0.669 that later settled at 0.75. `kernel_tol=None`
  restores the objective-only rule, and earlier pickles load with it.
- `MultimodalSRM(kernel_extrapolation=True)` follows each iteration's response step
  further while refitted latents and maps keep lowering the complete objective. The
  objective and its stationary points are unchanged. The same synthetic fit reached
  the new criterion in 99 iterations instead of 373. Per-iteration `kernel_step` and
  `kernel_extrapolation` records are in `restart_diagnostics_`.
- `SearchConfig(relative_gradient_tolerance=1e-6)` adds an objective-relative MAP
  gradient criterion. `meets_gradient_tolerance` is now true when the largest
  physical projected gradient is at most `physical_gradient_tolerance` or at most
  `relative_gradient_tolerance * abs(objective)`. Diagnostics add
  `relative_projected_gradient` and `gradient_criterion`. The absolute threshold
  alone could not separate a converged large fit (gradient 0.037 at objective
  858,992) from a stalled start (gradient 60,800 at objective 1,195,617).
  `relative_gradient_tolerance=0` restores the absolute-only gate, and archives
  written before this option keep it.

### Changed

- **`BayesianMultimodalSRM(inference=...)` now defaults to `"map"`.** A plain
  `fit` used to run NUTS, which is experimental, excludes the state-space algebra
  and can take hours on a full recording. Pass `inference="posterior"` to sample.
- **`MultimodalSRM(response_penalty_scaling=...)` now defaults to `"likelihood"`.**
  A lag prior's `sd` is in seconds and `pooling_strength` is `1 / sd²` of the
  spread between participants. Fits with no `lag_prior`, `Response.prior` or
  partial pooling are unchanged; fits that use them are penalized far less than
  before, and `"objective"` restores the earlier weighting. Estimators pickled by
  earlier versions keep `"objective"`.
- **GP-MSRM lag summaries share one reference.** With every lag estimated,
  `relative_lag_draws()` and the fit summary's peak delays now show the first
  modality at zero, as `timing_report()` does, instead of centring on the
  across-modality mean. With several fixed lags the reference is the first in the
  order the responses were given rather than the first alphabetically. Pairwise
  differences are unchanged, and fits saved under the earlier convention keep it.
- **`Response(pooling=...)` now defaults to `"shared"`.** The earlier default,
  `"partial"` with `pooling_strength=1`, already behaved almost like complete
  pooling, because the penalty is added unscaled to a normalized loss: in a
  synthetic three-participant fit the participants' lags differed by 0.002 s and
  the fitted relative delay was the same to 0.001 s under either setting. The
  default now says what it does, and matches GP-MSRM, which supports shared
  responses only. To estimate participant responses, pass `pooling="partial"` or
  `"none"`, preferably with `MultimodalSRM(response_penalty_scaling="likelihood")`
  so that `pooling_strength` is `1 / sd²` of the spread between participants.
  `Response.lag_only` changes with it.
- **Edge observations are scored by default.** `MultimodalSRM` now defaults to
  `edge_observations="include"` and `BayesianMultimodalSRM` to `"auto"`, which
  includes for dense, grouped and state-space algebra and excludes for spectral
  algebra. Fits with a non-`Identity` response therefore score more rows than
  before and give different numbers; pass `edge_observations="exclude"` to
  reproduce earlier fits. Saved R-MSRM pickles and GP-MSRM archives keep the
  setting they were fitted with. In held-out synthetic runs with a 25 s causal
  response, error on the rows both settings predict was 0.054 against 0.055 for
  120 s and 300 s runs, and in 60 s runs exclusion left too few rows for a stable
  fit in one of six recordings; the rows only `"include"` predicts had an error
  near 0.18, where predicting the mean scores 1. The GP showed the same pattern
  (0.114 against 0.143 on shared rows over five recordings). On the empirical
  recording, where cross-modal prediction is near chance under either setting,
  the two did not differ beyond noise.
- **R-MSRM latent smoothness is now specified as a correlation time, with stronger
  defaults.** `MultimodalSRM(latent_timescale=2.0)` (timestamp units, normally
  seconds) replaces `temporal_strength`. The latent penalty is
  `latent_ridge * (mean z² + latent_timescale² * mean (dz/dt)²)`, and
  `latent_ridge` now defaults to 0.1. The earlier defaults (`latent_ridge=1e-4`,
  `temporal_strength=1e-2`) left latent nodes between observations nearly
  unconstrained. In synthetic sweeps over four sampling layouts and three noise
  levels the new defaults were much better when noise was moderate or high or one
  stream predicted another, and up to 0.03 R² worse at the lowest noise level.
  They are tuned on synthetic data only. Fits that relied on the old defaults will change; pass
  `temporal_strength=1e-2` to reproduce them.
- `max_observations` now bounds what each GP backend factorizes per run: eligible
  scalars for dense and spectral algebra, exact modality/time nodes times factors
  for grouped algebra, and nodes for grouped state-space filtering. Run baselines,
  correlated noise and scalar state-space updates keep the scalar count. The error
  reports the measured size and the alternatives.
- The GP error for a non-shared response names the modality and the fix, and the
  MAP convergence warning reports the gradient, objective and both limits.
- Grouped GP marginal prediction reuses each parameter draw's factorization
  across output features and evaluates response covariance at unique query
  times. Query batches and one-draw conditioning state bound temporary memory.
  White and OU noise, feature masks, and draw-specific latent rotations retain
  the same conditional moments; run-baseline predictions retain their existing
  calculation. Caches live only within the current prediction result.

### Deprecated

- `MultimodalSRM(temporal_strength=...)`. It still works, warns, keeps the earlier
  `latent_ridge=1e-4` default, and equals `latent_ridge * latent_timescale**2`.

### Fixed

- **Constant features that escaped detection.** A feature was treated as
  constant only when its computed standard deviation was at most machine epsilon
  (`2.2e-16`). A column holding one repeated value usually misses that: the mean
  carries rounding error, so the deviation comes out near `1e-15` (for example
  `1.1e-15` for 200 samples of `0.3`). Such a feature was then standardized by
  that deviation, which turned rounding noise into a unit-variance signal that
  received loadings in the fit, and scaled any new data for the feature by about
  `1e15`. Of six constant values tried (`0.3`, `0.7`, `1.1`, `-2.3`, `5.123`,
  `0.1`), only `0.1` was flagged. A feature now also counts as constant when its
  largest and smallest observed values are equal, in both `MultimodalSRM` and
  `BayesianMultimodalSRM` preprocessing. That test is exact, so a feature that
  varies by any amount is kept. Fits without constant features are
  unchanged.

- **Grouped algebra returned wrong or infinite densities on long recordings with
  smooth covariance.** `linear_algebra="grouped"` factored the nonsymmetric
  `I + K D` (`K` the covariance over shared nodes, `D` their observation precision)
  by LU with partial pivoting, whose element growth has no useful bound for this
  matrix. With three participants, 504 one-second samples, two modalities of three
  features and a Gaussian response of width 5 over a 3 s length scale (1,008
  nodes), the matrix had a condition number near 1e3 and a log determinant of
  752.9, yet the LU diagonal ran from 4e-29 to 4.5e44. The grouped objective was
  5.7e57 where the unreduced covariance gives 13,173.7, and infinite at width 6.
  L-BFGS-B stepped into such a value, backed off to a zero step and reported
  convergence with a gradient near 250. Accuracy was already lost at smaller sizes:
  with the same design at 300 nodes the density was wrong in the sixth digit at
  width 6 and the fourth at width 8, and at 400 nodes by a factor of 1e5 at
  width 6. At 200 nodes or fewer, and at widths up to 3 at every size, it agreed
  with the unreduced covariance to 1e-13.
  Every consumer of that factor was affected: the multi-factor density, run
  baselines, correlated noise, conditional prediction, joint latent trajectories
  and the variance polishing step, which declined the repair. With a root
  `D = R.T R` the matrix is similar to the symmetric positive-definite
  `I + R K R.T`, which is now Cholesky factored: the square root of the diagonal
  for one factor, an eigenvector root of each node's block for several. Nothing is
  divided by a loading and `K` is not inverted, so zero loadings and singular `K`
  remain valid, and derivatives of every order come from identities in `K` and `D`
  rather than from differentiating the root. Correlated noise makes `D` couple
  nodes, where no cheap root exists, and uses Householder QR instead. Grouped and
  dense objectives now agree to 1e-15 relative at every size and width above, and
  gradients to 2e-12 at 1,008 nodes. One objective-and-gradient evaluation there took
  11.0 and 12.6 ms before and after for one factor, 50.7 and 50.9 ms for two
  factors, 25.3 and 19.5 ms with run baselines and 26.3 and 37.0 ms with
  correlated noise, where QR costs about five times LU. The one-factor gradient
  needs one more matrix product than before; its objective alone fell from 5.8 to
  3.6 ms.
- **Bus error with `response_quadrature_order=32` and a `Gaussian` response.**
  `BayesianMultimodalSRM` evaluated response covariances in fixed batches of 32
  time differences. With 256 quadrature nodes (order 32 on the eight Gaussian
  panels) each batch intermediate was exactly 64 KiB, the largest size that
  jaxlib 0.11's CPU fusion runtime places on the stack of an XLA worker thread,
  and several of them nested overflowed that 544 KiB stack. The process died with
  "Fatal Python error: Bus error", most visibly after a MAP search when the final
  log-likelihood was evaluated. The batch is now sized so these intermediates
  always exceed the stack-allocation limit. Each time difference is still
  evaluated by the same arithmetic.
- **Bus error from a partial response-quadrature batch.** The batch sizing above
  keeps whole batches over jaxlib 0.11's 64 KiB stack-allocation limit, but
  `jax.lax.map` evaluates the last, partial batch on its own, and that one could
  fall back under the limit. Order 64 on the nine Gamma panels gives 576 nodes:
  fourteen distinct time differences made one 14 x 576 float64 buffer of 63 KiB,
  and eight of those nested overflow the 544 KiB stack. A compiled Gamma covariance
  over 14 timestamps killed the interpreter in 5 of 5 runs. Whether a larger
  program crashed depended on which thread ran the kernel: an order-16 Gaussian
  objective over 126 timestamps (a partial batch of 61 x 128) ran in every run or
  died in every run according to unrelated details of the rest of the program. The
  last time difference is now repeated until the partial batch is large enough,
  and the repeats are dropped. Each time difference is still evaluated by the same
  arithmetic. The cost is at most one batch of extra rows per pair of modalities:
  0.1 ms on a 60-node objective, not measurable at 1,008 nodes.
- **GP response-quadrature gradients at quadrature endpoints.** With
  `response_quadrature_order` set, the weighted Matérn sum bounded its exponential
  coordinates with `clip`, whose derivative is one half where the query equals the
  first or last quadrature node. The node at that boundary is counted on one side
  only, so the covariance gradient gained a slope that is not there. Values were
  always right. A response node lands exactly on an endpoint when a learned
  Gaussian response has its default width of 1 and timestamps are 2, 8 or 10 s
  apart, or when two modalities start from identical response parameters on the
  same clock. That is typically the starting point of a fit rather than a later
  iterate. In a synthetic two-participant fit on a 2 s clock the objective gradient
  for a Gaussian width was −7.4654 where a central difference gives −7.4623, and
  for a lag −5.11320 against −5.11332; both now agree with the difference to 2e-8.
  In the primitive, with nodes `[-5, -0.2, 3]`, signed weights and a 3 s length
  scale, the slope at the last node was −0.381 against a true 0.023. Second
  derivatives, which MAP polishing uses, were affected at the same points.

### Performance

- GP response quadrature computes each pair of modalities once when a covariance
  is requested between a set of timestamps and itself, filling the transposed
  block, and evaluates one value per distinct absolute time difference within a
  modality. Timestamps are compared exactly, and queries against a different clock
  or against traced times take the full calculation as before. On synthetic
  two-participant problems with two learned Gaussian responses on CPU, one
  objective-and-gradient evaluation ran 1.3 to 1.8 times faster across dense and
  grouped algebra, orders 64 and 384, and 24 or 48 timestamps per modality, timed
  on a busy machine; objectives agreed to 3e-12 and gradients to 2e-11 away from the
  endpoint cases above.
- R-MSRM response operators are shared across participants whose timestamps are
  identical within a run and modality, instead of being rebuilt per participant.
  The quadrature operator for Gamma, DoubleGamma, sampled and Identity responses
  integrates rows in chunks rather than one at a time and returns the same
  matrices. A synthetic eight-participant fit with a learned Gamma response fell
  from 482 s to 21 s, and its Gaussian counterpart from 34 s to 12 s, with
  identical objectives.

## [0.2.0] — 2026-09-22

### Added

- **Grouped state-space filtering and smoothing extended to learned responses.**
  Node grouping at exact `(modality, native timestamp)` pairs now also covers learned
  responses under strictly positive noise priors, including changing event order and
  coincident times. Noiseless support retains scalar updates.
- **Grouped fixed-response state-space filtering and smoothing.** Observations that
  share an exact `(modality, native timestamp)` are collapsed into single nodes for
  filtering and RTS smoothing, rather than repeating a Kalman update and storing a
  transition per observed scalar. In a synthetic fixed-Bateman case 8,002 scalar
  events become 257 nodes and complete fit time falls from 19.6 s to 8.0 s, with both
  fits converging to the same objective. Grouping engages automatically inside
  `linear_algebra="state_space"` when responses are fixed and noise support is
  strictly positive; learned responses and priors admitting zero variance keep scalar
  updates. Timestamps are compared exactly, with no binning or added jitter, and
  archive schemas and historical fit evidence are preserved.
- **`BatemanSCR` as the shared skin-conductance response for R and GP workflows.**
  Exposes positive rise/decay time constants and lag, with vectorized R cell
  integration, complex-step derivatives, and a compact two-state realization for
  differentiable state-space MAP. Retains the toolbox's 90-second finite support and
  continuous L2 normalization, and handles equal and nearly equal time constants
  without singular partial fractions. Dense and grouped GP require explicit response
  quadrature; state-space MAP checks a uniform bound for the truncated tail.
  It replaces `BachSCR` (see Removed); archives are never silently converted, so
  switching an existing analysis requires an explicit response change and a refit.
- **A `bayesian-cuda` extra, and one-time advice when a visible NVIDIA card goes
  unused.** The extra installs the pinned JAX CUDA plugin on Linux x86\_64 and
  resolves to the CPU runtime elsewhere. A fit process warns once when an NVIDIA
  driver is visible but JAX initialized its CPU backend, unless the platform was
  pinned through the environment.
- **A one-time warning when the CPU factorization callback runs oversubscribed.**
  The symmetric factorization runs LAPACK POTRF/POTRI inside a JAX host callback
  while XLA's own thread pool already occupies the cores. On a 64-core Linux
  workstation the BLAS default of one thread per core slowed a 2,727-dimension
  factorization by up to 10x relative to 16 threads. The callback now emits a
  `RuntimeWarning` once per process when the visible BLAS pool exceeds half the
  physical cores. No thread limits are changed and no numerical behavior changes.

- **Optional R-MSRM warm start for the first GP MAP restart.**
  `SearchConfig(r_init=True)` seeds the first full-training restart from a bounded
  CPU R-MSRM fit, which supplies loadings, offsets, residual noise variances and
  Gaussian response estimates. It is **off by default**: GP priors, native
  timestamps, remaining prior-quantile restarts and convergence checks are
  unchanged, and a numerical failure retains the historical start with a warning and
  a recorded reason. The measured benefit is scale-dependent — small synthetic cases
  show fewer iterations but no reduction in total time, and an evaluation on a real
  recording did not reproduce the larger synthetic gain — so enabling it is a
  per-analysis decision. Archives missing the setting restore it as false without
  rewriting saved fit evidence.

### Changed

- **Posterior mixing diagnostics are computed in batched NumPy over every quantity
  at once.** Rank-normalized split R-hat, bulk and 5%/95% tail ESS, Monte Carlo
  errors and BFMI reproduce ArviZ's definitions to rounding. The diagnostics phase
  of a 57,758-quantity posterior drops from 106 s to under 1 s at 15 draws, and
  from about 160 s to under 40 s at 1,200 draws. The summary is a small
  array-backed table rather than a pandas DataFrame, so ArviZ, xarray and pandas
  all leave the `bayesian` extra, and ArviZ joins the `test` extra as the
  reference implementation.

### Removed

- **Breaking: `BachSCR` is removed.** Use `BatemanSCR` for skin-conductance
  workflows. `BachSCR` is no longer importable or accepted by R or GP fitting, and
  its separate rational approximation, quadrature formula, parameter constraints and
  serialization registration are gone. GP archives containing Bach records now fail
  before model reconstruction with migration guidance: reproduce them in their
  original environment, or configure `BatemanSCR` and refit from the original
  observations. No fitted parameters or archives are converted automatically.
  Remaining response identifiers and archive schemas are unchanged.

## [0.1.0] — 2026-09-22

First package release of the extracted models.

### Added

- Extract R-MSRM and GP-MSRM production modules from the frozen source handoff,
  retaining model objectives, response conventions, priors and numerical behavior.
- Expose `multimodalsrm.MultimodalSRM` and `multimodalsrm.bayesian.BayesianMultimodalSRM`
  with optional Bayesian dependencies.
- Transfer focused synthetic core/Bayesian tests and add small R fitting and
  GP MAP/archive-replay examples.
- Document supported posterior workflows, numerical backends, legacy archive
  compatibility and the source-bound warmup checkpoint contract.
- Retain Linux/macOS installed-wheel and installed-sdist CI, integration/version
  gates and release-driven Trusted Publishing infrastructure.
- Add a searchable Zensical documentation site with GitHub Pages deployment.
- Separate fast PR checks from the full Linux/macOS release suite.

Test evidence belongs to the integration record and corresponding CI run; this
changelog makes no calibration or recovery claim. Learned FIR responses remain
deferred.

[Unreleased]: https://github.com/ljchang/multimodalsrm/compare/v0.4.10...HEAD
[0.4.10]: https://github.com/ljchang/multimodalsrm/compare/v0.4.9...v0.4.10
[0.4.9]: https://github.com/ljchang/multimodalsrm/compare/v0.4.8...v0.4.9
[0.4.8]: https://github.com/ljchang/multimodalsrm/compare/v0.4.7...v0.4.8
[0.4.7]: https://github.com/ljchang/multimodalsrm/compare/v0.4.6...v0.4.7
[0.4.6]: https://github.com/ljchang/multimodalsrm/compare/v0.4.5...v0.4.6
[0.4.5]: https://github.com/ljchang/multimodalsrm/compare/v0.4.4...v0.4.5
[0.4.4]: https://github.com/ljchang/multimodalsrm/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/ljchang/multimodalsrm/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/ljchang/multimodalsrm/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/ljchang/multimodalsrm/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/ljchang/multimodalsrm/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/ljchang/multimodalsrm/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/ljchang/multimodalsrm/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/ljchang/multimodalsrm/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ljchang/multimodalsrm/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ljchang/multimodalsrm/releases/tag/v0.1.0
