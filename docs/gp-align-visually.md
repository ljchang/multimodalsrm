# How GPAlign works, visually

`GPAlign` estimates how one modality's response is delayed and shaped relative to another when both are recorded at the same time, for example EEG and fMRI. It does not require different people to have anything in sync. This page builds the idea in steps: a hidden time course, its description by frequency, what a response does to it, what a slower clock does to it, how modalities align within a person, and what people can share.

Every figure is a synthetic illustration made from the package's kernels and random numbers, and so are the three panels with sliders. None is a fit, and none shows that the method recovers anything. For settings and code, see [experimental GP alignment](api-guide.md#experimental-gp-alignment-of-simultaneous-recordings). `GPAlign` and its options are experimental.

## 1. A hidden time course

The model assumes each recording is driven by a small number of hidden time courses, the **latent factors**. Nothing is assumed about their shape except how smooth they are. That assumption is a Gaussian process: any set of time points has a joint normal distribution whose covariance depends only on the time between them.

The covariance is the Matérn function shown in [temporal kernels](temporal-kernels.md#the-latent-gp-kernel-matern-32), with one parameter, `length_scale`:

$$
c_\ell(\tau)=\left(1+\frac{\sqrt{3}\,|\tau|}{\ell}\right)\exp\left(-\frac{\sqrt{3}\,|\tau|}{\ell}\right).
$$

[![Prior draws at two length scales, their covariance against time difference, and their spectra.](assets/figures/gp-align-gaussian-process.svg)](assets/figures/gp-align-gaussian-process.svg)

**Three views of one assumption.** The top panel shows one draw at each length scale. Bottom left is the covariance: with a 6 s length scale, moments 5 s apart are still alike. Bottom right is the **spectrum**, the variance the process has at each frequency. A long length scale puts the variance at low frequencies. The covariance and the spectrum carry the same information; each is the Fourier transform of the other.

**Try it.** Move the length scale and watch all three views change together.

<div class="gpa" data-gp-align="length-scale">This interactive panel needs JavaScript. The figure above shows the same idea.</div>

`GPAlign` does not ask you to pick one length scale. By default it learns two, a short one between 0.75 and 3 s and a long one between 3 and 24 s, and how much of the variance each carries, so the latent's spectrum is the weighted sum of two curves like those in the bottom-right panel. Giving `length_scale=3.0` fixes a single one. The [API guide](api-guide.md) describes the options.

The draw in this panel is a sum of 300 cosines with fixed random phases, which approximates a Gaussian process.

## 2. One frequency at a time

Fitting the model in time means working with the covariance between every pair of samples. For a long recording that matrix is large and dense. The Whittle approach changes coordinates first: it takes the Fourier transform of each series and works with the coefficients.

[![A covariance matrix in time and in frequency, and one record's squared Fourier coefficients against the model.](assets/figures/gp-align-whittle.svg)](assets/figures/gp-align-whittle.svg)

**Top row:** the covariance of 64 samples of a Matérn process, in time (left) and after a Fourier transform (right). In frequency, nearly all of it lies on the diagonal. The Whittle likelihood treats coefficients at different frequencies as independent, which drops the faint off-diagonal part. The cost then grows in proportion to the number of samples.

**Bottom row:** each grey dot is the squared Fourier coefficient of one simulated record at one frequency. A single coefficient is very noisy, but together they follow the model's variance at each frequency. The fit chooses the parameters under which the observed coefficients are most probable.

Two details of the implementation matter for accuracy:

- **Debiased.** A finite record sampled at fixed intervals does not have the continuous spectrum (dashed). The model computes the variance that the record's length, window, sampling and missing samples actually produce (solid). In this illustration the two differ most near the highest frequency, where faster variation folds back.
- **Windowed.** The package multiplies each series by a window that tapers 10% at each end, which limits leakage of slow private noise across frequencies. The illustration uses no window.

For the equations, see [model mathematics](model-mathematics.md#gp-msrm-whittle_estimate).

## 3. A response is a gain and a delay

Each modality sees the latent through a **response** $h$: the modality's signal is the convolution $(h*z)(t)$ described in [temporal kernels](temporal-kernels.md). In frequency, convolution becomes multiplication. At each frequency the response does two things: it scales the amplitude (gain) and it shifts the phase (delay).

[![A Gaussian and a haemodynamic response in time, their gain by frequency and their delay by frequency.](assets/figures/gp-align-response-frequency.svg)](assets/figures/gp-align-response-frequency.svg)

**Left:** a Gaussian response centred at 2 s and the package's default haemodynamic response (`Response.hrf()`), which peaks at 5 s. **Middle:** the haemodynamic response passes little above 0.15 Hz, so a modality seen through it carries almost no information about fast variation. Each gain is shown relative to its own maximum. **Right:** the delay each response imposes at each frequency. A symmetric response delays every frequency by its lag. An asymmetric response does not: here the delay ranges from 4 s at the slowest frequencies to almost 6 s near 0.06 Hz.

This is where timing information comes from. Two modalities driven by the same latent have Fourier coefficients whose phases differ by the difference of the two responses' delays. The fit reads that pattern across frequencies. Two consequences follow:

- **Only relative timing is identified.** Shifting the latent and every response by the same amount changes nothing observable. Delays are reported relative to a reference modality.
- **The band matters.** A delay can only be read at frequencies where both modalities have gain and the latent has variance. For an asymmetric response the package reports the time of the fitted response's peak, which is a property of the fitted shape and not a single delay shared by all frequencies.

**Try it.** Give a Gaussian response a lag and a width. The lag moves the second series and the peak of the correlation. The width smooths the series and flattens the peak, which is why a broad response carries less timing information.

<div class="gpa" data-gp-align="response">This interactive panel needs JavaScript. The figure above shows the same idea.</div>

The response in this panel has unit area, so that both series share a scale; the package normalizes responses to unit energy.

## 4. Two clocks

Modalities are usually sampled at different rates. A slow clock cannot tell a fast wave from a slower one that passes through the same samples.

[![Two waves that agree at samples taken every 2 s, and the frequency each signal frequency appears at on a 1 s and a 2 s clock.](assets/figures/gp-align-two-clocks.svg)](assets/figures/gp-align-two-clocks.svg)

**Left:** sampled every 2 s, a 0.40 Hz wave and a 0.10 Hz wave give identical values. **Right:** on a 1 s clock every frequency up to 0.5 Hz appears where it is. On a 2 s clock, frequencies above 0.25 Hz fold back, so 0.40 Hz appears at 0.10 Hz.

**Try it.** Choose a signal frequency and a sampling interval, and see which slower wave the samples are mistaken for.

<div class="gpa" data-gp-align="aliasing">This interactive panel needs JavaScript. The figure above shows the same idea.</div>

The model does not discard or pre-filter the fast modality to match the slow one. It groups the frequencies that the slow clock confuses into an **alias set** and models each set jointly, with the fast modality's coefficients at every member and the slow modality's single coefficient. This requires the slowest sampling interval to be a whole multiple of every other interval.

## 5. Aligning modalities within a person

So far there has been one latent. In a shared response model, the latent is the same for everyone, which suits recordings time-locked to a common stimulus. At rest, or whenever people respond differently, nothing is in sync across people.

`GPAlign` by default gives **each person their own latent**. People are linked through parameters: the response of each modality and the latent's spectrum are common, while time courses, maps and noise belong to each person.

$$
y_{i,m}(t) = W_{i,m}\,(h_m * z_i)(t) + \varepsilon_{i,m}(t)
$$

Here $i$ is a person, $m$ a modality, $z_i$ that person's latent, $W_{i,m}$ their map from factors to features, $h_m$ the modality's response and $\varepsilon$ private noise.

[![Three people with unrelated time courses, and the correlation of the slow series with the fast one at each lag for the same person and for different people.](assets/figures/gp-align-within-person.svg)](assets/figures/gp-align-within-person.svg)

**Left:** three simulated people. Each has an independent latent, seen directly with noise on a 1 s clock and through the haemodynamic response with noise on a 2 s clock. **Right:** the correlation between the slow and the fast series at each lag. Within a person it peaks near the response's 5 s peak, in all three. Between different people it stays near zero at every lag.

The relation between modalities repeats in every person even though the time courses do not. That repeated relation is what the model pools. `GPAlign` does not compute these correlations; it fits the response through the likelihood of sections 2 to 4. The panel only shows that the information is present without any synchrony across people. The simulation uses 900 s per person, a 3 s length scale and noise with 0.7 times the signal's standard deviation.

## 6. What people can share

People can share time courses, spatial maps, both or neither. The first two options of `GPAlign` choose among these.

[![A two-by-two grid: time courses that differ or are shared across three people, with maps that differ or repeat.](assets/figures/gp-align-sharing.svg)](assets/figures/gp-align-sharing.svg)

Each cell shows three people (P1 to P3), one factor's time course and its map over six features. Teal and orange are positive and negative weights.

| | Maps fitted freely | Maps repeat across people |
| --- | --- | --- |
| **Time courses differ** | `latent="idiosyncratic"` (default) | add `cross_modal_coupling="across_subject"` |
| **Time courses shared** | `latent="shared"` | `latent="shared"` with `cross_modal_coupling="across_subject"` |

Repeating maps need the same features in everyone, in every modality, and eight or more people. Each person then has the group's map, learned from the other people, at a strength of their own. Further options sit between the cells:

- `latent="partial"` sums a shared and an idiosyncratic time course with the same maps and responses. Each part has its own time scale.
- `cross_modal_coupling="within_subject"` gives each person maps of their own, learned from the other parts of their recordings, and keeps those that move together across modalities more than chance. Features need not match across people.
- `response_delay="partial"` lets each person's response deviate from the group's and estimates the spread.

With idiosyncratic time courses, synchrony across people is not assumed. It is measured after fitting and returned by `fit.report()`, by factor and frequency band.

## From the pictures to a fit

```python
from multimodalsrm.gp_align import GPAlign

model = GPAlign(n_factors=2, responses={"eeg": "identity", "fmri": "hrf"})
fit = model.fit(data, uncertainty="robust")
print(fit.summary())
```

The fit follows the sections above. It transforms each series (section 2), holds each estimated response's timing at several values across its bounds while fitting everything else, and then releases all parameters from the best of those (sections 3 and 4). The result reports the average delay and the peak delay of each estimated modality relative to the reference, each with an interval.

A supported delay shows that the recordings track each other with that timing. It does not show why. A slow signal common to both instruments can produce the same pattern; see [checking for a shared nuisance](api-guide.md#checking-for-a-shared-nuisance) before interpreting a delay as a physiological response.
