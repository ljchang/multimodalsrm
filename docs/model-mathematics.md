# From the model diagram to the mathematics

Both model families explain many observation streams through **one common latent response per run**, individual feature maps, and modality response filters. This page develops that shared structure, then shows where R-MSRM and GP-MSRM differ. The equations below use shared modality filters and exact latent sharing; the R pooling extensions are separate choices.

## Read the model from left to right

[![A temporal filtering matrix multiplies the shared latent matrix and an individual feature map to produce native-time observations.](assets/figures/shared-matrix-model.svg)](assets/figures/shared-matrix-model.svg)

The response acts on the **time axis**. The feature map acts on the **feature axis**. Different feature counts and sampling clocks are allowed because each stream has its own evaluation operator and participant–modality map.

| Symbol | Meaning | Dimensions or sharing |
| --- | --- | --- |
| $i,m,r$ | Participant, modality, run | Names in the nested input dictionary |
| $n,f,k$ | Native observation row, measured feature, latent factor | Distinct indices |
| $X_{imr}$ | Observed values | $T_{imr}\times P_{im}$; time × feature |
| $t_{imrn}$ | Observation time | Native to each stream |
| $M_{imr}$ | Observed-entry mask | Same shape as $X_{imr}$ |
| $Z_r$ or $z_r(t)$ | Shared latent response | Grid values $L_r\times K$, or a continuous $K$-vector |
| $h_m(u)$ | Modality response filter | Shared over people, runs and factors in this baseline |
| $W_{im}$ | Participant–modality feature map | $P_{im}\times K$; reused across runs |

### What is reused across runs?

[![One run trajectory branches through modality filters and individual mappings; new runs have new trajectories but reuse the learned filters and maps.](assets/figures/sharing-across-runs.svg)](assets/figures/sharing-across-runs.svg)

A shared run ID asserts a shared stimulus timeline. A new run has a new trajectory but reuses trained maps and filters. There is no convolution across run boundaries. Independently decoding two participants at test time gives separate estimates of the same modeled latent quantity; it does not add private trajectories to the generative model.

### A common time scale for the haemodynamic response

Let $g_a(x;b)$ be a gamma density with shape $a$ and scale $b$, zero for negative $x$. For `DilatedDoubleGamma` the unnormalized response is

$$
q(u)=g_6(u-\ell;b)-\rho\,g_{16}(u-\ell;b).
$$

Both terms use the same $b>0$. Their means after onset are $6b$ and $16b$, so their order holds throughout the allowed range. The kernel truncates and normalizes $q$ to unit $L^2$ norm as in [DoubleGamma](temporal-kernels.md). `Response.hrf()` learns $\ell$ and $b$ with $\rho=1/6$. At fixed ratio, time to peak is $\ell+b\,t_\rho$, where $t_\rho$ is the peak at unit scale and zero onset.

R-MSRM pools $\log b$ once. To match a lognormal density on the physical scale with median $m$ and log SD $\sigma$, the penalty is quadratic in $\log b$ with centre $\log m-\sigma^2$ and precision $1/\sigma^2$. This includes the $\log b$ term in the negative log density. The same rule applies to a free positive ratio.

## R-MSRM: a grid and a regularized objective

R-MSRM standardizes observations using training-only statistics for each participant–modality pair, producing $Y_{imr}$. It represents the latent signal on a grid with spacing `latent_dt` and linearly interpolates between nodes. The model is

$$
Y_{imr}=H_{imr}(h_m) Z_r W_{im}^{\mathsf T}+E_{imr}.
$$

The matrix $H$ combines response integration and evaluation at the stream's native times. If $\varphi_{r\ell}$ is a linear interpolation basis function at latent node $\ell$,

$$
H_{imr,n\ell}=\int h_m(u)\varphi_{r\ell}(t_{imrn}-u)\,du.
$$

The latent grid is discretized; observation data are not resampled onto a common clock. $E$ is residual error, not a fitted noise-variance likelihood.

The exact-shared objective can be organized as

$$
\mathcal J =
\underbrace{\sum_{imrnf}c_{imrnf}
\left[Y_{imr}-H_{imr}Z_rW_{im}^{\mathsf T}\right]_{nf}^{2}}_{\text{balanced reconstruction}}
+\lambda_W\mathcal P_W+\lambda_Z\mathcal P_Z
+\lambda_T\mathcal P_T+\mathcal P_h.
$$

The coefficients $c$ balance participant–run pairs, available modalities, native-time integration weights and observed features. Masked or support-ineligible entries have zero weight. This prevents a stream from dominating simply because it has more features or more frequent samples.

For $A$ fitted participant–modality pairs and $R$ run grids,

$$
\mathcal P_W=\frac1A\sum_{im}\frac{\lVert W_{im}\rVert_F^2}{s_{im}},
\qquad
\mathcal P_Z=\frac1R\sum_r\sum_\ell a_{r\ell}\lVert z_{r\ell}\rVert^2,
$$

$$
\mathcal P_T=\frac1R\sum_r\frac1{\Delta d_r}
\sum_{\ell=1}^{L_r-1}\lVert z_{r,\ell+1}-z_{r\ell}\rVert^2.
$$

Here $\Delta$ is `latent_dt`, $d_r=(L_r-1)\Delta$ is the numerical grid duration, and $a_{r\ell}$ are duration-normalized trapezoid weights. Pair loading scaling uses $s_{im}=1$; feature scaling uses $s_{im}=P_{im}$. The strengths are $\lambda_W=$ `loading_ridge`, $\lambda_Z=$ `latent_ridge` and $\lambda_T=\lambda_Z\tau^2$, where $\tau$ is `latent_timescale`. The latent terms therefore combine into $\lambda_Z\left(\mathcal P_Z+\tau^2\mathcal P_T\right)$. For a grid cosine mode of angular frequency $\omega$, the first difference multiplies the amplitude by $2\sin(\omega\Delta/2)$. Relative to the ridge term alone the multiplier is $1+4\tau^2\sin^2(\omega\Delta/2)/\Delta^2$, approximately $1+\tau^2\omega^2$ only for $\omega\Delta\ll1$. The deprecated `temporal_strength` sets $\lambda_T$ directly. $\mathcal P_h$ contains any configured response penalties. Exact shared latent trajectories add no graph penalty.

Training alternates latent, loading and response updates. Predictions invert the stored preprocessing to return supplied data units. These are point estimates; the regularizers do not make this a posterior sampler. See [R settings](api-guide.md#r-msrm-settings).

## GP-MSRM: a continuous prior and filtered covariance

GP-MSRM instead puts a unit-variance Matérn-3/2 prior on each latent factor. Conditional on the shared parameters, factors and runs are independent a priori:

$$
\operatorname{Cov}[z_{rk}(t),z_{r'k'}(t')]
=\mathbf 1_{r=r'}\mathbf 1_{k=k'}c_\ell(t,t').
$$

The covariance $c_\ell$ and its `length_scale` are illustrated in the [kernel guide](temporal-kernels.md#the-latent-gp-kernel-matern-32). A numeric timescale is fixed; a bounded positive `Prior` allows learning one shared timescale in supported workflows.

In supplied observation units, with independent residual noise, the baseline is

$$
x_{imrf}(t)=b_{imf}+\sum_{k=1}^K w_{imfk}
\int h_m(u)z_{rk}(t-u)\,du+\epsilon_{imrf}(t),
\qquad \epsilon_{imrf}(t)\sim\mathcal N(0,v_{im}).
$$

Offsets $b$ and noise **variances** $v$ are persistent participant–modality parameters. GP-MSRM does not internally standardize observations. Optional run baselines and correlated residuals modify this baseline and have narrower supported inference scopes.

### Why filter the covariance twice?

[![The latent covariance is filtered on both time axes, then multiplied by the feature-loading inner product and augmented with noise.](assets/figures/gp-filtered-covariance.svg)](assets/figures/gp-filtered-covariance.svg)

Each of two observations is a filtered version of the same latent drive. Their covariance therefore contains both response filters:

$$
\kappa_{mq}(t,t')=
\int\!\int h_m(u)h_q(v)c_\ell(t-u,t'-v)\,du\,dv.
$$

For observations $a=(i,m,r,f,t)$ and $b=(j,q,r',g,t')$,

$$
\operatorname{Cov}(x_a,x_b\mid\theta)
=\mathbf 1_{r=r'}\left(\mathbf w_{imf}^{\mathsf T}\mathbf w_{jqg}\right)
\kappa_{mq}(t,t')+\mathbf 1_{a=b}v_{im}.
$$

The loading dot product controls feature relationships; the filtered covariance controls temporal relationships. The diagonal noise term is measurement variance. Matrix shading in the illustration is schematic, not an empirical covariance estimate.

### MAP, posterior sampling and prediction

The latent GP is marginalized when fitting the supported parameter targets. For eligible scalar observations in a run, the Gaussian negative log likelihood contains

$$
\frac12(x_r-\mu_r)^{\mathsf T}C_r^{-1}(x_r-\mu_r)
+\frac12\log|C_r|+\frac{N_r}{2}\log(2\pi).
$$

MAP adds the negative log prior and finds a parameter point. Posterior inference samples the supported parameter target. Latent responses are inferred conditionally afterward. Frozen MAP prediction holds training parameters fixed; posterior prediction can mix over parameter draws. Conditional uncertainty and parameter uncertainty are distinct.

`linear_algebra` chooses how these calculations are carried out. Dense and grouped paths target the same chosen covariance; state-space and spectral paths have explicitly documented response/approximation restrictions. Choosing a backend is independent of choosing MAP versus posterior inference.

## Frequency-domain estimation of responses

Both estimators work with windowed Fourier coefficients of each series. Write $H_m(\omega)=\int h_m(u)e^{-i\omega u}\,du$ for the transfer function of modality $m$'s response. A delay $d$ contributes the factor $e^{-i\omega d}$ and a Gaussian of width $s$ the factor $e^{-s^2\omega^2/2}$, which is why timing and smoothing are separable across frequencies.

### R-MSRM: `estimate_responses`

Each run is split in two. The model is fitted with every response held fixed on one half, giving loadings $\widehat W_{im}$, and the response is estimated on the other half; then the halves are exchanged. Loadings of a weakly coupled modality are regressions on a latent built under the assumed responses, so estimating on the same data would carry the assumed lag into the estimate.

Let $y_{im}(\omega)$ be the windowed transform of participant $i$'s standardized features in modality $m$ on the held-out half. The model at each frequency is

$$
y_{im}(\omega)=a_m(\omega)\,\widehat W_{im}\,z(\omega)+\varepsilon_{im}(\omega),
\qquad a_m(\omega)=g_m\,\widetilde H_m(\omega),
$$

with one latent vector $z(\omega)$ shared by everyone, a gain $g_m$ per modality and noise of variance $v_m$ (one per frequency band with `noise_bands`). The latent has a free covariance at every frequency and is profiled out. The latent penalty affects this objective only through the cross-fitted loadings $\widehat W_{im}$. With

$$
r(\omega)=\sum_m\frac{\overline{a_m}}{v_m}\sum_i\widehat W_{im}^{\mathsf T}y_{im}(\omega),
\qquad
Q(\omega)=\sum_m\frac{|a_m|^2}{v_m}\sum_i\widehat W_{im}^{\mathsf T}\widehat W_{im},
$$

and the fitted latent's standardized energy $e(\omega)=r^{\mathsf H}Q^{+}r$, the objective minimized over response parameters, gains and noise levels is

$$
\sum_\omega\left[\sum_m n_m\log v_m+\sum_{i,m}\frac{\lVert y_{im}(\omega)\rVert^2}{v_m}
+\rho\bigl(e(\omega)\bigr)\right],
\qquad
\rho(e)=\begin{cases}\log e+1-e,&e>1\\0,&e\le 1,\end{cases}
$$

where $n_m$ counts modality $m$'s features over participants. Nothing is inverted per modality, so a modality may have fewer features than the model has factors. The reference modality's response and gain are fixed, which is what makes the others identified.

A window mixes neighbouring frequencies, so the coefficient at $\omega$ carries the response near $\omega$, not at it. $\widetilde H_m$ is therefore the part of the windowed coefficient that is coherent with the windowed latent,

$$
\widetilde H_m(\omega)=
\frac{\sum_j|G(\delta_j)|^2\,S(\omega+\delta_j)\,e^{i\delta_jd_m}\,H_m(\omega+\delta_j)}
{\sum_j|G(\delta_j)|^2\,S(\omega+\delta_j)},
$$

with $G$ the window's transform, $d_m$ the delay by which modality $m$'s window is shifted and $S$ the latent's spectrum, taken flat in the first round and fitted from the previous round after that. Without this a wide response on a short recording is estimated too narrow.

### GP-MSRM: `whittle_estimate`

For series $a$ with window $g_a$ and $n$ samples, let $J_a(\omega_k)=n^{-1/2}\sum_t g_a(t)\,x_a(t)\,e^{-i\omega_kt}$. The exact likelihood treats all observations of a run jointly. The Whittle approximation treats coefficients at different frequencies as independent, so the negative log likelihood is a sum over frequencies,

$$
\sum_k\left[\log\bigl|\Gamma(\omega_k)\bigr|
+\bigl(J(\omega_k)-\mu(\omega_k)\bigr)^{\mathsf H}\Gamma(\omega_k)^{-1}\bigl(J(\omega_k)-\mu(\omega_k)\bigr)\right],
$$

to which the same priors as the MAP objective are added. $\mu$ is each series' offset times its window's transform. Three choices define $\Gamma$.

**Debiased moments.** The second moments are those of the finite, windowed, possibly masked record, not the continuous spectrum:

$$
\operatorname E\bigl[J_a(\omega_k)\overline{J_b(\omega_k)}\bigr]
=\sum_\tau C_{ab}(\tau)\,r_{ab}(\tau)\,e^{-i\omega_k\tau},
\qquad
r_{ab}(\tau)=\frac1{\sqrt{n_an_b}}\sum_t g_a(t+\tau)g_b(t),
$$

where $C_{ab}$ is the model's time-domain covariance from the section above. Windows, missing samples and aliasing therefore cost no bias in the moments themselves.

**Alias sets.** A modality sampled every $R$ steps of the finest clock has coefficients that repeat in the frequency index, so coefficients that alias onto one another are modelled jointly as one set and different sets are treated as independent. This requires the slowest sampling interval to be a whole multiple of every other.

**Coherent signal moments.** A finite window mixes neighbouring frequencies. Using every residual cross-moment as independent signal at each frequency can favour a second solution with inflated loadings and a wide response. Instead, project onto the latent coefficients in the alias set $A_k$. With $z_j$ the latent coefficient at fine frequency $j$, the signal moment for one factor is approximated by

$$
\Gamma^{\text{sig}}_{bc}(k)\simeq
\sum_{j\in A_k}\frac{\Gamma_{b z_j}\,\overline{\Gamma_{c z_j}}}{\Gamma_{z_j z_j}}.
$$

Even with equal sampling intervals, several frequencies can fold into the same observed bin. If the two responses attenuate them differently, one observed signal cannot predict the other perfectly. Projecting onto a single coefficient loses this conditional variance. For finest step $d$ and GP length scale $\ell$, the internal latent step is $d/q$ with $q=\max(1,\lceil 2d/\ell\rceil)$. Less than 1% of the Matérn-3/2 power lies above this grid's Nyquist frequency. For an estimated length scale the grid uses the lower prior bound throughout the fit. Observation counts and durations stay fixed.

For $q=1$ the latent window is rectangular and the data taper over 10% of the record at each end. For $q>1$ both projections use a Tukey window with the taper limited to about two length scales at either end. This limits correlation of neighbouring bins as the recording grows. Independence between sets and between latent coefficients remains an approximation. Long gaps still distort the moments.

Private noise is white, or with `noise="diag_ou"` white plus one Ornstein–Uhlenbeck process per feature, with a variance per participant and modality and a length scale per modality.

Standard errors come from the inverse Hessian at the estimate with the factor rotations, along which the objective is flat, removed. Peak delay and relative width follow by the delta method. The relative width of modality $m$ is $\operatorname{sign}(\Delta)\sqrt{|\Delta|}$ with $\Delta=s_m^2-s_{\text{ref}}^2$ the difference of squared response spreads; its error is taken from $\Delta$'s and is undefined where the spreads are equal.

With `uncertainty="robust"`, weight each participant's conditional likelihood by raising it to a power $w_i$ before integrating out the latent. The priors stay fixed. For the resulting negative log posterior $L$, Hessian $H$ and selector $P$ for response parameters, participant influence is $a_i=-P H^{-1}\partial_{w_i}\nabla L$ at all weights one. The covariance is $n/(n-1)\sum_i(a_i-\bar a)(a_i-\bar a)^\mathsf T$. Intervals use Student t with $n-1$ degrees of freedom. This first-order approximation measures participant variation conditional on one recording. It cannot measure variation common to all participants.

### The coupling test

With `coupling="blocks"`, the estimators call [the same cross-participant test](api-guide.md#checking-coupling-across-participants) on the original observations. For each split $s$ and block $b$, let $C_{sb}(\tau)$ denote the lagged cross-covariance matrix of the two groups' projected signals, including the block weights. The test takes the maximum over delays of the mean over splits of $\|\sum_b C_{sb}(\tau)\|_F^2 / k$, where $k$ is the diagnostic rank. Each sign pattern multiplies the contributions from a block by the same sign in all splits. Reflected blocks share signs when they are grouped. This tests alignment at a common delay. The [decision about a fitted peak delay](api-guide.md#evidence-for-a-fitted-delay) also checks held-out alignment, subgroup agreement and consistency with the fitted value.

### Legacy phase surrogates

With `surrogates=N` both estimators compare each estimated modality with phase-randomized surrogates. A surrogate multiplies that modality's coefficients by $e^{i\varphi(\omega)}$ with an independent uniform phase per frequency, which keeps its spectrum and its agreement across participants and features and removes any phase relation to the other modalities. The data and every surrogate are refitted in full, and

$$
p=\frac{1+\#\{\text{surrogate objectives}\le\text{observed objective}\}}{S+1}
$$

for $S$ surrogates, so at least 19 are needed to reach $p=0.05$. The GP test randomizes around each series' fitted mean on the untapered likelihood. The R-MSRM test uses a sine window, every second frequency, and surrogates of both halves of each run with each half's loadings re-paired to its surrogate, because loadings pair the modalities' factors by their half's chance agreement.

## Connect the math to a modeling decision

| Scientific or computational choice | API setting | What changes |
| --- | --- | --- |
| Latent dimension | `n_factors` | Number of columns in $Z$ and $W$ |
| R grid resolution | `latent_dt` | Latent interpolation basis and numerical grid |
| R latent smoothness | `latent_timescale` | Correlation time of the penalty on squared latent derivatives |
| GP latent timescale | `length_scale` | Prior correlation $c_\ell$ |
| Modality lag and smoothing | `Response(kernel, ...)` | Filtering operator $H$ or filtered covariance $\kappa$ |
| Fixed versus learned response | `estimate`, `fixed`, `bounds` | Which response parameters enter optimization/sampling |
| GP parameter uncertainty | `inference` | MAP parameter point or posterior draws |
| GP numerical representation | `linear_algebra` | Computation and approximation restrictions |

Rotations/sign changes can represent equivalent latent factors. Timing conventions and anchors help define reporting coordinates; they do not prove physiological timing. Strong prediction, successful optimization, response recovery and calibrated uncertainty are separate claims.

## White papers and figure provenance

The three model diagrams are reproduced from the September 18 implementation white papers in `shared-response-models`:

- [R-MSRM methods and exact objective](https://github.com/ljchang/shared-response-models/blob/dd009e519919d38e978d54de9eedc1b1c8b14a9f/docs/whitepaper/R_MSRM.md).
- [GP-MSRM probability model and covariance derivation](https://github.com/ljchang/shared-response-models/blob/dd009e519919d38e978d54de9eedc1b1c8b14a9f/docs/whitepaper/GP_MSRM.md).

Those are historical audits with earlier package names and inference limits. This guide adapts the model explanation to the current standalone API. In particular, the current supported posterior can use multiple factors, a learned shared timescale, and explicit structured-response quadrature. Use the [current capability matrix](capabilities.md) for supported combinations and separate validation boundaries. See [figure provenance](figure-provenance.md) for the source versions and reproduction commands.
