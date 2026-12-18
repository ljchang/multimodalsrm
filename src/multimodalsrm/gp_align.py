"""Experimental GP multimodal alignment for simultaneous recordings."""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ._alignment_covariance import ParticipantHessian
from ._alignment_report import alignment_report
from ._common_rank import CommonRank, common_rank
from ._conditional_timing import ConditionalTiming, _conditional_timing
from ._pairing import PairingResult, evaluate_pairing
from ._parcel_alignment import ParcelAlignment, fit_alignment, parcel_indices
from ._projected_pairing import ProjectedPairingResult
from ._response_pooling import ResponsePool
from ._spatial_factors import SpatialWhittle
from .bayesian._backend import runtime
from .bayesian.fitting import initial_points
from .bayesian.whittle import Timing, _better, _interior, _WhittleFit
from .bayesian.whittle_likelihood import CoherentWhittle
from .data import normalize_data


@dataclass
class GPAlignResult:
    """Experimental estimates conditional on coupling, with no test of its origin.

    The fitted loadings follow keys in participant, modality, feature order.
    Use peak_delay[modality].interval(0.95) for conditional intervals. The
    individual_fraction is a model parameter, fixed at one for individual
    drives. Use report() for measured synchrony. The spectrum records
    fitted lengths and their shares of unit latent variance.
    latent identifies the selected model. search["requested"] records the
    requested mode, and search["objectives"] includes the alternatives.
    pairing holds optional participant pairing tests by estimated modality.
    With hierarchical pooling, peak_delay and kernels describe the group.
    individual_peak_delay and individual_kernels are indexed by person,
    then target. spread and zero_probability give posterior mean SDs and
    probabilities of exact pooling by target and coordinate. The search,
    objective and x describe the initial common fit in this case.
    With spatial restrictions, loadings contains only the effective common
    maps. private_loadings maps (person, modality) to a feature-by-private
    matrix. common_rank records the retained paired rank when cross_modal
    is enabled. Columns beyond that rank are inactive.
    With parcel alignment, alignment.transforms[person][label] stores
    the native-to-aligned block for row vectors. alignment.indices gives
    its native indices. Both common and private loadings, x and posterior
    reconstruction use the original, native feature order.
    """

    latent: str
    individual_fraction: float
    spectrum: dict
    peak_delay: dict
    kernels: dict
    loadings: np.ndarray
    keys: list
    objective: float
    search: dict
    hessian: dict
    covariance: np.ndarray
    x: np.ndarray
    _problem: object = field(repr=False)
    _noise: str = field(repr=False)
    pairing: dict[str, PairingResult | ProjectedPairingResult] = field(default_factory=dict)

    individual_kernels: dict = field(default_factory=dict)
    individual_peak_delay: dict = field(default_factory=dict)
    spread: dict = field(default_factory=dict)
    zero_probability: dict = field(default_factory=dict)
    common_rank: int | None = None
    private_loadings: dict = field(default_factory=dict)
    private_lengths: dict = field(default_factory=dict)
    alignment: ParcelAlignment | None = field(default=None, repr=False)

    @cached_property
    def _posterior(self):
        # The private axes are orthogonal to all effective common maps.
        # They drop out of the conditional common posterior exactly.
        # Use an untapered window for reconstruction, as in infer_latent.
        lik = CoherentWhittle(
            self._problem,
            self._noise,
            taper=0.0,
            latent=self.latent,
            spectrum=self.spectrum["family"],
        )
        responses = None
        if self.individual_kernels:
            responses = np.tile(self.x[: lik.n], (lik.people, 1))
            for i, kernels in enumerate(self.individual_kernels.values()):
                for m, k in kernels.items():
                    for q in self._problem.responses[m].free_parameters:
                        responses[i, self._problem.indices["filter", m, q]] = getattr(k, q)
        runs = {}
        for run in lik.struct:
            resolution = {} if self.latent == "individual" else None
            posterior = lik.drive_posterior(
                self.x, run, self.individual_fraction, resolution=resolution, responses=responses
            )
            runs[run] = (*posterior, resolution)
        return lik, runs

    def infer_latent(self):
        """Return run to times, shared mean and participant to individual mean.

        Arrays contain the common factors only, time by factor on the
        internal fine grid in fitted loading coordinates. Add the shared
        and individual means to get a total drive.
        Interpolation above an observation's Nyquist frequency relies on the GP.
        """
        lik, runs = self._posterior
        names = list(dict.fromkeys(s for s, _ in self._problem.groups))
        out = {}
        for run, (z, *_) in runs.items():
            st = lik.struct[run]
            means = np.fft.ifft(z, axis=0, norm="ortho").real
            out[run] = dict(
                times=st.origin + st.dt0 * np.arange(st.N),
                shared=means[:, 0],
                individual={name: means[:, j + 1] for j, name in enumerate(names)},
            )
        return out

    def report(self, bands=None):
        """Describe factor contributions and synchrony. Neither identifies a source.

        bands maps names to half-open frequency intervals in Hz. The default
        splits at .05 and .15 Hz. Synchrony uses positive frequencies within
        all observed clocks. The individual model estimates it after fitting
        with a correction for reconstruction loss and aliasing. Estimates
        can fall outside [0, 1]. Empty bands have undefined ratios. Each band gives
        power per factor and modality shares. See the API guide for the
        rotation conventions and interpretation. For spatial fits, private
        lists separate one-view maps and their Matérn lengths in seconds.
        They contribute to neither common-factor shares nor synchrony.
        For named cross_modal modes, spatial_screen gives initial templates,
        threshold, rank and a global randomization p-value, including when
        no pair survives. Pooled fits give singular_values. Anchored and
        operator fits give scores and retained zero-based candidate indices.
        When a pair survives, fitted repeats the diagnostic at the final
        group response without a p-value. A lower rank triggers a warning
        in both spatial_screen and the peak status. These modes preserve
        the screen orientation. Operator fits have no common sign, so
        synchrony fractions are NaN and power remains available.
        With align, alignment gives the reference participant, iteration
        count and mean pairwise profile cosines before and after rotation,
        by parcel and as a size-weighted average across defined parcels.
        min_rank is the smallest numerical rank across participants of
        the final Procrustes product, or None for an unchanged singleton.
        A rank below parcel size leaves some axes undetermined.
        """
        lik, runs = self._posterior
        if bands is None:
            bands = {"low": (0, 0.05), "middle": (0.05, 0.15), "high": (0.15, np.inf)}
        for lo, hi in bands.values():
            if not 0 <= lo < hi:
                raise ValueError("expected increasing nonnegative band edges")
        result = alignment_report(self, lik, runs, bands)
        if self.private_loadings:
            result["private"] = dict(loadings=self.private_loadings, lengths=self.private_lengths)
        if self.common_rank is not None:
            result["common_rank"] = self.common_rank
        if "spatial_screen" in self.search:
            result["spatial_screen"] = self.search["spatial_screen"]
        if self.alignment is not None:
            result["alignment"] = self.alignment.diagnostics
        return result


class GPAlign(_WhittleFit):
    """Experimental Whittle alignment of simultaneous multimodal data.

    Each run needs all participants and modalities, simultaneous on a common
    time axis. The default independent drives link participants only through
    parameters. Explicit time-locked references are "shared" for complete
    synchronization and "joint" for an estimated mixture. The mixture
    shares filters, maps and spectra, with a Normal(0, 3) logit prior.
    A joint search also considers both pure models with no logit penalty,
    returning the best penalized objective and its actual latent mode.
    Data, features, responses, priors, noise, length_scale and reference use
    the WhittleEstimator conventions. Supply all modalities explicitly.
    With individual drives, spectrum="two_matern" learns shorter and longer
    length scales on either side of length_scale and their variance shares.
    The default "single" uses the Whittle length_scale setting.
    pooling="common" fits one response per modality. With individual
    drives and one Gaussian or dilated HRF target, pooling="hierarchical"
    integrates personal lag and log scale deviations and their spreads,
    conditional on the common fit's loadings, noise and latent spectrum.

    With two views and individual drives, private={"fmri": 1} reserves
    one residual principal direction per person for an independent Matérn
    process on the fMRI clock. Each requested modality has its own fitted
    length and each line its own loading amplitude. Common maps cannot
    use that axis. Extra private structure can still attract common maps.

    Private alone and cross_modal=True estimate pairs using spectral CCA
    on leading PCs filtered by the other view's initial response. They
    retain directions whose average correlation exceeds the largest mean
    leading correlation in 99 phase rotations. Private lines are estimated
    in the remaining space. With cross_modal=True the common maps must
    follow those pairs, with relative gains set by projected RMS and
    initial filter gain. Only one multiplier per pair and person is fitted.
    features is then an upper bound. If no pair survives the peak is NaN.

    Set cross_modal="pooled" for matching feature spaces across people
    (same order, units and polarity after any alignment). It needs eight
    or more independent people. It pools ridge-regularized cross-spectra
    over all features. Each person's axes use that person's cross-spectrum
    applied to opposite-view templates estimated on the other people.
    Only spatial maps are pooled. The initial responses set the filters.
    Both views use the inverse covariance with a ridge equal to the trace
    divided by the total slow samples. Normalize each cross-map to unit
    Frobenius norm so each person has equal weight. As with True, keep
    the resulting directions fixed while fitting the Whittle amplitudes.
    Reusing the same data can pull timing toward the starting template.
    The fitted-response check only compares ranks. It neither reselects
    maps nor validates their identities, the lag or the width.

    To align one view before both pooled screens, supply
    align={"view": "fmri", "method": "connectivity", "parcels": labels}.
    Use a vector of labels in feature order or a participant-to-vector
    mapping. Parcel sizes may vary by label but must match across people.
    Four orthogonal Procrustes steps align voxel profiles against each
    person's own standardized parcel means. Start with the first person
    sorted by repr, then use averages of the other aligned profiles.
    Singletons stay fixed. This needs recurring connectivity and assumes
    that the coupled direction follows the same transformation. Specify
    this choice before testing. The other view must already correspond.

    Require the first singular value to exceed the largest of 99
    participant sign-flip maxima. The global screen assumes independent,
    sign-symmetric maps under the null. Its p-value concerns consistent
    spatial association. With nine or more people, screen further values
    against the largest leading value of 99 balanced participant contrasts
    (extra_threshold). For odd counts each contrast omits one person and
    rescales to equal energy. This estimates the noise floor assuming
    exchangeable fluctuations about a common mean map. It is a rank
    heuristic with no per-direction p-values. With eight people use the
    global threshold throughout.
    Screening does not test participant identity or validate a peak. Temporally
    synchronized participants can violate its independence assumption.
    A shared nuisance may also produce consistent maps. Use the
    separate pairing test for identity. Loading t statistics after fitting
    are descriptive because rank and spatial orientation are selected.

    With cross_modal="anchored" only the reference features must match.
    For each person, learn up to features ordered directions from the
    other people's mean filtered reference power matrix. Each matrix
    uses ridge-regularized spectra and has trace one. Orient the largest
    entry of each axis positively. Predict a personal target map from
    the cross-spectrum along each axis. Compare its squared norm with
    99 independent phase rotations of the reference, shared across its
    channels at each frequency. Average the energy relative to each
    person's randomization mean and keep scores above every null maximum.
    Recurring reference-only structure can exhaust the candidate axes.

    With cross_modal="operator" neither view needs registered features.
    Within each person use the SVD of the real ridge cross-spectrum after
    filtering. Compare ordered singular values with those after a quarter
    cycle shift at every positive frequency. Normalize differences by
    the sum of each pair, then divide each order's group sum by its
    across-person Euclidean norm. Keep a leading sequence above all null
    maxima from swapping the two spectra independently by person (all
    assignments through ten people, otherwise 999 random assignments).
    This tests a common response phase. Similar singular values can mix
    sources, and their order does not establish factor correspondence.

    latent="shared" with cross_modal="pooled" is the one spatial option
    with a drive common to everyone. It assumes time-locked recordings and
    registered features in both views. The screen and lines are those of
    the pooled option. The fit then estimates one signed amplitude per
    person and pair for a single shared drive. Private factors and the
    joint model are not available with it.

    Both options require at least eight independent participants and
    latent="individual". Neither aligns time across people. The nulls
    assume phase invariance under the stated rotations. Transients or
    shared nuisance can violate this. The p-value tests global association,
    not exact rank, participant identity, or the accuracy of timing.
    Choose the mode and initial kernels before examining the results.
    Both keep the selected lines fixed and repeat the rank diagnostic
    at the fitted kernels just as for pooled fits.

    Use equal FFT periods (sample count times sample interval) within each
    run, white or diag_ou noise and at least features plus private rank
    channels in each view. A poor filter template or overlapping spatial
    maps can hide a real association. Intervals condition on the selected
    axes and ranks. This screen never establishes coupling or timing.
    """

    def __init__(
        self,
        data,
        *,
        features,
        responses,
        priors,
        latent="individual",
        noise="diag_ou",
        length_scale=3.0,
        spectrum="single",
        pooling="common",
        private=None,
        cross_modal=False,
        align=None,
        reference=None,
    ):
        if latent not in ("individual", "joint", "shared"):
            raise ValueError("latent must be 'individual', 'joint' or 'shared'")
        self.latent = latent
        self._data = self._validate(data, responses)
        if align is not None and cross_modal != "pooled":
            raise ValueError('align requires cross_modal="pooled"')
        self._alignment = None if align is None else parcel_indices(self._data, align)
        self._setup(
            data, features, responses, priors, noise, length_scale, reference, 16, latent, spectrum
        )
        if not isinstance(cross_modal, bool) and cross_modal not in (
            "pooled",
            "anchored",
            "operator",
        ):
            raise ValueError("cross_modal must be boolean, 'pooled', 'anchored' or 'operator'")
        self.cross_modal = cross_modal
        if private is None:
            private = {}
        if cross_modal or private != {}:
            self.likelihood = SpatialWhittle(self.likelihood, private, cross_modal, self.reference)
        if pooling not in ("common", "hierarchical"):
            raise ValueError("pooling must be 'common' or 'hierarchical'")
        self._pool = ResponsePool(self) if pooling == "hierarchical" else None
        self.scans = self._scan_grid(2.5, 4)

    @staticmethod
    def _validate(data, responses):
        data = normalize_data(data)
        if len(responses) < 2:
            raise ValueError("need simultaneous recordings of at least two modalities")
        runs = set(next(iter(data.values())))
        for person in data.values():
            if not runs or set(person) != runs:
                raise ValueError("all participants must have the same runs")
            for views in person.values():
                if views.keys() != responses.keys():
                    raise ValueError("all participants need every modality in each run")
                if max(v.times[0] for v in views.values()) >= min(
                    v.times[-1] for v in views.values()
                ):
                    raise ValueError("modalities must overlap in time")
                if any(not np.all(v.mask) for v in views.values()):
                    raise ValueError(
                        "GPAlign requires complete observations without missing samples"
                    )
        return data

    def select_rank(self, data=None) -> CommonRank:
        """Screen for zero, one or two common directions by held-person relative phase.

        Requires individual drives and two complete views with a fixed
        reference. This exploratory score neither tests pairing nor changes
        the fitted model. Choose features explicitly when fitting.
        """
        if data is None:
            p = self.problem
            runs = self.likelihood.struct
        else:
            p = self._problem(self._validate(data, self.problem.responses))
            runs = self.likelihood._runs(p)
        return common_rank(self, p, list(runs.values()))

    def fit_conditional(self, data=None, *, robust=False) -> ConditionalTiming:
        """Estimate haemodynamic timing conditional on the fast reference.

        Experimental alternative for many weak target channels. Requires one
        run, one individual factor, a multichannel Identity reference and
        Response.hrf() with fixed ratio. Uses the filter priors and GP length
        scale, estimates sensor spectra and integrates out the target maps.
        This regression does not estimate synchrony or test coupling.

        Return a kernel, peak_delay (a Timing) and loading_weight. With
        robust=True use participant scores and a t interval. Both intervals
        condition on the estimated reference and noise model.
        """
        if isinstance(self.likelihood, SpatialWhittle):
            raise ValueError("conditional timing does not use spatial factors")
        if self._pool is not None:
            raise ValueError("conditional timing requires common pooling")
        if self.likelihood.spectrum != "single":
            raise ValueError("conditional timing requires the single spectrum")
        if data is None:
            data = self._data
        else:
            data = self._validate(data, self.problem.responses)
            if data.keys() != self._data.keys():
                raise ValueError("expected the original participants")
        return _conditional_timing(self, data, robust)

    def _rotations(self, v):
        # Paired columns have a fixed orientation in observation space.
        return None if self.cross_modal else super()._rotations(v)

    def _orient(self, lik, d, x0, best, runs, *, screen=False):
        if self.cross_modal:
            # A single-view sign reversal is outside the paired model.
            return best
        return super()._orient(lik, d, x0, best, runs, screen=screen)

    @cached_property
    def _participant_hessian(self):
        return ParticipantHessian(self)

    def _covariance(self, v, d, rtol=1e-9, *, robust=False):
        lik = self.likelihood
        if self.latent != "individual" or self._finite_differences or lik.people == 1:
            return super()._covariance(v, d, rtol, robust=robust)
        try:
            columns = self._participant_hessian.solve(v, d, rtol)
        except np.linalg.LinAlgError:
            # Retain the original eigensystem checks at singular solutions.
            return super()._covariance(v, d, rtol, robust=robust)
        if robust:
            scores = lik.participant_influence(v, d, columns)
            scores = scores - scores.mean(axis=0)
            cov = lik.people / (lik.people - 1) * (scores.T @ scores)
        else:
            cov = columns[list(self.free.values())]
        return cov, dict(method="participant blocks", dropped=0, negative=0)

    def _loading_groups(self):
        """Rows whose factors share one rotation."""
        if self.latent != "individual":
            return [np.arange(self.likelihood.nk)]
        groups = {}
        for i, (person, _, _) in enumerate(self.problem.keys):
            groups.setdefault(person, []).append(i)
        return list(groups.values())

    def _loading_start(self, lik, data, x):
        """Align initial loadings by back-projecting through the starting responses."""
        _, jnp, _, _ = runtime()
        p = self.problem
        groups = self._loading_groups()
        grams = [np.zeros((len(rows), len(rows))) for rows in groups]
        offset = np.asarray(p.arrays(jnp.asarray(x))[1])
        for run, st in lik.struct.items():
            J = np.asarray(data[run]["J"]) - offset[st.keys, None] * np.asarray(data[run]["window"])
            gain = np.asarray(lik._set_gain(st, jnp.asarray(x)))
            # Put each feature's matched coefficients on the latent clock.
            z = np.zeros((len(st.keys), st.S, gain.shape[-1]), complex)
            for block, index in enumerate(st.members):
                r, c, a = np.nonzero((st.set_blk == block)[:, :, None] & st.set_member)
                y = J[index[:, None], st.set_idx[r, c]]
                y = np.where(st.set_sgn[r, c] < 0, y.conj(), y)
                z[index[:, None], r, a] = y * gain[r, c, a].conj()
            z = z.reshape(len(z), -1)
            for idx, gram in zip(groups, grams):
                _, rows, local = np.intersect1d(idx, st.keys, return_indices=True)
                group = z[local]
                gram[np.ix_(rows, rows)] += (group @ group.conj().T).real
        W = x[: lik.nk * lik.K].reshape(lik.nk, lik.K)
        for idx, gram in zip(groups, grams):
            norm = np.sqrt(np.maximum(gram.diagonal(), 1e-20))
            _, vectors = np.linalg.eigh(gram / np.outer(norm, norm))
            basis = vectors[:, ::-1][:, : lik.K]
            W[idx, : basis.shape[1]] = (
                basis
                * np.linalg.norm(W[idx], axis=1, keepdims=True)
                * np.sqrt(len(idx) / basis.shape[1])
            )
        if lik.K == 1 and W[p.keys.index(p.anchor), 0] < 0:
            W *= -1
        return x

    @cached_property
    def _endpoints(self):
        # Compile once per mode, also when fit() is reused with new observations.
        return [
            GPAlign(
                self._data,
                latent=mode,
                noise=self.noise,
                reference=self.reference,
                features=self._spec["features"],
                responses=self._spec["responses"],
                priors=self._spec["priors"],
                length_scale=self._spec["length_scale"],
            )
            for mode in ("shared", "individual")
        ]

    def _candidates(self, p, d, runs, objectives, axes=None):
        """Compare the original free start with scans or a nested start."""
        lik = self.likelihood
        initial = initial_points(p, 1, 0)[0]
        if self.cross_modal:
            x0 = initial.copy()
            x0[: axes.size] = axes.ravel()
        else:
            x0 = self._loading_start(lik, d, initial.copy())
        e = lik.start_extras()

        def release(u):
            fit = self._solve(lik, d, u)
            runs.append(fit)
            return self._orient(lik, d, x0, fit, runs, screen=True)

        best = release(np.r_[p.to_unconstrained(_interior(p, x0)), e])
        objectives[self.latent + "_start"] = best["objective"]
        if self.cross_modal and not axes.any():
            objectives[self.latent] = best["objective"]
            return self, best
        if self.latent != "joint":
            # Use the Whittle scan unchanged for the shared model. For
            # independent drives start with the person-specific directions.
            # A shared drive on pooled lines also starts from those lines.
            free_start = self.latent == "shared" and not self.cross_modal
            trial, _, scan_runs = self._search(lik, d, initial if free_start else x0)
            runs.extend(scan_runs)
            if _better(trial, best):
                best = trial
            objectives[self.latent] = best["objective"]
            return self, best

        # The logit penalty diverges at 0 and 1. Keep exact endpoint
        # models as separate candidates with no free fraction parameter.
        ends = [m._candidates(p, d, runs, objectives) for m in self._endpoints]
        for model, endpoint in ends:
            if endpoint["failed"]:
                continue
            # The two pure fits may favor different lags. Release each
            # one prior SD into the corresponding tail of the logit prior.
            logit = 3.0 if model.latent == "individual" else -3.0
            trial = release(np.r_[endpoint["u"], logit])
            if _better(trial, best):
                best = trial
        objectives["joint"] = best["objective"]
        selected = self
        for model, endpoint in ends:
            if _better(endpoint, best):
                selected, best = model, endpoint
        return selected, best

    def fit(
        self,
        data=None,
        *,
        robust=False,
        hessian=True,
        pairing=False,
        pairing_templates=None,
        pairing_designs=None,
    ):
        """Fit once or reuse the compiled estimator on a matching roster and clocks.

        Common fits use the inverse Hessian. Hierarchical fits use conditional
        posterior SDs. With independent drives the Hessian solve exploits
        the participant blocks. The original dense checks remain the fallback
        at singular fits and can be expensive. For very large exploratory
        fits use hessian=False to skip uncertainty. Robust errors use
        participant influences and t quantiles, conditional on the recording.
        With pairing=True test participant identity against the reference
        for each estimated target. The default lag scan (±15 s) requires
        coincident complete clocks. After participant-specific regression
        use pairing_templates (a fixed kernel per target) and pairing_designs
        as in evaluate_pairing. These affect only the tests, never the fit.
        """
        lik = self.likelihood
        if data is None:
            p, d = self.problem, lik.data
            data = self._data
        else:
            data = self._validate(data, self.problem.responses)
            p = self._problem(data)
            d = lik.data_for(p)
        if lik.missing:
            raise ValueError("GPAlign requires regular clocks without missing samples")
        if robust and (not hessian or lik.people < 2):
            raise ValueError("robust errors require hessian=True and two or more people")
        targets = [m for m in self.estimated if m != self.reference]
        if not pairing and (pairing_templates is not None or pairing_designs is not None):
            raise ValueError("pairing templates and designs require pairing=True")
        if pairing_templates is not None and (
            set(pairing_templates) != set(targets)
            or any(t is None for t in pairing_templates.values())
        ):
            raise ValueError("provide one pairing template per estimated target")
        evidence = {}
        if pairing:
            for m in targets:
                options = (
                    dict(rank=lik.K)
                    if pairing_templates is None
                    else dict(template=pairing_templates[m])
                )
                evidence[m] = evaluate_pairing(
                    data, self.reference, m, designs=pairing_designs, **options
                )
        runs, objectives = [], {}
        alignment = None if self._alignment is None else fit_alignment(data, *self._alignment)
        axes, spatial = None, {}
        if isinstance(lik, SpatialWhittle):
            d, axes, spatial = lik.spatial_data(data, d, alignment)
        model, best = self._candidates(p, d, runs, objectives, axes)
        evaluations = sum(r["evaluations"] + r.get("relative_checks", 0) for r in runs)
        search = dict(
            settled=best["settled"],
            stop=best["stop"],
            gradient=best["gradient"],
            evaluations=evaluations,
            objectives=objectives,
            requested=self.latent,
            anchor_restarts=best.get("anchor_restarts", 0),
            relative_updates=best.get("relative_updates", []),
        )
        search.update(spatial)
        result = model._result(p, d, best, search, evidence, hessian, robust)
        result.alignment = alignment
        if "spatial_screen" in spatial and result.common_rank:
            screen = result.search["spatial_screen"]
            fitted = lik.fitted_screen(data, result.kernels, alignment)
            screen["fitted"] = fitted
            if fitted["rank"] < result.common_rank:
                warning = "fitted response loses spatial support"
                if not fitted["rank"]:
                    warning = "no common direction at fitted response"
                screen["warning"] = warning
                for timing in result.peak_delay.values():
                    timing.status += f" ({warning})"
        return result

    def _result(self, p, d, best, search, evidence, hessian, robust):
        lik = self.likelihood
        v = lik.physical(best["u"])
        x = v[: lik.n]
        extras = self._extras(lik, v)
        hits, bounded = self._bounds(x, extras)

        def status(m, negative=False):
            if not best["settled"] or negative:
                return "not converged"
            if m in bounded or self.reference in bounded:
                return "at bound"
            return "untested"

        empty = self.cross_modal and search["paired_rank"] == 0
        personal = {}
        if empty:
            cov = np.full((len(self.free), len(self.free)), np.nan)
            info = dict(method="none", negative=0, dropped=0)
        elif self._pool is not None and not best["failed"]:
            x, cov, personal = self._pooled_result(
                p, v, d, robust, hessian, status(self.estimated[0])
            )
            info = dict(
                method="conditional influence" if robust else "conditional posterior",
                negative=0,
                dropped=0,
            )
            if not hessian:
                info["method"] = "none"
        elif hessian and not best["failed"]:
            cov, info = self._covariance(v, d, robust=robust)
            if info["negative"]:
                cov[:] = np.nan
        else:
            cov = np.full((len(self.free), len(self.free)), np.nan)
            info = dict(method="none", negative=0, dropped=0)
        values, se, _ = self._derived(x, cov)
        timing = {}
        for i, m in enumerate(self.estimated):
            timing[m] = Timing(
                np.nan if empty else values[2 * i],
                se[2 * i],
                "no common direction" if empty else status(m, info["negative"]),
                df=lik.people - 1 if robust else None,
            )
        if isinstance(lik, SpatialWhittle):
            row = next(iter(d.values()))
            _, jnp, _, _ = runtime()
            v = v.copy()
            v[: lik.n] = np.asarray(lik.project(jnp.asarray(v[: lik.n]), row, orient=True))
            personal.update(
                private_loadings=lik.private_maps(v, row),
                private_lengths=dict(zip(lik.private, extras.get("spatial_lengths", []))),
                common_rank=search["paired_rank"] if self.cross_modal else None,
            )
        return GPAlignResult(
            latent=self.latent,
            individual_fraction=float(extras.get("fraction", self.latent == "individual")),
            spectrum=dict(
                family=lik.spectrum,
                lengths=extras.get("lengths", np.array([p.gp_length_scale(x)])),
                variances=extras.get("variances", np.ones(1)),
            ),
            peak_delay=timing,
            kernels={m: self._kernel(m, x) for m in p.modalities},
            loadings=v[: lik.nk * lik.K].reshape(lik.nk, lik.K),
            keys=list(p.keys),
            objective=best["objective"],
            search=dict(search, bounds=hits),
            pairing=evidence,
            hessian=info,
            covariance=cov,
            x=v,
            _problem=p,
            _noise=self.noise,
            **personal,
        )

    def _pooled_result(self, p, v, d, robust, hessian, status):
        centers, covs, sd, zero = self._pool.fit(v, d, robust)
        if not hessian:
            covs[:] = np.nan
        x = np.tile(v[: self.likelihood.n], (len(centers), 1))
        x[:, list(self.free.values())] = centers
        m = self.estimated[0]
        names = dict.fromkeys(s for s, _ in p.groups)
        individual, timing = {}, {}
        for name, row, cov in zip(names, x[1:], covs[1:]):
            individual[name] = {m: self._kernel(m, row)}
            values, se, _ = self._derived(row, cov)
            timing[name] = {m: Timing(values[0], se[0], status)}
        labels = ("lag", "log_scale")
        return (
            x[0],
            covs[0],
            dict(
                individual_kernels=individual,
                individual_peak_delay=timing,
                spread={m: dict(zip(labels, sd))},
                zero_probability={m: dict(zip(labels, zero))},
            ),
        )


def gp_align(
    data,
    *,
    robust=False,
    hessian=True,
    pairing=False,
    pairing_templates=None,
    pairing_designs=None,
    **options,
):
    """Experimental one-call fit. See GPAlign for the model options."""
    return GPAlign(data, **options).fit(
        robust=robust,
        hessian=hessian,
        pairing=pairing,
        pairing_templates=pairing_templates,
        pairing_designs=pairing_designs,
    )
