"""Experimental GP multimodal alignment for simultaneous recordings."""

import uuid
import warnings
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.stats import t as t_distribution

from ._alignment_covariance import ParticipantHessian
from ._alignment_report import alignment_report
from ._common_rank import CommonRank, common_rank
from ._conditional_timing import ConditionalTiming, _conditional_timing
from ._pairing import PairingResult, evaluate_pairing
from ._parcel_alignment import ParcelAlignment, fit_alignment, parcel_indices
from ._projected_pairing import ProjectedPairingResult
from ._recordings import bridged, check_recordings, coverage, require_complete
from ._response_pooling import ResponsePool
from ._spatial_factors import SpatialWhittle
from ._within_person import FEWEST, LEVEL, PASSES, SETTLED, evidence, paired, project
from .bayesian._backend import runtime, single_threaded
from .bayesian._curvature import equilibrated
from .bayesian.fitting import initial_points
from .bayesian.priors import BayesianPriors, Prior, response_priors
from .bayesian.whittle import (
    BOUND_TOLERANCE,
    DENSE_HESSIAN,
    Timing,
    _better,
    _interior,
    _signature,
    _uncertainty,
    _WhittleFit,
)
from .bayesian.whittle_likelihood import CoherentWhittle
from .data import TimeSeries, normalize_data
from .kernels import Gaussian, Identity, Response
from .lags import mean_delay, peak_delay

# Without a length_scale: the centre of the learned spectra's ranges, and
# the range of one learned length (seconds). Both rise where the clocks or
# Gaussian responses cannot resolve short lengths (GPAlign._lengths).
_CENTRE = 3.0
_LEARNED_RANGE = (0.75, 20.0)
# Run the start and the timing scans of a learned spectrum with one fixed
# length at its centre, then release the learned spectrum from the best of
# them (GPAlign._companion).
WARM_START = True


@dataclass
class GPAlignResult:
    """Experimental estimates conditional on coupling, with no test of its origin.

    maps[participant][modality] is a feature-by-factor array and
    time_courses[run][participant] a time-by-factor array on times[run].
    summary() describes the fit in a few lines and screen holds the outcome
    of the cross-modal screen. The remaining fields are the details.
    The fitted loadings follow keys in participant, modality, feature order.
    mean_delay[modality] is the average delay of a response (its centre of
    mass) and peak_delay[modality] the delay of its peak, both relative to the
    reference. Use interval(0.95) of either for conditional intervals. A slow
    latent determines the average delay better than the peak, which also
    depends on the response's shape. A response with a parameter at a bound
    has no interval for its peak. hessian["held"], when present, names the
    parameters held at their bound for the errors of the other responses.
    Their own responses have no intervals. The
    idiosyncratic_fraction is a model parameter, fixed at one for idiosyncratic
    latents. Use report() for measured synchrony. The spectrum records the
    family, the names of its parts, their lengths in seconds, their shares of
    unit latent variance, whether the lengths were learned and, if so, the
    range each was learned on ("ranges", None when fixed).
    latent identifies the selected model. search["requested"] records the
    requested mode, and search["objectives"] includes the alternatives.
    With response_delay="partial", peak_delay and kernels describe the group.
    individual_peak_delay and individual_kernels are indexed by person,
    then target. spread and zero_probability give posterior mean SDs and
    probabilities of an exactly shared response by target and coordinate. The
    search, objective and x describe the initial shared-response fit in this case.
    With spatial restrictions, loadings contains only the effective common
    maps. private_loadings maps (person, modality) to a feature-by-private
    matrix. common_rank records the retained paired rank when
    cross_modal_coupling is not "none". Columns beyond that rank are inactive.
    With parcel alignment, alignment.transforms[person][label] stores
    the native-to-aligned block for row vectors. alignment.indices gives
    its native indices. Both common and private loadings, x and posterior
    reconstruction use the original, native feature order.
    """

    latent: str
    idiosyncratic_fraction: float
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
    individual_kernels: dict = field(default_factory=dict)
    individual_peak_delay: dict = field(default_factory=dict)
    mean_delay: dict = field(default_factory=dict)
    spread: dict = field(default_factory=dict)
    zero_probability: dict = field(default_factory=dict)
    common_rank: int | None = None
    private_loadings: dict = field(default_factory=dict)
    private_lengths: dict = field(default_factory=dict)
    alignment: ParcelAlignment | None = field(default=None, repr=False)
    _patterns: dict | None = field(default=None, repr=False)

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
            ranges=None if self.spectrum["family"] == "single" else self.spectrum["ranges"],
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
            resolution = {} if self.latent == "idiosyncratic" else None
            posterior = lik.drive_posterior(
                self.x, run, self.idiosyncratic_fraction, resolution=resolution, responses=responses
            )
            runs[run] = (*posterior, resolution)
        return lik, runs

    @property
    def maps(self):
        """Spatial maps: participant, then modality, to a feature-by-factor array."""
        out = {}
        for (person, modality, _), row in zip(self.keys, np.asarray(self.loadings)):
            out.setdefault(person, {}).setdefault(modality, []).append(row)
        out = {s: {m: np.array(rows) for m, rows in views.items()} for s, views in out.items()}
        if self._patterns is None:
            return out
        # The fit's features are the series that these maps read out.
        return {
            s: {m: self._patterns[s][m] @ w for m, w in views.items()} for s, views in out.items()
        }

    @property
    def time_courses(self):
        """Latent time courses: run, then participant, to a time-by-factor array.

        Each is the shared plus that participant's idiosyncratic posterior mean.
        ``times`` gives the matching time axis of each run in seconds.
        """
        return {
            run: {s: parts["shared"] + own for s, own in parts["idiosyncratic"].items()}
            for run, parts in self.infer_latent().items()
        }

    @property
    def times(self):
        """Run to the time axis of ``time_courses`` in seconds."""
        return {run: parts["times"] for run, parts in self.infer_latent().items()}

    @property
    def screen(self):
        """Outcome of the cross-modal screen, or None when maps are not coupled."""
        return self.search.get("spatial_screen", self.search.get("person_screen"))

    def summary(self):
        """A short plain-text description of the fit."""
        people = list(dict.fromkeys(k[0] for k in self.keys))
        lines = [
            f"GPAlign fit: {len(people)} participants, {np.shape(self.loadings)[1]} factors, "
            f"{self.latent} latent time courses"
        ]
        if self.search.get("requested", self.latent) != self.latent:
            lines[0] += f" (requested {self.search['requested']})"
        if self.latent == "partial":
            lines.append(
                f"idiosyncratic fraction of latent variance: {self.idiosyncratic_fraction:.2f}"
            )
        lines.append(_spectrum_line(self.spectrum))
        if self.common_rank is not None:
            lines.append(f"cross-modal directions kept by the screen: {self.common_rank}")
        if self.screen and self.screen.get("reversed"):
            who = ", ".join(f"{person} {m}" for person, m, _ in self.screen["reversed"])
            lines.append(f"maps opposite in sign to the other participants': {who}")
        agreement = self.search.get("agreement")
        if agreement is not None and not agreement["shared"].any():
            lines.append("no evidence that people share this time course: see search['agreement']")
        for person, m, share in self.search.get("dominant", []):
            lines.append(f"check {person}: {share:.0%} of the {m} weight on the shared latent")
        for m, peak in self.peak_delay.items():
            for name, timing in (("average delay", self.mean_delay[m]), ("response peak", peak)):
                line = f"{m} {name}: {timing.value:.2f} s"
                if timing.se is not None and np.isfinite(timing.se):
                    lo, hi = timing.interval(0.95)
                    line += f" (95% interval {lo:.2f} to {hi:.2f})"
                lines.append(f"{line}; {timing.status}")
        scores = "leave_one_out" not in self.search and any(
            timing.df is not None for timing in self.peak_delay.values()
        )
        lines.extend(_recording_lines(self.search.get("recordings", {}), scores))
        if self.individual_peak_delay:
            lines.append(
                "response delays vary by participant: see individual_peak_delay and spread"
            )
        lines.append(f"objective {self.objective:.1f} (smaller is better)")
        return "\n".join(lines)

    def infer_latent(self):
        """Return run to times, shared mean and participant to idiosyncratic mean.

        Arrays contain the common factors only, time by factor on the
        internal fine grid in fitted loading coordinates. Add the shared
        and idiosyncratic means to get a total latent. Each run lists the
        participants recorded in it.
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
                idiosyncratic={
                    names[j]: means[:, j + 1] for j in np.unique(lik.owner[st.key_group])
                },
            )
        return out

    def report(self, bands=None):
        """Describe factor contributions and synchrony. Neither identifies a source.

        bands maps names to half-open frequency intervals in Hz. The default
        splits at .05 and .15 Hz. Synchrony uses positive frequencies within
        all observed clocks. The idiosyncratic model estimates it after fitting
        with a correction for reconstruction loss and aliasing. Estimates
        can fall outside [0, 1]. Empty bands have undefined ratios. Each band gives
        power per factor and modality shares. See the API guide for the
        rotation conventions and interpretation. For spatial fits, private
        lists separate one-view maps and their Matérn lengths in seconds.
        They contribute to neither common-factor shares nor synchrony.
        With cross_modal_coupling="across_subject", spatial_screen gives the
        initial templates, singular_values, threshold, rank and a global
        randomization p-value, including when no pair survives. When a pair
        survives, fitted repeats the diagnostic at the final group response
        without a p-value. A lower rank triggers a warning in both
        spatial_screen and the peak status. The screen orientation is kept.
        With within_modality_alignment, alignment gives the reference participant, iteration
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

    Describe the model here and pass the recordings to fit(data).
    The modalities of a run are simultaneous on a common time axis.
    n_factors, responses, priors, noise and reference follow WhittleEstimator.

    Leave out what was not recorded: a participant can lack a modality or a
    run, and a TimeSeries mask marks missing samples. Each participant needs
    two or more modalities recorded together in at least one run, each run
    every modality from somebody. With missing samples the default intervals
    come from participant scores, as with uncertainty="robust". private= and
    response_delay="partial" need complete recordings.

    One modality alone can be given with latent="shared" or "partial" and a
    fixed response such as "identity". There is then no delay to learn: the
    fit aligns people through the time course they share, each with maps of
    their own, and peak_delay and mean_delay are empty.

    A response is a name or a Response. "identity" is fixed with no delay.
    "hrf", "pupil" and "eda" learn a haemodynamic, pupil dilation or skin
    conductance response from a published starting shape. Without priors,
    noise variance is lognormal(0, 1) and each learned response parameter
    gets a weak prior centred on the response given (response_priors). The
    reference defaults to the first fixed modality.

    Three choices say what people have in common.

    latent: the hidden time courses.
      "idiosyncratic" (default): each person has their own. People are
        linked only through the model parameters.
      "shared": one time course for everyone. Needs time-locked recordings.
      "partial": a shared and an idiosyncratic part with an estimated split
        (Normal(0, 3) logit prior). The search also considers both pure
        models and returns the best penalized objective and its mode.

    cross_modal_coupling: how the spatial maps tie the modalities together.
      "none" (default): every map is fitted freely.
      "within_subject": each person has maps of their own, one direction per
        modality and factor, chosen because their time courses move together
        given the starting responses. Each quarter of a recording is read
        out with maps learned from the rest of that person's recordings.
        Factors whose held-out coupling is above chance are kept. The maps
        are then learned again at the fitted delays until these settle. Features
        need not match across people. Needs 16 or more samples of the
        slowest modality in every run, 20 if there is only one, and assumes
        that the maps hold for the whole recording. With private= the
        directions come from each whole recording instead.
      "across_subject": keep directions whose cross-modal map repeats across
        people. Needs the same features in the same order, units and
        polarity in everyone, in every modality, and eight or more people
        with each modality.
        Each person's maps come from their own cross-spectrum applied to
        templates estimated on the other people. The screen uses the
        starting responses. The maps are then learned again at the fitted
        delays until the peak delays settle. fit.search["relearned"]
        tells whether they did.
      Either coupling fixes the selected directions and fits each person's
      amplitude along them in every modality, so n_factors is an upper
      bound. If nothing survives the screen the peak delay is NaN with
      status "no common direction". Any number of modalities, white or
      diag_ou noise. Gaps are bridged by a straight line to learn the maps,
      and left out when the responses are fitted along them.

    response_delay: the response of each estimated modality.
      "shared" (default): one response for the group.
      "partial": each person's lag and log scale deviate from the group
        response, with the spread across people estimated. Needs
        latent="idiosyncratic" and one Gaussian or dilated HRF target. It is
        conditional on the shared fit's loadings, noise and latent spectrum.

    The allowed combinations: latent="shared" or "partial" with
    cross_modal_coupling="none"; latent="idiosyncratic" with any coupling;
    and latent="shared" with "across_subject" (shared time and shared
    space: signed amplitudes per person on a single drive).

    within_modality_alignment={"fmri": labels} functionally aligns one
    modality before the across-subject screen, for features that do not
    correspond across people (voxels). labels is a vector of parcel labels
    in feature order, or a participant-to-vector mapping. Parcel sizes may
    vary by label but must match across people. Four orthogonal Procrustes
    steps align voxel profiles against each person's own standardized parcel
    means (connectivity alignment). The other modalities must already
    correspond. Choose this before testing.

    private={"fmri": 1} reserves one residual principal direction per person
    for an independent Matérn process on that modality's clock, with
    latent="idiosyncratic". Common maps cannot use that axis.

    length_scale: how fast the latent time courses vary (seconds). Leave it
    out and GPAlign learns it, which suits most data. Shared and
    idiosyncratic latents mix a short and a long time scale, and
    latent="partial" learns one for the shared part and one for each
    person's own part. summary() reports what was learned.
      length_scale=3.0 (any number) fixes one time scale. 3.0 gives the
        model of releases up to 0.4.1.
      length_scale="single" learns one time scale.
      length_scale=Prior.uniform(lo, hi) learns one on your range.
    The learned ranges adapt to the sampling rates and response widths.
    All factors share the time scales, and fit_conditional() fixes one.
    spectrum= from earlier releases is deprecated.

    The across-subject screen requires the first singular value of the
    pooled map to exceed the largest of 99 participant sign-flip maxima,
    and screens further values against 99 balanced participant contrasts
    when there are nine or more people. Its p-value concerns a consistent
    spatial association. It does not test participant identity, exact rank
    or timing, and a nuisance shared across people can also produce
    consistent maps. Loading t statistics after fitting are descriptive
    because rank and orientation are selected. See the API guide.
    """

    def __init__(
        self,
        *,
        n_factors,
        responses,
        priors=None,
        latent="idiosyncratic",
        cross_modal_coupling="none",
        response_delay="shared",
        within_modality_alignment=None,
        private=None,
        noise="diag_ou",
        length_scale=None,
        spectrum=None,
        reference=None,
    ):
        if latent not in ("shared", "idiosyncratic", "partial"):
            raise ValueError("latent must be 'shared', 'idiosyncratic' or 'partial'")
        if cross_modal_coupling not in ("none", "within_subject", "across_subject"):
            raise ValueError(
                "cross_modal_coupling must be 'none', 'within_subject' or 'across_subject'"
            )
        if response_delay not in ("shared", "partial"):
            raise ValueError("response_delay must be 'shared' or 'partial'")
        if spectrum is not None:
            length_scale = _earlier_spectrum(spectrum, length_scale)
        if isinstance(length_scale, str) and length_scale != "single":
            raise ValueError(
                'length_scale must be a number, "single", a Prior, or None to learn several'
            )
        responses = {m: _response(r) for m, r in responses.items()}
        if priors is None:
            priors = _default_priors(responses)
        self.latent = latent
        self.cross_modal_coupling = cross_modal_coupling
        self.response_delay = response_delay
        if len(responses) < 2:
            # One modality has no delay to learn. What is left is the alignment
            # of people through a time course they share.
            if latent == "idiosyncratic":
                raise ValueError(
                    "need simultaneous recordings of at least two modalities, "
                    'or latent="shared" or "partial" to align people on one'
                )
            if any(r.free_parameters for r in responses.values()):
                raise ValueError("one modality alone needs a fixed response such as 'identity'")
            if cross_modal_coupling != "none" or response_delay != "shared" or private:
                raise ValueError(
                    "cross_modal_coupling, response_delay and private need two or more modalities"
                )
        if within_modality_alignment is not None and cross_modal_coupling != "across_subject":
            raise ValueError(
                'within_modality_alignment requires cross_modal_coupling="across_subject"'
            )
        self._options = dict(
            n_factors=n_factors,
            responses=responses,
            priors=priors,
            noise=noise,
            length_scale=length_scale,
            reference=reference,
            private={} if private is None else private,
            within_modality_alignment=within_modality_alignment,
        )
        self.spectrum = self._family(length_scale)

    def _family(self, length_scale):
        """The latent spectrum the likelihood fits."""
        if length_scale is not None:
            return "single"
        return "by_part" if self.latent == "partial" else "two_lengths"

    def _compile(self, data):
        """Build the problem and likelihood for these participants, features and clocks."""
        o = self._options
        self._signed = _signature(data)
        # Compiled helpers of an earlier layout no longer apply.
        for name in ("_endpoints", "_participant_hessian", "_companions"):
            self.__dict__.pop(name, None)
        self._data = self._validate(data, o["responses"], self._needs_complete)
        # What a worker process needs to rebuild this estimator.
        self._token = uuid.uuid4().hex
        self._init = dict(
            o,
            latent=self.latent,
            cross_modal_coupling=self.cross_modal_coupling,
            response_delay=self.response_delay,
            data=data,
        )
        align = o["within_modality_alignment"]
        self._alignment = None if align is None else parcel_indices(self._data, align)
        length, ranges = self._lengths()
        self._setup(
            data,
            o["n_factors"],
            o["responses"],
            o["priors"],
            o["noise"],
            length,
            o["reference"],
            16,
            self.latent,
            self.spectrum,
            ranges,
        )
        if self._coupled or o["private"] != {}:
            self.likelihood = SpatialWhittle(
                self.likelihood,
                o["private"],
                self.cross_modal_coupling,
                self.reference,
            )
        self._pool = ResponsePool(self) if self.response_delay == "partial" else None
        self.scans = self._scan_grid(2.5, 4)
        return self

    def _shortest(self):
        """The shortest latent length the clocks and Gaussian responses resolve (seconds)."""
        # The latent grid resolves the shortest allowed length, so a bound
        # below the finest sampling interval would refine slow-only grids.
        lower = min(
            float(np.min(np.diff(view.times)))
            for runs in self._data.values()
            for views in runs.values()
            for view in views.values()
            if len(view.times) > 1
        )
        # The response covariance is accurate for Gaussian widths up to about
        # 2 lengths (accuracy_bound), so stay at half the widest width.
        for response in self._options["responses"].values():
            kernel = response.initial_kernel()
            if type(kernel) is Gaussian:
                free = "width" in response.free_parameters
                width = response.parameter_bounds()["width"][1] if free else kernel.width
                lower = max(lower, width / 2)
        return lower

    def _lengths(self):
        """The problem's length_scale and, for several lengths, each one's range.

        Several lengths are learned around a centre of 3 s, raised to twice the
        shortest resolvable length: a short one from a quarter of it to it and
        a long one from it to eight times it, or for by_part one per part from
        a quarter of it to four times it. No range starts below the shortest
        resolvable length.
        """
        length = self._options["length_scale"]
        shortest = self._shortest()
        lowest = max(_LEARNED_RANGE[0], shortest)
        if length is not None:
            if length == "single":
                length = Prior.uniform(lowest, max(_LEARNED_RANGE[1], 8 * lowest))
            return length, None
        centre = max(_CENTRE, 2 * lowest)
        lowest = max(centre / 4, shortest)
        if self.spectrum == "two_lengths":
            return centre, [[lowest, centre], [centre, 8 * centre]]
        return centre, [[lowest, 4 * centre]] * (2 if self.latent == "partial" else 1)

    @property
    def _coupled(self):
        return self.cross_modal_coupling != "none"

    @property
    def _needs_complete(self):
        """The option that needs complete recordings, or None."""
        if self._options["private"]:
            return "private="
        if self.response_delay == "partial":
            return 'response_delay="partial"'
        return None

    @staticmethod
    def _validate(data, responses, complete=None):
        """Check the recordings. ``complete`` names what needs them without gaps, if anything."""
        data = normalize_data(data)
        if complete is None:
            check_recordings(data, responses)
        else:
            require_complete(data, responses, complete)
        return data

    def select_rank(self, data) -> CommonRank:
        """Screen for zero, one or two common directions by held-person relative phase.

        Requires idiosyncratic latents and two complete views with a fixed
        reference. This exploratory score neither tests pairing nor changes
        the fitted model. Choose n_factors explicitly when fitting.
        """
        require_complete(normalize_data(data), self._options["responses"], "select_rank()")
        p, _ = self._ready(data)
        runs = self.likelihood.struct if p is self.problem else self.likelihood._runs(p)
        return common_rank(self, p, list(runs.values()))

    def fit_conditional(self, data, *, uncertainty="hessian") -> ConditionalTiming:
        """Estimate haemodynamic timing conditional on the fast reference.

        Experimental alternative for many weak target channels. Requires one
        run, one idiosyncratic factor, a multichannel Identity reference and
        Response.hrf() with fixed ratio. Uses the filter priors and a fixed GP
        length scale (3 s unless length_scale is a number), estimates sensor
        spectra and integrates out the target maps.
        This regression does not estimate synchrony or test coupling.

        Return a kernel, peak_delay (a Timing) and loading_weight. With
        uncertainty="robust" use participant scores and a t interval. Both intervals
        condition on the estimated reference and noise model.
        """
        require_complete(normalize_data(data), self._options["responses"], "fit_conditional()")
        self._ready(data)
        if isinstance(self.likelihood, SpatialWhittle):
            raise ValueError("conditional timing does not use spatial factors")
        if self._pool is not None:
            raise ValueError('conditional timing requires response_delay="shared"')
        # The regression uses one fixed length: length_scale, or 3 s when it
        # is not given, whatever spectrum the full fit would learn.
        length = self._options["length_scale"]
        if isinstance(length, (Prior, str)):
            raise ValueError("conditional timing needs a fixed length_scale")
        data = self._validated(data)
        robust = _uncertainty(uncertainty, ("hessian", "robust"))[1]
        return _conditional_timing(self, data, robust, _CENTRE if length is None else length)

    def _rotations(self, v):
        # Paired columns have a fixed orientation in observation space.
        return None if self._coupled else super()._rotations(v)

    def _orient(self, lik, d, x0, best, runs, *, screen=False):
        if self.cross_modal_coupling == "across_subject":
            # The pooled templates fix the views' relative signs.
            return best
        return super()._orient(lik, d, x0, best, runs, screen=screen)

    @cached_property
    def _participant_hessian(self):
        return ParticipantHessian(self)

    def _covariance(self, v, d, rtol=1e-9, *, robust=False, fixed=()):
        lik = self.likelihood
        if self.latent != "idiosyncratic" or lik.people == 1:
            return super()._covariance(v, d, rtol, robust=robust, fixed=fixed)
        try:
            columns = self._participant_hessian.solve(v, d, rtol, fixed)
        except np.linalg.LinAlgError:
            # Retain the original eigensystem checks at singular solutions.
            return super()._covariance(v, d, rtol, robust=robust, fixed=fixed)
        if robust:
            scores = lik.participant_influence(v, d, columns)
            scores = scores - scores.mean(axis=0)
            cov = lik.people / (lik.people - 1) * (scores.T @ scores)
        else:
            cov = columns[list(self.free.values())]
        return cov, dict(method="participant blocks", dropped=0, negative=0)

    def _loading_groups(self):
        """Rows whose factors share one rotation."""
        if self.latent != "idiosyncratic":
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
            (_OnePart if self.spectrum == "by_part" else GPAlign)(
                latent=mode,
                noise=self.noise,
                reference=self.reference,
                n_factors=self._spec["n_factors"],
                responses=self._spec["responses"],
                priors=self._spec["priors"],
                length_scale=self._options["length_scale"],
            )._compile(self._data)
            # One modality gives people nothing in common without a shared time course.
            for mode in ("shared", "idiosyncratic")[: len(self._spec["responses"])]
        ]

    def _nested_start(self, endpoint, u, logit):
        """Start the partial model at an endpoint fit with the fraction logit at logit.

        Extras the endpoint has keep their values. A by_part endpoint's one
        length starts both parts, the nested single-spectrum partial model.
        """
        lik, base = self.likelihood, endpoint.likelihood
        e = lik.start_extras()
        for name, part in base.slices.items():
            e[lik.slices[name]] = u[base.n :][part]
        e[lik.slices["fraction"]] = logit
        return np.r_[u[: base.n], e]

    def _companion(self, lik):
        """One fixed length at the learned spectrum's centre, on the same data layout.

        Same problem, latent, taper and maps. Its fits are cheaper, and the
        timing scans and sign checks need not learn the spectrum. None for one
        length, or when the shortest learned length refines the latent grid.
        """
        if lik.spectrum == "single":
            return None
        cache = self.__dict__.setdefault("_companions", {})
        if id(lik) not in cache:
            plain = CoherentWhittle(
                lik.problem,
                lik.noise,
                taper=lik.taper,
                latent=lik.latent,
            )
            # The same coefficients: no refinement, which would also shorten the taper.
            same = all(
                plain.struct[run].N == st.N and st.refinement == plain.struct[run].refinement == 1
                for run, st in lik.struct.items()
            )
            companion = None
            if same:
                companion = plain
                if isinstance(lik, SpatialWhittle):
                    companion = SpatialWhittle(plain, lik.private, lik.coupling, lik.reference)
            cache[id(lik)] = (lik, companion)
        return cache[id(lik)][1]

    def _scan_likelihoods(self):
        return dict(super()._scan_likelihoods(), companion=lambda: self._companion(self.likelihood))

    def _scanned(self, lik):
        known = self.__dict__.get("_companions", {}).get(id(self.likelihood))
        if known is not None and lik is known[1]:
            return "companion"
        return super()._scanned(lik)

    def _candidates(self, p, d, runs, objectives, axes=None):
        """Compare the original free start with scans or a nested start."""
        lik = self.likelihood
        initial = initial_points(p, 1, 0)[0]
        if self._coupled:
            x0 = initial.copy()
            x0[: axes.size] = axes.ravel()
        else:
            x0 = self._loading_start(lik, d, initial.copy())
        # A learned spectrum starts and scans with one fixed length, then
        # releases its own lengths from the best of those fits.
        companion = self._companion(lik) if WARM_START else None
        search = lik if companion is None else companion

        def release(u, target=lik):
            fit = self._solve(target, d, u)
            runs.append(fit)
            return self._orient(target, d, x0, fit, runs, screen=True)

        def learned(best):
            if companion is None:
                return best
            # The fixed length can hold a response at a bound that the learned
            # spectrum would leave. The transform is flat there, so a release
            # from it stays and looks converged. Release from the starting
            # responses too.
            u = _carry(companion, lik, start if best["failed"] else best["u"])
            reset = u.copy()
            filters = list(self.free.values())
            reset[filters] = p.to_unconstrained(_interior(p, p.initial.copy()))[filters]
            fits = [release(u), release(reset)]
            return fits[1] if _better(fits[1], fits[0]) else fits[0]

        start = np.r_[p.to_unconstrained(_interior(p, x0)), search.start_extras()]
        best = release(start, search)
        if companion is None:
            objectives[self.latent + "_start"] = best["objective"]
        if self._coupled and not axes.any():
            best = learned(best)
            objectives[self.latent] = best["objective"]
            return self, best
        if self.latent != "partial":
            # Use the Whittle scan unchanged for the shared model. For
            # independent drives start with the person-specific directions.
            # A shared drive on pooled lines also starts from those lines.
            free_start = self.latent == "shared" and not self._coupled
            trial, _, scan_runs = self._search(search, d, initial if free_start else x0)
            runs.extend(scan_runs)
            if _better(trial, best):
                best = trial
            best = learned(best)
            objectives[self.latent] = best["objective"]
            return self, best
        best = learned(best)

        # The logit penalty diverges at 0 and 1. Keep exact endpoint
        # models as separate candidates with no free fraction parameter.
        ends = [m._candidates(p, d, runs, objectives) for m in self._endpoints]
        for model, endpoint in ends:
            if endpoint["failed"]:
                continue
            # The two pure fits may favor different lags. Release each
            # one prior SD into the corresponding tail of the logit prior.
            logit = 3.0 if model.latent == "idiosyncratic" else -3.0
            trial = release(self._nested_start(model, endpoint["u"], logit))
            if _better(trial, best):
                best = trial
        objectives["partial"] = best["objective"]
        selected = self
        for model, endpoint in ends:
            if _better(endpoint, best):
                selected, best = model, endpoint
        return selected, best

    def test_pairing(
        self, data, *, templates=None, designs=None
    ) -> dict[str, PairingResult | ProjectedPairingResult]:
        """Test participant identity against the reference for each estimated target.

        Separate from the fit: it reads only the recordings and never changes
        an estimate. The default lag scan (±15 s) requires coincident complete
        clocks. After participant-specific regression use templates (a fixed
        kernel per target) and designs as in evaluate_pairing.
        """
        require_complete(normalize_data(data), self._options["responses"], "test_pairing()")
        self._ready(data)
        data = self._validated(data)
        targets = [m for m in self.estimated if m != self.reference]
        if templates is not None and (
            set(templates) != set(targets) or any(t is None for t in templates.values())
        ):
            raise ValueError("provide one pairing template per estimated target")
        out = {}
        for m in targets:
            options = (
                dict(rank=self.likelihood.K) if templates is None else dict(template=templates[m])
            )
            out[m] = evaluate_pairing(data, self.reference, m, designs=designs, **options)
        return out

    def _validated(self, data):
        """The checked form of data that the compiled model accepts."""
        if self._same:
            return self._data
        return self._validate(data, self.problem.responses, self._needs_complete)

    def fit(self, data, *, uncertainty="hessian"):
        """Fit the recordings.

        data maps participant to run to modality to TimeSeries. The model is
        compiled on the first call and reused for later data with the same
        participants, features and clocks. A different layout compiles again.

        uncertainty="hessian" uses the inverse Hessian for shared-response
        fits and conditional posterior SDs for partial response delays. With
        idiosyncratic latents the Hessian solve exploits the participant
        blocks. The original dense checks remain the fallback at singular fits
        and can be expensive. "robust" uses participant influences and t
        quantiles, conditional on the recording, and needs two or more people
        with each modality. It replaces the default when samples are missing,
        where the Hessian gives intervals that are too narrow.
        "none" skips uncertainty, for very large exploratory fits.

        With cross_modal_coupling="within_subject" and eight or more people
        with each modality,
        the default errors of the peak delays come from leaving out one
        person at a time, with t quantiles. Each refit starts from the full
        fit. Leaving a person out also moves the delay that the maps would be
        learned with, and search["leave_one_out"] has the delays after that.
        """
        hessian, robust = _uncertainty(uncertainty)
        if self.cross_modal_coupling == "within_subject" and not self._options["private"]:
            return self._fit_within(data, uncertainty)
        p, d = self._ready(data)
        lik = self.likelihood
        if not self.estimated:
            # One modality with a fixed response: no delay to give an error to.
            hessian = robust = False
        data = self._validated(data)
        recordings = coverage(data)
        fewest = min(row["people"] for row in recordings.values())
        if robust and fewest < 2:
            raise ValueError(
                'uncertainty="robust" requires two or more people'
                + (" with each modality" if lik.people > 1 else "")
            )
        # The curvature understates the errors when samples are missing.
        robust = robust or (hessian and lik.missing > 0 and fewest > 1)
        runs, objectives = [], {}
        axes, spatial, alignment = None, {}, None
        if isinstance(lik, SpatialWhittle):
            # The maps need every sample. The timing is fitted to those recorded.
            data = bridged(data)[0]
            if self._alignment is not None:
                alignment = fit_alignment(data, *self._alignment)
            plain = d
            d, axes, spatial = lik.spatial_data(data, plain, alignment)
        with single_threaded():
            model, best = self._candidates(p, d, runs, objectives, axes)
            relearned = None
            rank = spatial.get("spatial_screen", {}).get("rank")
            if rank and self.estimated and not best["failed"]:
                d, best, relearned = model._relearn_pooled(
                    data, plain, d, alignment, best, runs, rank
                )
                objectives[self.latent] = best["objective"]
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
            recordings=recordings,
        )
        search.update(spatial)
        if relearned:
            search["relearned"] = relearned
        if self.latent == "shared" and self._coupled and search["paired_rank"]:
            search["agreement"] = self._agreement(
                data, next(iter(d.values())), search["paired_rank"]
            )
        result = model._result(p, d, best, search, hessian, robust)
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
                for timing in (*result.peak_delay.values(), *result.mean_delay.values()):
                    timing.status += f" ({warning})"
        self._withhold(result)
        return result

    def _withhold(self, fit):
        """Remove the intervals that a response at a bound does not support.

        A parameter held at a bound no longer varies between data sets, so the
        error of the peak comes out far too small. With a shape at a bound the
        other parameters still move the response as a whole, and the mean delay
        keeps its interval. It loses it with the lag at a bound, where the
        response can only move by changing its shape, with nothing free, or
        with a parameter held there because the curvature along it was negative.
        """
        hits = {hit.partition("=")[0] for hit in fit.search["bounds"]}
        held = {name.partition(".")[0] for name in fit.hessian.get("held", [])}
        responses = fit._problem.responses

        def at_bound(m):
            return [f"{m}.{q}" in hits for q in responses[m].free_parameters]

        fixed = any(at_bound(self.reference))
        for m, peak in fit.peak_delay.items():
            if fixed or any(at_bound(m)):
                peak.se = np.nan
            if fixed or m in held or all(at_bound(m)) or f"{m}.lag" in hits:
                fit.mean_delay[m].se = np.nan

    def _fit_within(self, data, uncertainty):
        """Fit the series that each person's own maps read out of their recordings."""
        o = self._options
        responses = o["responses"]
        data = self._validate(data, responses, self._needs_complete)
        recordings = coverage(data)
        data, seen = bridged(paired(data))
        names = list(responses)
        kernels = {m: r.initial_kernel() for m, r in responses.items()}
        series, maps, scores, first = project(data, names, kernels, o["n_factors"])
        # Only here are the responses independent of the recordings: once the
        # delays are fitted, chance agreement would pass as coupling.
        p_value = evidence(scores)
        kept = np.flatnonzero(p_value <= LEVEL)
        used = kept if len(kept) else np.array([int(np.argmin(p_value))])

        def reduced(series):
            # The maps are learned across the gaps, but the fit leaves them out.
            return {
                person: {
                    run: {
                        m: TimeSeries(
                            x[:, used],
                            data[person][run][m].times,
                            np.repeat(seen[person][run][m][:, None], len(used), axis=1),
                        )
                        for m, x in v.items()
                    }
                    for run, v in runs.items()
                }
                for person, runs in series.items()
            }

        model = GPAlign(
            n_factors=len(used),
            responses=responses,
            priors=o["priors"],
            latent=self.latent,
            response_delay=self.response_delay,
            noise=o["noise"],
            length_scale=o["length_scale"],
            reference=o["reference"],
        )
        fit = model.fit(reduced(series), uncertainty="none")
        if len(kept):

            def relearn(shifts):
                series, maps, *_ = project(data, names, kernels, o["n_factors"], shifts, first)
                return reduced(series), maps

            step = max(
                float(np.diff(v.times).mean())
                for runs in data.values()
                for views in runs.values()
                for v in views.values()
            )
            fit, series, maps, shifts = model._relearn(
                relearn, kernels, fit, SETTLED * step, uncertainty
            )
            fewest = min(row["people"] for row in coverage(data).values())
            if uncertainty == "hessian" and fewest >= FEWEST:
                slope = model._feedback(relearn, fit, shifts, step)
                self._leave_one_out(model, series, fit, *slope)
        fit.search["recordings"] = recordings
        fit.search["person_screen"] = dict(
            rank=len(kept),
            p_value=float(p_value.min()),
            p_values=p_value,
            templates={m: k.metadata for m, k in kernels.items()},
        )
        fit.common_rank = len(kept)
        fit._patterns = {s: {m: x[:, used] for m, x in v.items()} for s, v in maps.items()}
        model._withhold(fit)
        if not len(kept):
            for m in fit.peak_delay:
                fit.peak_delay[m] = Timing(np.nan, np.nan, "no common direction")
                fit.mean_delay[m] = Timing(np.nan, np.nan, "no common direction")
            fit.loadings = np.zeros_like(fit.loadings)
            fit.spectrum["lengths"] = np.full_like(fit.spectrum["lengths"], np.nan)
        return fit

    def _relearn_pooled(self, data, plain, d, alignment, best, runs, rank):
        """Learn the across-subject maps again at the fitted delays until the delays stay.

        The screen filters each view through the other views' starting
        responses, and the delay is fitted along those maps. Maps learned with
        a response keep the activity that fits its delay. With one strong map
        this does not matter. Where features differ in timing, the fitted
        delay stays part of the way back to the starting response: about a
        sixth in the test, about a fifth in resting EEG and fMRI. Each pass
        moves the starting responses to the fitted peak delays, learns the
        maps there with the screened rank, and refits from the current fit.
        The delays alone move, as in ``_relearn``: maps that follow the fitted
        shape too can go back and forth, and in resting EEG and fMRI a learned
        undershoot ran to its bound. The screen's rank and p-value stay those
        of the starting responses.
        """
        lik, p = self.likelihood, self.problem
        tolerance = SETTLED * max(
            float(np.diff(v.times).mean())
            for runs_ in data.values()
            for views in runs_.values()
            for v in views.values()
        )
        start = {m: peak_delay(p.responses[m].initial_kernel()) for m in p.modalities}

        def delays(fit):
            x = lik.physical(fit["u"])[: lik.n]
            return {m: float(peak_delay(self._kernel(m, x))) for m in p.modalities}

        def gaps(peaks):
            by = {m: peaks[m] - start[m] for m in peaks}
            return {m: by[m] - by[self.reference] - shifts[m] for m in self.estimated}

        shifts = dict.fromkeys(p.modalities, 0.0)
        size, last = dict.fromkeys(self.estimated, 1.0), dict.fromkeys(self.estimated, 0.0)
        peaks = delays(best)
        trace, passes = [peaks], 0
        while True:
            gap = gaps(peaks)
            settled = max(map(abs, gap.values())) <= tolerance
            if settled or passes >= PASSES:
                break
            for m in self.estimated:
                # Turned back: the delays that agree lie in between.
                size[m] *= 0.5 if gap[m] * last[m] < 0 else 1.0
                shifts[m] += size[m] * gap[m]
            last, passes = gap, passes + 1
            trial, _, _ = lik.spatial_data(data, plain, alignment, shifts, rank)
            fit = self._solve(lik, trial, best["u"])
            runs.append(fit)
            if fit["failed"]:
                break
            d, best = trial, fit
            peaks = delays(best)
            trace.append(peaks)
        relearned = dict(
            passes=len(trace) - 1,
            settled=settled,
            gap=gap,
            peak_delay={m: [t[m] for t in trace] for m in self.estimated},
        )
        if not settled:
            warnings.warn(
                "The peak delays still change when the across-subject maps are learned again "
                "at them (by " + ", ".join(f"{m} {v:+.2g} s" for m, v in gap.items()) + ").",
                stacklevel=3,
            )
        return d, best, relearned

    def _moved(self, kernels, fit):
        """How far each fitted peak delay is from the starting response's, beside the reference."""
        by = {m: peak_delay(fit.kernels[m]) - peak_delay(k) for m, k in kernels.items()}
        return {m: by[m] - by[self.reference] for m in kernels}

    def _continue(self, data, fit):
        """Fit other series from an earlier fit, without a search or errors."""
        p, d = self._ready(data)
        lik = self.likelihood
        u = np.r_[p.to_unconstrained(_interior(p, fit.x[: lik.n])), fit.x[lik.n :]]
        with single_threaded():
            best = self._solve(lik, d, u)
            return self._result(p, d, best, dict(objectives={}), False, False)

    def _relearn(self, learn, kernels, fit, tolerance, uncertainty):
        """Learn the maps again at the fitted delays until the delays stay.

        Maps learned with a response keep the activity that fits its delay, so
        one pass leaves the fit between the starting delay and that of the
        recordings. The delays alone move: the width of a response also decides
        which frequencies count, and following it can go back and forth.
        """
        shifts = dict.fromkeys(kernels, 0.0)
        size = dict.fromkeys(kernels, 1.0)
        last, searched, passes = dict.fromkeys(kernels, 0.0), False, 0
        while True:
            goal = self._moved(kernels, fit)
            gap = {m: goal[m] - shifts[m] for m in kernels}
            settled = max(map(abs, gap.values())) <= tolerance
            if searched and (settled or passes >= PASSES):
                break
            if not settled and passes < PASSES:
                for m in kernels:
                    # Turned back: the delays that agree lie in between.
                    size[m] *= 0.5 if gap[m] * last[m] < 0 else 1.0
                    shifts[m] += size[m] * gap[m]
                last, passes, searched = gap, passes + 1, False
                data, maps = learn(shifts)
                fit = self._continue(data, fit)
            else:
                if not passes:
                    data, maps = learn(shifts)
                fit, searched = self.fit(data, uncertainty=uncertainty), True
        fit.search["relearned"] = dict(passes=passes, settled=settled, gap=gap)
        if not settled:
            warnings.warn(
                "The peak delays still change when the maps are learned again at them (by "
                + ", ".join(f"{m} {v:+.2g}" for m, v in gap.items() if v)
                + ").",
                stacklevel=4,
            )
        return fit, data, maps, shifts

    def _feedback(self, learn, fit, shifts, step):
        """How much the fitted peak and mean delays follow the delays of the maps."""
        slope, mean_slope = np.zeros((2, *(len(fit.peak_delay),) * 2))
        for j, (m, delay) in enumerate(fit.peak_delay.items()):
            if m == self.reference:
                continue
            by = delay.se if np.isfinite(delay.se) and delay.se > 0 else step / 4
            ends, means = [], []
            for sign in (1, -1):
                moved = self._continue(learn(dict(shifts, **{m: shifts[m] + sign * by}))[0], fit)
                ends.append(np.array([moved.peak_delay[q].value for q in fit.peak_delay]))
                means.append(np.array([moved.mean_delay[q].value for q in fit.peak_delay]))
            slope[:, j] = (ends[0] - ends[1]) / (2 * by)
            mean_slope[:, j] = (means[0] - means[1]) / (2 * by)
        return slope, mean_slope

    @staticmethod
    def _leave_one_out(model, data, fit, slope, mean_slope):
        """Replace the errors of the delays by those of a jackknife over people.

        The curvature takes the maps as known, and participant scores only
        see small changes of the fit. With learned maps a few people carry
        much of the evidence and leaving one out moves the delay further.
        The maps are each person's own, so only the last fit is repeated.
        They would also be learned at another delay, which moves the delay
        further: ``slope`` is the part of a move that comes back. The maps
        follow the peak delays, and ``mean_slope`` is what the mean delays
        make of that.
        """
        people = list(data)
        values, means = ({m: [] for m in fit.peak_delay} for _ in range(2))
        whole, tail = model.problem, fit.x[model.likelihood.n :]
        slices = model.likelihood.slices
        for left in people:
            rest = [s for s in people if s != left]
            # Equal names keep the compiled model where the clocks agree.
            names = {f"p{i}": s for i, s in enumerate(rest)}
            p, d = model._ready({new: data[s] for new, s in names.items()})
            lik = model.likelihood
            # Start from the fit of everybody, without this person's own terms.
            x = np.array(
                [
                    fit.x[whole.indices[(n[0], names[n[1]], *n[2:])]]
                    if n[0] in ("loading", "offset", "noise")
                    else fit.x[whole.indices[n]]
                    for n in p.names
                ]
            )
            if lik.K == 1 and x[p.indices["loading", *p.anchor]] < 0:
                first = [i for i, n in enumerate(p.names) if n[:2] == ("loading", p.anchor[0])]
                x[first] *= -1
            extra = lik.start_extras()
            for name, part in slices.items():
                keep = slice(None)
                if name in ("tau2", "V"):
                    # By name: without this person the modalities can change order.
                    own, now = (
                        getattr(q, "groups" if name == "tau2" else "keys") for q in (whole, p)
                    )
                    at = {key: i for i, key in enumerate(own)}
                    keep = [at[names[k[0]], *k[1:]] for k in now]
                extra[lik.slices[name]] = tail[part][keep]
            with single_threaded():
                best = model._solve(lik, d, np.r_[p.to_unconstrained(_interior(p, x)), extra])
                if best["stop"] == "converged" and not best["settled"]:
                    # Stopped by a tiny decrease with a slope left: go on from there.
                    best = model._solve(lik, d, best["u"])
                part = model._result(p, d, best, dict(objectives={}), False, False)
            for m, delay in part.peak_delay.items():
                values[m].append(delay.value if best["settled"] else np.nan)
                means[m].append(part.mean_delay[m].value if best["settled"] else np.nan)
        n = len(people)
        x, y = np.array(list(values.values())), np.array(list(means.values()))
        kept = np.isfinite(x).all(0)
        damped = np.linalg.eigvals(slope).real.max() < 1
        if damped and kept.any():
            centre = x[:, kept].mean(1, keepdims=True)
            moved = np.linalg.solve(np.eye(len(x)) - slope, x[:, kept] - centre)
            x[:, kept] = centre + moved
            y[:, kept] += mean_slope @ moved
        fit.search["relearned"]["slope"] = slope
        fit.search["leave_one_out"] = {m: dict(zip(people, row)) for m, row in zip(values, x)}
        fit.search["leave_one_out_mean"] = {m: dict(zip(people, row)) for m, row in zip(means, y)}
        having = {m: sum(group[1] == m for group in whole.groups) for m in fit.peak_delay}
        delays = [(m, d) for by in (fit.peak_delay, fit.mean_delay) for m, d in by.items()]
        for (m, delay), row in zip(delays, [*x, *y]):
            delay.se = float(np.sqrt((n - 1) / n * np.sum((row - row.mean()) ** 2)))
            delay.se = delay.se if damped else np.nan
            # A person without this modality says little about its delay.
            delay.df = having[m] - 1
        if not kept.all():
            lost = ", ".join(str(s) for s, k in zip(people, kept) if not k)
            warnings.warn(
                f"No interval for the delays: the fit without {lost} did not converge.",
                stacklevel=4,
            )
        if not damped:
            warnings.warn(
                "No interval for the delays: they move at least as far as the delay that the "
                "maps are learned with, so the recordings do not determine them.",
                stacklevel=4,
            )

    def _agreement(self, data, row, rank):
        """How far people share the time course of each linked direction.

        For each view and factor, the mean correlation of one person's own
        recording along the map with the mean of the others, and its one-sided
        p-value over people. The maps come from other people's recordings and
        assume no common time course, so agreement is not built in. The p-value
        is approximate: the correlations share the others' recordings.
        """
        p = self.problem
        people = list(dict.fromkeys(s for s, _ in p.groups))
        lines = np.asarray(row["lines"])
        out = {}
        for m in p.modalities:
            having = [person for person in people if (person, m) in p.groups]
            length = {
                run: len(views[m].times)
                for runs in data.values()
                for run, views in runs.items()
                if m in views
            }
            series, present = [], []
            for person in having:
                index = [i for i, key in enumerate(p.keys) if key[:2] == (person, m)]
                column = [p.keys[i][2] for i in index]
                own, there = [], []
                for run, n in length.items():
                    recorded = m in data[person].get(run, {})
                    x = np.zeros((n, rank))
                    if recorded:
                        x = np.asarray(data[person][run][m].values)[:, column]
                        x = (x - x.mean(0)) @ lines[index][:, :rank]
                    own.append(x)
                    there.append(np.full((n, 1), recorded))
                series.append(np.concatenate(own))
                present.append(np.concatenate(there))
            # Each run has mean zero. Runs that a person lacks do not count.
            z, present = np.array(series), np.array(present)
            total = present.sum(1)

            def scaled(x):
                size = np.sqrt((x**2).sum(1) / total)
                return x / np.maximum(size, np.finfo(float).tiny)[:, None]

            z = scaled(z)
            others = scaled((z.sum(0) - z) * present)
            r = np.clip((z * others).sum(1) / total, -0.999999, 0.999999)
            score = np.arctanh(r)
            size = score.std(0, ddof=1) / np.sqrt(len(having))
            out[m] = dict(
                correlation=r.mean(0),
                p_value=t_distribution.sf(score.mean(0) / size, len(having) - 1),
            )
        shared = np.all([v["p_value"] < 0.05 for v in out.values()], axis=0)
        if not shared.any():
            warnings.warn(
                "No evidence that people share this time course: along the common maps, their "
                'recordings do not agree with each other in every modality. latent="shared" '
                'assumes that they do. Consider latent="idiosyncratic".',
                stacklevel=3,
            )
        return dict(out, shared=shared)

    def _dominant(self, lik, x):
        """Recordings that hold over half of one modality's weight on the common latent.

        A person's weight is their squared loadings over their noise. A broken
        recording whose features all move together looks free of noise, and
        sets everybody's common time course alone.
        """
        if lik.people < 4:
            return []
        p = lik.problem
        loadings = np.asarray(x[: lik.nk * lik.K]).reshape(lik.nk, lik.K)
        group = np.array([p.groups.index(key[:2]) for key in p.keys])
        power = np.bincount(group, (loadings**2).sum(1), minlength=lik.G)
        noise = np.array([x[p.indices["noise", s, m]] for s, m in p.groups])
        weight, out = power / noise, []
        for j, m in enumerate(p.modalities):
            views = np.flatnonzero(lik.group_modality == j)
            total = weight[views].sum()
            if total > 0 and weight[views].max() > 0.5 * total:
                g = views[np.argmax(weight[views])]
                out.append((p.groups[g][0], m, float(weight[g] / total)))
        for person, m, share in out:
            warnings.warn(
                f"{person} holds {share:.0%} of the {m} weight on the latent everyone shares. "
                "Check that recording (features that all move together look free of noise), and "
                "whether people share a time course at all.",
                stacklevel=3,
            )
        return out

    def _leave_ridge(self, d, best, v):
        """Release a fit that stopped between two solutions to both sides.

        A weakly determined time scale or noise length can leave the search
        on a ridge: the gradient is small and the curvature negative along
        it. None without a better solution there.
        """
        lik = self.likelihood
        if len(v) > DENSE_HESSIAN:
            direction = self._curvature(v, d).lowest()[1]
        else:
            H, scale = equilibrated(lik.hessian(v, d))
            direction = np.linalg.eigh((H + H.T) / 2)[1][:, 0] / scale
        if direction is None:
            return None
        direction = (direction / np.linalg.norm(direction))[lik.n :]
        size = np.linalg.norm(direction)
        if size < 0.5:  # The ridge is not one of these parameters'.
            return None
        found = best
        for side in (1, -1):
            u = np.array(best["u"])
            u[lik.n :] += side * direction / size
            trial = self._solve(lik, d, u)
            if _better(trial, found):
                found = trial
        return None if found is best else found

    def _pressed(self, v, d):
        """Response parameters at a bound that the objective still falls towards.

        The bounded transform is flat at a bound, so a search can also rest
        there with the objective falling back inside. Those are left out.
        """
        jax, jnp, _, _ = runtime()
        slope = np.asarray(jax.grad(self.likelihood.objective_physical)(jnp.asarray(v), d))
        out = {}
        for key, i in self.free.items():
            lo, hi = self.problem.bounds[i]
            near = BOUND_TOLERANCE * (hi - lo)
            if (v[i] - lo < near and slope[i] > 0) or (hi - v[i] < near and slope[i] < 0):
                out[key] = i
        return out

    def _mean_delays(self, x, cov):
        """Mean delay of each estimated response beside the reference, delta-method errors."""

        def quantities(x):
            origin = mean_delay(self._kernel(self.reference, x))
            return np.array([mean_delay(self._kernel(m, x)) - origin for m in self.estimated])

        gradient = np.zeros((len(self.estimated), len(self.free)))
        for j, i in enumerate(self.free.values()):
            lo, hi = self.problem.bounds[i]
            h = min(1e-4 * max(1.0, abs(x[i])), 0.49 * (hi - lo))
            above, below = np.array(x), np.array(x)
            above[i], below[i] = min(x[i] + h, hi), max(x[i] - h, lo)
            gradient[:, j] = (quantities(above) - quantities(below)) / (above[i] - below[i])
        variance = np.einsum("qi,ij,qj->q", gradient, cov, gradient)
        return quantities(x), np.sqrt(np.clip(variance, 0, None))

    def _result(self, p, d, best, search, hessian, robust, tries=2):
        lik = self.likelihood
        v = lik.physical(best["u"])
        x = v[: lik.n]
        extras = self._extras(lik, v)
        hits, bounded = self._bounds(x, extras)

        def status(m, negative=False):
            if not best["settled"]:
                return "not converged"
            if m in bounded or self.reference in bounded:
                return "at bound"
            if negative:
                return "not converged"
            return "untested"

        empty = self._coupled and search["paired_rank"] == 0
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
            if info["negative"] and bounded and best["settled"]:
                # A minimum only within the bounds: the curvature along a
                # parameter pressed against one says nothing. Hold it there.
                pressed = self._pressed(v, d)
                if pressed:
                    fixed = list(pressed.values())
                    cov, info = self._covariance(v, d, robust=robust, fixed=fixed)
                    info["held"] = [".".join(key) for key in pressed]
                    at = [list(self.free).index(key) for key in pressed]
                    cov[at], cov[:, at] = 0.0, 0.0
            if info["negative"]:
                off = self._leave_ridge(d, best, v) if tries and not bounded else None
                if off is not None:
                    search["objectives"][self.latent] = off["objective"]
                    search.update({k: off[k] for k in ("settled", "stop", "gradient")})
                    return self._result(p, d, off, search, hessian, robust, tries - 1)
                cov[:] = np.nan
        else:
            cov = np.full((len(self.free), len(self.free)), np.nan)
            info = dict(method="none", negative=0, dropped=0)
        values, se, _ = self._derived(x, cov)
        timing, average = {}, {}
        means, mean_se = self._mean_delays(x, cov)
        for i, m in enumerate(self.estimated):
            # A person without this modality says little about its delay.
            df = sum(group[1] == m for group in p.groups) - 1 if robust else None
            average[m] = Timing(
                np.nan if empty else means[i],
                mean_se[i],
                "no common direction" if empty else status(m, info["negative"]),
                df=df,
            )
            timing[m] = Timing(
                np.nan if empty else values[2 * i],
                se[2 * i],
                "no common direction" if empty else status(m, info["negative"]),
                df=df,
            )
        if self.latent != "idiosyncratic" and not best["failed"]:
            search["dominant"] = self._dominant(lik, x)
        if isinstance(lik, SpatialWhittle):
            row = next(iter(d.values()))
            _, jnp, _, _ = runtime()
            v = v.copy()
            v[: lik.n] = np.asarray(lik.project(jnp.asarray(v[: lik.n]), row, orient=True))
            personal.update(
                private_loadings=lik.private_maps(v, row),
                private_lengths=dict(zip(lik.private, extras.get("spatial_lengths", []))),
                common_rank=search["paired_rank"] if self._coupled else None,
            )
            if self.cross_modal_coupling == "across_subject":
                search["spatial_screen"]["reversed"] = lik.reversed_views(v, row)
        ranges = lik.length_ranges()
        if ranges is None and p.length_scale_prior is not None:
            ranges = np.array([[p.length_scale_prior.lower, p.length_scale_prior.upper]])
        lengths = np.asarray(extras.get("lengths", [p.gp_length_scale(x)]), float)
        if empty and ranges is not None:
            # Without a common direction the data say nothing about the latent.
            lengths = np.full(lengths.shape, np.nan)
        return GPAlignResult(
            latent=self.latent,
            idiosyncratic_fraction=float(extras.get("fraction", self.latent == "idiosyncratic")),
            spectrum=dict(
                family=lik.spectrum,
                parts=lik.spectrum_parts,
                lengths=lengths,
                variances=extras.get("variances", np.ones(1)),
                learned=ranges is not None,
                ranges=ranges,
            ),
            peak_delay=timing,
            mean_delay=average,
            kernels={m: self._kernel(m, x) for m in p.modalities},
            loadings=v[: lik.nk * lik.K].reshape(lik.nk, lik.K),
            keys=list(p.keys),
            objective=best["objective"],
            search=dict(search, bounds=hits),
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


def _recording_lines(recordings, scores):
    """What was not recorded, for the summary."""
    lines = []
    if len({row["people"] for row in recordings.values()}) > 1:
        counts = ", ".join(f"{m} {row['people']}" for m, row in recordings.items())
        lines.append(f"participants with each modality: {counts}")
    gaps = [f"{m} {row['missing']:.1%}" for m, row in recordings.items() if row["missing"]]
    if gaps:
        line = f"missing samples left out: {', '.join(gaps)}"
        if scores:
            line += "; intervals from participant scores"
        lines.append(line)
    return lines


_FAMILY_NAMES = {
    "single": "one length",
    "two_lengths": "two lengths",
    "by_part": "one length per part",
}


def _spectrum_line(spectrum):
    """One line naming the latent spectrum, its lengths, their ranges and variance shares."""
    lengths, shares = np.asarray(spectrum["lengths"]), np.asarray(spectrum["variances"])
    head = "latent spectrum (Matérn-3/2): " + _FAMILY_NAMES[spectrum["family"]]
    if spectrum["learned"] and np.isnan(lengths).all():
        return head + ", not estimated without a common direction"
    ranges = spectrum["ranges"] if spectrum["learned"] else [None] * len(lengths)
    items = []
    for name, length, share, bounds in zip(spectrum["parts"], lengths, shares, ranges):
        item = f"{length:.2f} s"
        if name != "latent":
            item = f"{name} {item}"
        if bounds is not None:
            lo, hi = bounds
            item += f" in {lo:.3g}-{hi:.3g} s"
            if min(length / lo, hi / length) < 1.02:
                item += " (at range edge)"
        if len(lengths) > 1:
            item += f", share {share:.2f}"
        items.append(item)
    tail = "learned" if spectrum["learned"] else "fixed"
    return f"{head}{':' if len(items) > 1 else ''} {'; '.join(items)}, {tail}"


class _OnePart(GPAlign):
    """A pure latent with one length on the partial model's range for a part.

    The partial search compares its joint fit against these.
    """

    def _family(self, length_scale):
        return "by_part"


def _earlier_spectrum(spectrum, length_scale):
    """The length_scale for a spectrum= written for releases up to 0.4.1."""
    if spectrum not in ("single", "two_matern"):
        raise ValueError("spectrum is deprecated: use length_scale")
    if spectrum == "single":
        length_scale = 3.0 if length_scale is None else length_scale
        advice = f"length_scale={length_scale} gives the same model"
    else:
        length_scale = None
        advice = "the default learns two time scales on a wider range"
    warnings.warn(f"spectrum={spectrum!r} is deprecated: {advice}", FutureWarning, stacklevel=3)
    return length_scale


def _carry(source, target, u):
    """A start for ``target`` from a fit of ``source``: shared extras kept, the rest at start."""
    e, old = target.start_extras(), u[source.n :]
    for name, part in source.slices.items():
        e[target.slices[name]] = old[part]
    if isinstance(source, SpatialWhittle):
        for m, part in source.parts.items():
            e[target.parts[m]] = old[part]
        e[target.length] = old[source.length]
    return np.r_[u[: source.n], e]


def _response(response):
    """A Response, or the name of a common one."""
    if isinstance(response, Response):
        return response
    named = dict(
        identity=lambda: Response(Identity(), estimate=False),
        hrf=Response.hrf,
        pupil=Response.pupil,
        eda=Response.eda,
    )
    if not isinstance(response, str) or response not in named:
        raise ValueError(f"each response must be a Response or one of {tuple(named)}")
    return named[response]()


def _default_priors(responses):
    """Unit-scale noise prior and weak priors centred on the responses."""
    return BayesianPriors(noise=Prior.lognormal(0.0, 1.0), filters=response_priors(responses))
