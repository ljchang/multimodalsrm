"""Conditional spatial factors for GPAlign, for individual drives and pooled shared drives."""

from collections.abc import Mapping

import numpy as np
from scipy.linalg import solve, svd

from ._operator_alignment import anchored, operators, ridge_spectrum
from .bayesian._backend import runtime
from .bayesian.whittle_likelihood import LENGTH_SCALE_PRIOR_SD, CoherentWhittle
from .spectral import transfer_function


def _view(values, filters, capacity):
    """Whiten the leading PC time courses after applying the opposite response."""
    raw = np.concatenate(values)
    cov = raw.T @ raw / len(raw)
    eig, vec = np.linalg.eigh(cov)
    if eig[-1] <= 0:
        raise ValueError("spatial factors need varying observations in both views")
    # Retain conspicuous spikes above a white noise bulk. This is a
    # dimension screen, not a calibrated rank test for colored noise.
    count = min(capacity, len(eig))
    noise = eig[:-count].mean() if count < len(eig) else 0.0
    edge = noise * (1 + np.sqrt(len(eig) / len(raw))) ** 2
    keep = min(count, max(1, np.sum(eig > edge)))
    pc = vec[:, -keep:]
    y = np.concatenate(
        [np.fft.rfft(x @ pc, axis=0)[1 : len(h) + 1] * h[:, None] for x, h in zip(values, filters)]
    )
    power, rot = np.linalg.eigh((y.conj().T @ y).real)
    good = power > max(0.0, power[-1] * 1e-10)
    wh = rot[:, good] / np.sqrt(power[good])
    return cov, pc @ wh, y @ wh


def _paired(views, limit, rng):
    """CCA on common positive frequencies, preserving the within-view spectra."""
    a, b = [v[2] for v in views]
    if min(a.shape[1], b.shape[1]) == 0:
        raise ValueError("need energy in the common passband")
    terms = a.conj()[:, :, None] * b[:, None, :]
    u, s, vt = np.linalg.svd(terms.sum(0).real, full_matrices=False)
    # Parallel analysis. Rotate each frequency as a whole within a view.
    phase = np.exp(2j * np.pi * rng.random((99, len(a))))
    samples = (phase @ terms.reshape(len(a), -1)).real.reshape(-1, *terms.shape[1:])
    null = np.linalg.svd(samples, compute_uv=False)[:, 0]
    scores = np.zeros(limit)
    scores[: min(len(s), limit)] = s[:limit]
    return (u, vt.T), scores, null


def _filters(runs, problem, kernels=None):
    """Opposite-view transfer functions on each run's common frequencies."""
    names = problem.modalities
    if kernels is None:
        kernels = {m: problem.responses[m].initial_kernel() for m in names}
    filters = [[], []]
    for run in runs.values():
        dt = [float(np.diff(run[m].times).mean()) for m in names]
        duration = [len(run[m].times) * step for m, step in zip(names, dt)]
        if not np.isclose(*duration):
            raise ValueError("spatial factors need equal FFT periods in both modalities")
        bins = (min(len(run[m].times) for m in names) + 1) // 2
        if bins <= 1:
            raise ValueError("spatial factors need positive common frequencies")
        omega = 2 * np.pi * np.arange(1, bins) / duration[0]
        for j, m in enumerate(names):
            h = transfer_function(kernels[m], omega)
            filters[1 - j].append(h * np.exp(-1j * omega * run[names[1 - j]].times[0]))
    return filters


def _centered(person, runs, modality):
    values = [person[key][modality].values for key in runs]
    return [x - x.mean(0) for x in values]


def _ridge_moment(views, filters, samples):
    """A regularized within-person map between the two feature spaces."""
    covariances, spectra = [], []
    for values, kernels in zip(views, filters):
        raw = np.concatenate(values)
        cov = raw.T @ raw / len(raw)
        covariances.append(cov)
        spectra.append(
            np.concatenate(
                [
                    np.fft.rfft(x, axis=0)[1 : len(h) + 1] * h[:, None] / np.sqrt(len(x))
                    for x, h in zip(values, kernels)
                ]
            )
        )
    moment = (spectra[0].conj().T @ spectra[1]).real
    # One average slow-sample share of the total variance. Keep all PCs,
    # but limit the influence of the dominant within-view modes.
    for cov in covariances:
        ridge = np.trace(cov) / samples
        if ridge <= 0:
            raise ValueError("spatial factors need varying observations in both views")
        moment = solve(cov + ridge * np.eye(len(cov)), moment, assume_a="pos").T
    norm = np.linalg.norm(moment)
    if norm == 0:
        raise ValueError("need energy in the common passband")
    return covariances, moment / norm


def _contrast_spectra(maps, weights, limit):
    # Work on the smaller Gram matrix and bound temporary storage.
    if maps.shape[1] < maps.shape[2]:
        maps = maps.transpose(0, 2, 1)
    scores = []
    for batch in np.array_split(weights, 10):
        avg = np.tensordot(batch / len(maps), maps, axes=1)
        gram = avg.transpose(0, 2, 1) @ avg
        largest = np.linalg.eigvalsh(gram)[:, ::-1][:, :limit]
        scores.extend(np.sqrt(np.maximum(0, largest)))
    return np.asarray(scores)


def _pooled_rank(maps, limit):
    """Screen for any association, then compare extra directions to noise contrasts."""
    if len(maps) < 8:
        raise ValueError("pooled spatial factors require at least eight participants")
    # Global reversal is redundant. Sample 99 distinct nonidentity patterns
    # with the first sign fixed, preserving each person's whole recording.
    rng = np.random.default_rng(0)
    flips = set()
    while len(flips) < 99:
        pattern = tuple(rng.choice((-1, 1), len(maps) - 1))
        if -1 in pattern:
            flips.add(pattern)
    signs = np.ones((100, len(maps)))
    signs[1:, 1:] = sorted(flips)
    scores = _contrast_spectra(maps, signs, limit)
    observed, null = scores[0], scores[1:, 0]
    threshold = float(null.max())
    rank = int(observed[0] > threshold)
    extra = None
    if rank and limit > 1:
        # Ordinary flips retain part of a strong recurring map and can
        # swamp weaker pairs. Balanced contrasts cancel the population
        # mean. Match the variance of the sample mean under iid noise.
        # With eight people only 35 balanced contrasts exist up to sign.
        extra = threshold
        if len(maps) > 8:
            pattern = [1, -1] * (len(maps) // 2)
            if len(maps) % 2:
                pattern.append(0)
            contrasts = np.array([rng.permutation(pattern) for _ in range(99)])
            contrasts = contrasts * np.sqrt(len(maps) / np.count_nonzero(pattern))
            extra = float(_contrast_spectra(maps, contrasts, 1).max())
        # Identical maps can have zero contrast and roundoff-sized
        # eigenvalues in the Gram matrix of the mean.
        tol = observed[0] * np.sqrt(np.finfo(float).eps * max(maps.shape))
        extra = max(extra, tol)
        rank += int((observed[1:] > extra).sum())
    return dict(
        rank=rank,
        singular_values=observed,
        threshold=threshold,
        extra_threshold=extra,
        p_value=float((1 + (null >= observed[0]).sum()) / len(signs)),
    )


def _pooled_lines(maps, rank):
    """Predict each loading from the opposite template learned on other people."""
    total = maps.sum(0)
    u, _, vt = svd(total, full_matrices=False, lapack_driver="gesvd")
    basis = np.vstack([u[:, :rank], vt.T[:, :rank]])
    for moment in maps:
        a, _, bt = svd(total - moment, full_matrices=False, lapack_driver="gesvd")
        a, b = a[:, :rank], bt.T[:, :rank]
        # Align both leave-one-out templates by one joint rotation. No
        # group loading is added to the personal cross-modal prediction.
        left, _, right = np.linalg.svd(np.vstack([a, b]).T @ basis)
        rotation = left @ right
        yield moment @ b @ rotation, moment.T @ a @ rotation


def _pooled_moments(data, problem, kernels, alignment=None):
    runs = next(iter(data.values()))
    filters = _filters(runs, problem, kernels)
    samples = sum(min(len(ts.times) for ts in run.values()) for run in runs.values())
    people = sorted(data, key=repr)
    covs, moments = [], []
    for person in people:
        views = [_centered(data[person], runs, m) for m in problem.modalities]
        if alignment is None:
            cov, moment = _ridge_moment(views, filters, samples)
        else:
            j = problem.modalities.index(alignment.view)
            views[j] = [alignment.to_aligned(person, x) for x in views[j]]
            # Same trace ridge, using sample-space solves for wide views.
            a, b = [ridge_spectrum(v, h, samples) for v, h in zip(views, filters)]
            moment = (a.conj().T @ b).real
            norm = np.linalg.norm(moment)
            if norm == 0:
                raise ValueError("need energy in the common passband")
            moment /= norm
            cov = [np.concatenate(v) for v in views]
        covs.append(cov)
        moments.append(moment)
    if any(m.shape != moments[0].shape for m in moments):
        raise ValueError("pooled spatial factors need matching feature counts across people")
    return people, covs, np.stack(moments)


def _pooled_directions(data, problem, private, limit, scale, alignment=None):
    kernels = {m: problem.responses[m].initial_kernel() for m in problem.modalities}
    people, covs, maps = _pooled_moments(data, problem, kernels, alignment)
    screen = _pooled_rank(maps, limit)
    screen["templates"] = {m: k.metadata for m, k in kernels.items()}
    rank = screen["rank"]
    lines = _pooled_lines(maps, rank) if rank else ((a[:, :0], a.T[:, :0]) for a in maps)
    paired, separate = _assemble(
        problem.modalities, people, covs, lines, private, limit, scale, raw=alignment is not None
    )
    if alignment is not None:
        # Return to native coordinates before optimizing. All subsequent
        # likelihood, posterior and reporting paths see the original data.
        for person in people:
            key = person, alignment.view
            paired[key] = alignment.to_native(person, paired[key])
            if key in separate:
                separate[key] = alignment.to_native(person, separate[key])
    return paired, separate, dict(paired_rank=rank, spatial_screen=screen)


def _personal_maps(data, problem, kernels, method, reference, limit):
    """Estimate axes without ever constructing a target feature covariance."""
    people = sorted(data, key=repr)
    if len(people) < 8:
        raise ValueError("spatial alignment needs at least eight participants")
    runs = next(iter(data.values()))
    filters = _filters(runs, problem, kernels)
    samples = sum(min(len(ts.times) for ts in run.values()) for run in runs.values())
    observations, pairs = [], []
    for person in people:
        views = [_centered(data[person], runs, m) for m in problem.modalities]
        if any(v[0].shape[1] < limit for v in views):
            raise ValueError("common rank exceeds the feature count")
        observations.append([np.concatenate(v) for v in views])
        pairs.append([ridge_spectrum(v, h, samples) for v, h in zip(views, filters)])

    if method == "anchored":
        reverse = problem.modalities[0] != reference
        lines, screen = anchored([p[::-1] for p in pairs] if reverse else pairs, limit)
        if reverse:
            lines = [(y, x) for x, y in lines]
    else:
        lines, screen = operators(pairs, limit)
    screen["method"] = method
    return people, observations, lines, screen


def _directions(data, problem, private, limit, scale):
    """Estimate paired spatial lines first, then residual private eigenvectors."""
    names = problem.modalities
    capacity = limit + max(private.values(), default=0)
    runs = next(iter(data.values()))
    filters = _filters(runs, problem)
    candidates = []
    rng = np.random.default_rng(0)
    # Stable assignment of random rotations when a roster is reordered.
    people = sorted(data, key=repr)
    for name in people:
        person = data[name]
        views = [_view(_centered(person, runs, m), h, capacity) for m, h in zip(names, filters)]
        axes, scores, null = _paired(views, limit, rng)
        candidates.append((views, axes, scores, null))
    scores = np.mean([a[2] for a in candidates], 0)
    threshold = np.mean([a[3] for a in candidates], 0).max()
    rank = int((scores > threshold).sum())
    covs = [[v[0] for v in views] for views, *_ in candidates]
    lines = (
        [v[1] @ axis[:, :rank] for v, axis in zip(views, axes)] for views, axes, *_ in candidates
    )
    paired, separate = _assemble(names, people, covs, lines, private, limit, scale)
    return paired, separate, rank


def _assemble(names, people, covs, directions, private, limit, scale, *, raw=False):
    paired, separate = {}, {}
    for person, blocks, axes in zip(people, covs, directions):
        for m, cov, lines in zip(names, blocks, axes):
            r = private.get(m, 0)
            if r + limit > cov.shape[1]:
                raise ValueError("common and private ranks exceed the feature count")
            q, upper = np.linalg.qr(lines)
            q *= np.sign(upper.diagonal())
            # Keep the relative gains implied by the observed variance and
            # initial responses. One fitted multiplier per person and pair.
            projected = cov @ q
            variance = (projected**2).mean(0) if raw else (q * projected).sum(0)
            a = q * np.sqrt(variance) / scale[m]
            paired[person, m] = np.pad(a, ((0, 0), (0, limit - q.shape[1])))
            if r and raw:
                residual = cov - projected @ q.T
                _, s, vt = svd(residual, full_matrices=False)
                if r > len(s) or s[r - 1] <= s[0] * max(residual.shape) * np.finfo(float).eps:
                    raise ValueError("private rank exceeds the residual data rank")
                separate[person, m] = vt[:r].T
            elif r:
                # Residual covariance in an orthogonal complement, including
                # zero-eigenvalue directions when there is no residual signal.
                complement = np.linalg.qr(q, mode="complete")[0][:, q.shape[1] :]
                _, v = np.linalg.eigh(complement.T @ cov @ complement)
                separate[person, m] = complement @ v[:, -r:][:, ::-1]
    return paired, separate


class SpatialWhittle(CoherentWhittle):
    """Orthogonal private lines with independent observation-clock Matérn drives.

    A private line changes one noise eigenvalue N to N + amplitude² S.
    It is orthogonal to all common maps, so private and common determinant
    and quadratic corrections add exactly, even when the clocks differ.
    """

    def __init__(self, base, private, cross_modal, reference):
        # A drive shared across people can use the pooled lines, whose
        # orientation is common to everyone. Private lines and the screens
        # with a free sign per person remain specific to individual drives.
        shared = base.latent == "shared" and cross_modal == "pooled" and not private
        if base.M != 2 or base.noise == "lowrank_ou":
            raise ValueError(
                "spatial factors require individual drives, two views and white or diag_ou noise"
            )
        if base.latent != "individual" and not shared:
            raise ValueError(
                "spatial factors require individual drives, except "
                'latent="shared" with cross_modal="pooled" and no private factors'
            )
        super().__init__(
            base.problem, base.noise, taper=base.taper, latent=base.latent, spectrum=base.spectrum
        )
        if not isinstance(private, Mapping) or any(
            m not in self.problem.modalities
            or isinstance(r, bool)
            or not isinstance(r, (int, np.integer))
            or r < 1
            for m, r in private.items()
        ):
            raise ValueError("private must map modality names to positive integer ranks")
        self.private = dict(private)
        self.cross_modal = cross_modal
        self.reference = reference
        group = {key: i for i, key in enumerate(self.problem.groups)}
        self.row_group = np.array([group[k[:2]] for k in self.problem.keys])
        self.row_owner = self.owner[self.row_group]
        self.parts = {}
        for m, r in self.private.items():
            self.parts[m] = slice(self.n_extra, self.n_extra + self.people * r)
            self.n_extra += self.people * r
        self.length = slice(self.n_extra, self.n_extra + len(private))
        self.n_extra += len(private)
        self.scale = self._scales()

    def _scales(self):
        """Mean-square coherent gain for a unit drive on the first run."""
        _, jnp, _, _ = runtime()
        st = next(iter(self.struct.values()))
        gain = np.asarray(self._set_gain(st, jnp.asarray(self.problem.initial)))
        power = (abs(gain) ** 2).sum(-1) * st.set_weight[:, None]
        return {
            m: np.sqrt(2 * power[st.block_modality[st.set_blk] == j].sum() / st.n[j])
            for j, m in enumerate(self.problem.modalities)
        }

    def fitted_screen(self, data, kernels, alignment=None):
        """Repeat the rank diagnostic without treating the fitted filters as prespecified."""
        if self.cross_modal == "pooled":
            _, _, maps = _pooled_moments(data, self.problem, kernels, alignment)
            screen = _pooled_rank(maps, self.K)
        else:
            _, _, _, screen = _personal_maps(
                data, self.problem, kernels, self.cross_modal, self.reference, self.K
            )
        del screen["p_value"]
        screen["templates"] = {m: k.metadata for m, k in kernels.items()}
        return screen

    def spatial_data(self, data, d, alignment=None):
        p = self.problem
        if self.cross_modal == "pooled":
            paired, private, diagnostics = _pooled_directions(
                data, p, self.private, self.K, self.scale, alignment
            )
        elif self.cross_modal in ("anchored", "operator"):
            kernels = {m: p.responses[m].initial_kernel() for m in p.modalities}
            people, raw, lines, screen = _personal_maps(
                data, p, kernels, self.cross_modal, self.reference, self.K
            )
            paired, private = _assemble(
                p.modalities, people, raw, lines, self.private, self.K, self.scale, raw=True
            )
            screen["templates"] = {m: k.metadata for m, k in kernels.items()}
            diagnostics = dict(paired_rank=screen["rank"], spatial_screen=screen)
        else:
            paired, private, rank = _directions(data, p, self.private, self.K, self.scale)
            diagnostics = dict(paired_rank=rank)
        axes = np.stack([paired[s, m][j] for s, m, j in p.keys])
        if self.K == 1 and axes[p.keys.index(p.anchor), 0] < 0:
            axes *= -1
        norm = np.zeros((self.people, self.K))
        np.add.at(norm, self.row_owner, axes**2)
        lines = axes / np.sqrt(np.where(norm > 0, norm, 1))[self.row_owner]
        directions = {}
        for m in self.private:
            directions[m] = np.stack(
                [
                    private[s, m][j] if view == m else np.zeros(self.private[m])
                    for s, view, j in p.keys
                ]
            )
        # Keep the fixed design on device across optimiser calls.
        _, jnp, _, _ = runtime()
        lines = jnp.asarray(lines)
        directions = {m: jnp.asarray(v) for m, v in directions.items()}
        return (
            {run: dict(row, lines=lines, private=directions) for run, row in d.items()},
            axes,
            diagnostics,
        )

    def project(self, x, data, *, orient=False):
        _, jnp, _, _ = runtime()
        n = self.nk * self.K
        w = x[:n].reshape(self.nk, self.K)
        if self.cross_modal:
            lines = jnp.asarray(data["lines"])
            coeff = jnp.zeros((self.people, self.K)).at[self.row_owner].add(w * lines)
            if orient and isinstance(self.cross_modal, str) and self.latent == "individual":
                # The likelihood is invariant to each personal column sign.
                # Keep the spatial screen's orientation in the result. With
                # a shared drive the sign of a person's amplitude is fitted.
                coeff = jnp.abs(coeff)
            w = lines * coeff[self.row_owner]
        else:
            for m, v in data["private"].items():
                a = (
                    jnp.zeros((self.people, self.private[m], self.K))
                    .at[self.row_owner]
                    .add(v[:, :, None] * w[:, None, :])
                )
                w -= jnp.einsum("ir,irk->ik", v, a[self.row_owner])
        return x.at[:n].set(w.ravel())

    def start_extras(self):
        e = super().start_extras()
        for sl in self.parts.values():
            e[sl] = 1.0
        return e

    def extra_log_prior(self, e):
        _, jnp, _, _ = runtime()
        prior = super().extra_log_prior(e)
        for sl in self.parts.values():
            prior -= 0.5 * jnp.sum((e[sl] / self.problem.priors.loading_sd) ** 2)
        return prior - 0.5 * jnp.sum((e[self.length] / LENGTH_SCALE_PRIOR_SD) ** 2)

    def extras(self, e):
        jax, jnp, _, _ = runtime()
        out = super().extras(e)
        if self.private:
            idx = [self.problem.modalities.index(m) for m in self.private]
            a, b = self.ell_lo[idx], self.ell_hi[idx]
            out["spatial_lengths"] = jnp.exp(a + (b - a) * jax.nn.sigmoid(e[self.length]))
        return out

    def _run_nll(self, x, e, run, data, weights=None):
        _, jnp, _, _ = runtime()
        x = self.project(x, data)
        total = super()._run_nll(x, e, run, data, weights)
        if not self.private:
            return total
        st = self.struct[run]
        _, offset, white = self.problem.arrays(x)[:3]
        extras = self.extras(e)
        for block, groups, index in st.classes:
            j = st.block_modality[block]
            m = self.problem.modalities[j]
            if m not in self.private:
                continue
            noise, _ = self._block_noise(st, block, groups, extras, white)
            length = extras["spatial_lengths"][list(self.private).index(m)]
            distance = np.sqrt(3) * abs(st.tau_own[block]) * st.steps[j] / length
            ac = (1 + distance) * jnp.exp(-distance) * st.r_own[block]
            power = jnp.fft.fft(ac)[::2][: st.nf[j]].real
            gain = e[self.parts[m]].reshape(self.people, -1)[self.owner[groups]]
            ratio = gain[:, :, None] ** 2 * power / noise[:, None, :]
            idx = st.keys[index]
            v = data["private"][m][idx]
            y = data["J"][index] - offset[idx, None] * data["window"][index]
            projected = jnp.einsum("pfr,pfj->prj", v, y[:, :, : st.nf[j]])
            change = (
                jnp.log1p(ratio) - ratio / (1 + ratio) * abs(projected) ** 2 / noise[:, None, :]
            )
            cost = change.sum(1) @ st.element_weight[block]
            total += cost.sum() if weights is None else cost @ weights[groups]
        return total

    def private_maps(self, v, row):
        maps = {}
        for g, (person, m) in enumerate(self.problem.groups):
            if m in self.private:
                scale = v[self.n :][self.parts[m]].reshape(self.people, -1)[self.owner[g]]
                maps[person, m] = np.asarray(row["private"][m])[self.row_group == g] * scale
        return maps
