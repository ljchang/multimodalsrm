"""Conditional spatial factors for GPAlign: within-subject pairs and across-subject pooled lines."""

from collections.abc import Mapping
from itertools import combinations

import numpy as np
from scipy.linalg import svd

from .bayesian._backend import runtime
from .bayesian.whittle_likelihood import LENGTH_SCALE_PRIOR_SD, CoherentWhittle
from .spectral import transfer_function

# Power of the inverse covariance on each side of a cross-modal map. A half is
# canonical correlation. One, a regression in both directions, divides a strong
# common activity by its own variance and loses it. In between, the map stays
# least affected by strong activity of one view alone.
POWER = 0.75


def ridge_spectrum(values, filters, samples):
    """Filter the observations after the ridge metric, in the smaller of the two systems."""
    x = np.concatenate(values)
    ridge = np.sum(x**2) / samples
    if ridge <= 0:
        raise ValueError("spatial factors need varying observations in every view")
    # X (X'X + rI)^-p from the thin decomposition. Overall gains cancel in the screen.
    u, size, vt = svd(x, full_matrices=False)
    z = (u * (size * (size**2 + ridge) ** -POWER)) @ vt
    spectra = []
    start = 0
    for run, h in zip(values, filters):
        fft = np.fft.rfft(z[start : start + len(run)], axis=0)
        spectra.append(fft[1 : len(h) + 1] * h[:, None] / np.sqrt(len(run)))
        start += len(run)
    return np.concatenate(spectra)


def _view(values, filters, capacity):
    """Whiten the leading PC time courses after applying the other views' responses.

    filters holds each other view's transfer function per run. The whitening
    pools the filtered power over the other views, so that the view has one
    coordinate system for all of them.
    """
    raw = np.concatenate(values)
    cov = raw.T @ raw / len(raw)
    eig, vec = np.linalg.eigh(cov)
    if eig[-1] <= 0:
        raise ValueError("spatial factors need varying observations in every view")
    # Retain conspicuous spikes above a white noise bulk. This is a
    # dimension screen, not a calibrated rank test for colored noise.
    count = min(capacity, len(eig))
    noise = eig[:-count].mean() if count < len(eig) else 0.0
    edge = noise * (1 + np.sqrt(len(eig) / len(raw))) ** 2
    keep = min(count, max(1, np.sum(eig > edge)))
    pc = vec[:, -keep:]
    y = {
        other: np.concatenate(
            [np.fft.rfft(x @ pc, axis=0)[1 : len(h) + 1] * h[:, None] for x, h in zip(values, hs)]
        )
        for other, hs in filters.items()
    }
    if len(y) > 1:
        # Equal power through every other view's response, whatever its gain,
        # its units and the number of frequencies the two share.
        y = {k: z / max(np.linalg.norm(z), np.finfo(float).tiny) for k, z in y.items()}
    power, rot = np.linalg.eigh(sum((z.conj().T @ z).real for z in y.values()))
    good = power > max(0.0, power[-1] * 1e-10)
    wh = rot[:, good] / np.sqrt(power[good])
    return cov, pc @ wh, {other: z @ wh for other, z in y.items()}


def _block_eigenvalues(blocks, starts, limit=1, vectors=False):
    """Leading eigenpairs of the symmetric matrix with these off-diagonal blocks.

    blocks maps view pairs to (batch, features, features) arrays. With two
    views the positive eigenvalues are the singular values of the one block
    and the eigenvectors stack its left and right singular vectors.
    """
    if len(blocks) == 1:
        block = next(iter(blocks.values()))
        if not vectors:
            if block.shape[1] < block.shape[2]:
                block = block.transpose(0, 2, 1)
            gram = np.linalg.eigvalsh(block.transpose(0, 2, 1) @ block)
            return np.sqrt(np.maximum(0, gram[:, ::-1][:, :limit]))
        u, value, vt = svd(block[0], full_matrices=False, lapack_driver="gesvd")
        return value[:limit], [u[:, :limit], vt.T[:, :limit]]
    batch = len(next(iter(blocks.values())))
    full = np.zeros((batch, starts[-1], starts[-1]))
    for (a, b), block in blocks.items():
        full[:, starts[a] : starts[a + 1], starts[b] : starts[b + 1]] = block
        full[:, starts[b] : starts[b + 1], starts[a] : starts[a + 1]] = block.transpose(0, 2, 1)
    if not vectors:
        return np.maximum(0, np.linalg.eigvalsh(full)[:, ::-1][:, :limit])
    value, vector = np.linalg.eigh(full[0])
    vector = vector[:, ::-1][:, :limit]
    return value[::-1][:limit], [vector[a:b] for a, b in zip(starts, starts[1:])]


def _orthonormal(a):
    """Orthonormal columns spanning a's, each kept on its own side."""
    q, upper = np.linalg.qr(a)
    return q * np.where(upper.diagonal() < 0, -1.0, 1.0)


def _paired(views, limit, rng, bins):
    """CCA on common positive frequencies, preserving the within-view spectra.

    bins holds each pair's number of common frequencies in every run.
    """
    size = [v[1].shape[1] for v in views]
    if min(size) == 0:
        raise ValueError("need energy in the common passband")
    starts = np.r_[0, np.cumsum(size)]
    terms = {
        (a, b): views[a][2][b].conj()[:, :, None] * views[b][2][a][:, None, :]
        for a, b in combinations(range(len(views)), 2)
    }
    total = {pair: t.sum(0).real[None] for pair, t in terms.items()}
    scores = np.zeros(limit)
    if len(views) == 2:
        u, value, vt = np.linalg.svd(total[0, 1][0], full_matrices=False)
        axes = [u, vt.T]
    else:
        value, axes = _block_eigenvalues(total, starts, limit, vectors=True)
        # A view's sign relative to the others is part of the direction.
        axes = [_orthonormal(a) if a.shape[1] <= a.shape[0] else a for a in axes]
        value = np.maximum(value, 0)
    scores[: min(len(value), limit)] = value[:limit]
    # Parallel analysis. Rotate each frequency as a whole within a view.
    # Pairs share a run's lowest frequencies, however many each has.
    longest = np.max(list(bins.values()), axis=0)
    first = np.r_[0, np.cumsum(longest)]
    phases = [np.zeros((99, first[-1]))] + [rng.random((99, first[-1])) for _ in views[1:]]
    samples = {}
    for (a, b), t in terms.items():
        index = np.concatenate([i + np.arange(n) for i, n in zip(first, bins[a, b])])
        phase = np.exp(2j * np.pi * (phases[b] - phases[a])[:, index])
        samples[a, b] = (phase @ t.reshape(len(t), -1)).real.reshape(-1, *t.shape[1:])
    return axes, scores, _block_eigenvalues(samples, starts)[:, 0]


def _filters(runs, problem, kernels=None, shifts=None):
    """filters[a][b]: view b's transfer function for view a, on their common frequencies per run.

    shifts moves each view's response later by that many seconds.
    """
    names = problem.modalities
    shifts = shifts or {}
    if kernels is None:
        kernels = {m: problem.responses[m].initial_kernel() for m in names}
    filters = [{} for _ in names]
    for a, b in combinations(range(len(names)), 2):
        filters[a][b], filters[b][a] = [], []
        for run in runs.values():
            pair = [run[names[a]], run[names[b]]]
            duration = [len(v.times) * float(np.diff(v.times).mean()) for v in pair]
            if not np.isclose(*duration):
                raise ValueError("spatial factors need equal FFT periods in every modality")
            bins = (min(len(v.times) for v in pair) + 1) // 2
            if bins <= 1:
                raise ValueError("spatial factors need positive common frequencies")
            omega = 2 * np.pi * np.arange(1, bins) / duration[0]
            for i, j in ((a, b), (b, a)):
                h = transfer_function(kernels[names[j]], omega)
                h = h * np.exp(-1j * omega * shifts.get(names[j], 0.0))
                filters[i][j].append(h * np.exp(-1j * omega * run[names[i]].times[0]))
    return filters


def _centered(person, runs, modality):
    values = [person[key][modality].values for key in runs if modality in person.get(key, {})]
    return [x - x.mean(0) for x in values]


def _metric(cov, samples, power):
    """(cov + ridge)^-power, with one average slow-sample share of the variance as ridge."""
    ridge = np.trace(cov) / samples
    if ridge <= 0:
        raise ValueError("spatial factors need varying observations in every view")
    values, axes = np.linalg.eigh(cov)
    return (axes * (np.maximum(values, 0) + ridge) ** -power) @ axes.T


def _mean_metric(covs, samples, power, *, raw=False):
    """Apply the average of the people's metrics to columns.

    raw: covs holds observations, not covariances. A wide view then needs no
    features by features matrix.
    """
    if not raw:
        return np.mean([_metric(cov, samples, power) for cov in covs], 0).__matmul__
    parts = []
    for x in covs:
        _, size, vt = svd(x / np.sqrt(len(x)), full_matrices=False)
        ridge = np.sum(size**2) / samples
        parts.append((vt, (size**2 + ridge) ** -power - ridge**-power, ridge**-power))

    def apply(columns):
        return sum(
            vt.T @ (gain[:, None] * (vt @ columns)) + rest * columns for vt, gain, rest in parts
        ) / len(parts)

    return apply


def _ridge_moment(views, filters, samples):
    """A regularized within-person map between two feature spaces."""
    covariances, spectra = [], []
    for values, kernels in zip(views, filters):
        raw = np.concatenate(values)
        covariances.append(raw.T @ raw / len(raw))
        spectra.append(
            np.concatenate(
                [
                    np.fft.rfft(x, axis=0)[1 : len(h) + 1] * h[:, None] / np.sqrt(len(x))
                    for x, h in zip(values, kernels)
                ]
            )
        )
    moment = (spectra[0].conj().T @ spectra[1]).real
    first, second = (_metric(c, samples, POWER) for c in covariances)
    return covariances, first @ moment @ second


def _contrast_spectra(maps, weights, limit, scale=None):
    starts = _starts(maps)
    scores = []
    for batch in np.array_split(weights, 10):  # Bound temporary storage.
        blocks = {
            pair: np.tensordot(
                (batch if scale is None else batch * scale[pair]) / len(block), block, axes=1
            )
            for pair, block in maps.items()
        }
        scores.extend(_block_eigenvalues(blocks, starts, limit))
    return np.asarray(scores)


def _starts(maps):
    """Each view's first row in the matrix of all views' features."""
    size = {}
    for (a, b), block in maps.items():
        size[a], size[b] = block.shape[1:]
    return np.r_[0, np.cumsum([size[a] for a in sorted(size)])]


def _pooled_rank(maps, limit):
    """Screen for any association, then compare extra directions to noise contrasts.

    A pair of views that a person was not recorded in together has a map of
    zeros. Each pair so counts by the number of people who have it.
    """
    count = len(next(iter(maps.values())))
    has = {pair: np.any(block != 0, axis=(1, 2)) for pair, block in maps.items()}
    for view in {v for pair in maps for v in pair}:
        if np.any([h for pair, h in has.items() if view in pair], axis=0).sum() < 8:
            raise ValueError(
                "pooled spatial factors require at least eight participants with each modality"
            )
    # Global reversal is redundant. Sample 99 distinct nonidentity patterns
    # with the first sign fixed, preserving each person's whole recording.
    rng = np.random.default_rng(0)
    flips = set()
    while len(flips) < 99:
        pattern = tuple(rng.choice((-1, 1), count - 1))
        if -1 in pattern:
            flips.add(pattern)
    signs = np.ones((100, count))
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
        # They balance among people with the same pairs, so in every pair.
        kinds = np.unique(np.array(list(has.values())), axis=1, return_inverse=True)[1].ravel()
        groups = [np.flatnonzero(kinds == k) for k in range(kinds.max() + 1)]
        patterns = [[1, -1] * (len(g) // 2) + [0] * (len(g) % 2) for g in groups]
        used = np.zeros(count)
        for g, pattern in zip(groups, patterns):
            used[g] = np.abs(pattern).mean()
        size = {pair: (h.sum(), used[h].sum()) for pair, h in has.items() if h.any()}
        if count > 8 and all(2 * kept >= people for people, kept in size.values()):
            contrasts = np.zeros((99, count))
            for row in contrasts:
                for g, pattern in zip(groups, patterns):
                    row[g] = rng.permutation(pattern)
            scale = {pair: 1.0 for pair in maps}
            scale.update({pair: np.sqrt(people / kept) for pair, (people, kept) in size.items()})
            extra = float(_contrast_spectra(maps, contrasts, 1, scale).max())
        # Identical maps can have zero contrast and roundoff-sized
        # eigenvalues in the Gram matrix of the mean.
        size = max(count, *(n for block in maps.values() for n in block.shape))
        tol = observed[0] * np.sqrt(np.finfo(float).eps * size)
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
    """Each person's map in every view, learned from the other people alone.

    The maps are the leading directions of the matrix that holds every pair of
    views' map off its diagonal: with two views, the map's singular vectors.
    A map learned from a person's own recording follows the noise that happens
    to agree with the starting response, and the fit then finds that response's
    delay again in the same recording.
    """
    starts = _starts(maps)
    total = {pair: block.sum(0) for pair, block in maps.items()}

    def templates(blocks):
        return _block_eigenvalues({k: v[None] for k, v in blocks.items()}, starts, rank, True)[1]

    basis = np.vstack(templates(total))
    for i in range(len(next(iter(maps.values())))):
        held = templates({pair: total[pair] - block[i] for pair, block in maps.items()})
        # Align the leave-one-out templates by one joint rotation.
        left, _, right = np.linalg.svd(np.vstack(held).T @ basis)
        yield tuple(h @ (left @ right) for h in held)


def _all_runs(data, names):
    """Every run with a recording of each modality, for the clocks."""
    out = {}
    for own in data.values():
        for run, views in own.items():
            for m, y in views.items():
                out.setdefault(run, {}).setdefault(m, y)
    return {run: {m: views[m] for m in names} for run, views in out.items()}


def _pooled_moments(data, problem, kernels, alignment=None, shifts=None):
    """Each person's covariances, and their map between every pair of views at unit norm.

    Unit norm frees each pair from its features' units, its responses' gains
    and its number of common frequencies. The map is zero for a pair that the
    person was not recorded in together, and the covariance of a view that
    they lack is None.
    """
    runs = _all_runs(data, problem.modalities)
    names = problem.modalities
    filters = _filters(runs, problem, kernels, shifts)
    pairs = list(combinations(range(len(names)), 2))
    count = {m: next(iter(runs.values()))[m].values.shape[1] for m in names}
    if any(
        y.values.shape[1] != count[m]
        for own in data.values()
        for views in own.values()
        for m, y in views.items()
    ):
        raise ValueError("pooled spatial factors need matching feature counts across people")
    people = sorted(data, key=repr)
    covs, maps = [], {pair: [] for pair in pairs}
    for person in people:
        own = data[person]
        has = [[m in own.get(run, {}) for run in runs] for m in names]
        views = [_centered(own, runs, m) for m in names]
        if alignment is not None:
            j = names.index(alignment.view)
            views[j] = [alignment.to_aligned(person, x) for x in views[j]]
        # By run, with None where the person has no recording.
        views = [[next(v) if h else None for h in row] for v, row in zip(map(iter, views), has)]
        cov = [None] * len(names)
        for a, b in pairs:
            both = [i for i in range(len(runs)) if has[a][i] and has[b][i]]
            if not both:
                maps[a, b].append(np.zeros((count[names[a]], count[names[b]])))
                continue
            pair = [[views[j][i] for i in both] for j in (a, b)]
            filtered = [[filters[j][k][i] for i in both] for j, k in ((a, b), (b, a))]
            samples = sum(min(len(x), len(y)) for x, y in zip(*pair))
            if alignment is None:
                (cov[a], cov[b]), moment = _ridge_moment(pair, filtered, samples)
            else:
                # Same trace ridge, using sample-space solves for wide views.
                x, y = [ridge_spectrum(v, h, samples) for v, h in zip(pair, filtered)]
                moment = (x.conj().T @ y).real
                cov[a], cov[b] = map(np.concatenate, pair)
            norm = np.linalg.norm(moment)
            if norm == 0:
                raise ValueError("need energy in the common passband")
            maps[a, b].append(moment / norm)
        for j, values in enumerate(views):
            if cov[j] is None and any(has[j]):
                # Never recorded together with another view.
                x = np.concatenate([v for v in values if v is not None])
                cov[j] = x.T @ x / len(x) if alignment is None else x
        covs.append(cov)
    return people, covs, {pair: np.stack(block) for pair, block in maps.items()}


def _pooled_directions(data, problem, private, limit, alignment=None, shifts=None, rank=None):
    """Screen for common directions, or recompute them at moved responses.

    Without shifts the starting responses filter the views and the screen
    chooses the rank. With shifts, each view's starting response is moved
    later by that many seconds and the directions are recomputed for the
    given rank. Nothing is tested then, because delays fitted to the same
    recordings are not prespecified.
    """
    screened = shifts is None
    kernels = {m: problem.responses[m].initial_kernel() for m in problem.modalities}
    people, covs, maps = _pooled_moments(data, problem, kernels, alignment, shifts)
    diagnostics = {}
    if screened:
        screen = _pooled_rank(maps, limit)
        screen["templates"] = {m: k.metadata for m, k in kernels.items()}
        rank = screen["rank"]
        diagnostics["spatial_screen"] = screen
    diagnostics["paired_rank"] = rank
    starts = _starts(maps)
    empty = [np.zeros((b - a, 0)) for a, b in zip(starts, starts[1:])]
    lines = _pooled_lines(maps, rank) if rank else (empty for _ in people)
    if rank:
        # From the screen's coordinates to weights on the features, with the
        # average metric so that everyone keeps one map.
        runs = _all_runs(data, problem.modalities)
        count = sum(min(len(run[m].times) for m in problem.modalities) for run in runs.values())
        back = [
            _mean_metric(
                [c[j] for c in covs if c[j] is not None],
                count,
                1 - POWER,
                raw=alignment is not None,
            )
            for j in range(len(starts) - 1)
        ]
        lines = [tuple(apply(x) for apply, x in zip(back, line)) for line in lines]
    paired, separate = _assemble(
        problem.modalities, people, covs, lines, private, limit, raw=alignment is not None
    )
    if alignment is not None:
        # Return to native coordinates before optimizing. All subsequent
        # likelihood, posterior and reporting paths see the original data.
        for person in people:
            key = person, alignment.view
            if key not in paired:
                continue
            paired[key] = alignment.to_native(person, paired[key])
            if key in separate:
                separate[key] = alignment.to_native(person, separate[key])
    return paired, separate, diagnostics


def _directions(data, problem, private, limit):
    """Estimate paired spatial lines first, then residual private eigenvectors."""
    names = problem.modalities
    capacity = limit + max(private.values(), default=0)
    runs = next(iter(data.values()))
    filters = _filters(runs, problem)
    bins = {(a, b): [len(h) for h in filters[a][b]] for a, b in combinations(range(len(names)), 2)}
    candidates = []
    rng = np.random.default_rng(0)
    # Stable assignment of random rotations when a roster is reordered.
    people = sorted(data, key=repr)
    for name in people:
        person = data[name]
        views = [_view(_centered(person, runs, m), h, capacity) for m, h in zip(names, filters)]
        axes, scores, null = _paired(views, limit, rng, bins)
        candidates.append((views, axes, scores, null))
    scores = np.mean([a[2] for a in candidates], 0)
    threshold = np.mean([a[3] for a in candidates], 0).max()
    rank = int((scores > threshold).sum())
    covs = [[v[0] for v in views] for views, *_ in candidates]
    lines = (
        [v[1] @ axis[:, :rank] for v, axis in zip(views, axes)] for views, axes, *_ in candidates
    )
    paired, separate = _assemble(names, people, covs, lines, private, limit)
    return paired, separate, rank


def _assemble(names, people, covs, directions, private, limit, *, raw=False):
    paired, separate = {}, {}
    for person, blocks, axes in zip(people, covs, directions):
        for m, cov, lines in zip(names, blocks, axes):
            if cov is None:
                continue
            r = private.get(m, 0)
            if r + limit > cov.shape[1]:
                raise ValueError("common and private ranks exceed the feature count")
            q, upper = np.linalg.qr(lines)
            q *= np.sign(upper.diagonal())
            # The observed variance along a direction, noise included, only
            # starts the amplitude that the fit estimates in each view.
            projected = cov @ q
            variance = (projected**2).mean(0) if raw else (q * projected).sum(0)
            a = q * np.sqrt(variance)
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

    def __init__(self, base, private, coupling, reference):
        # A drive shared across people can use the pooled lines, whose
        # orientation is common to everyone. Private lines and the screens
        # with a free sign per person remain specific to individual drives.
        shared = base.latent == "shared" and coupling == "across_subject" and not private
        if base.noise == "lowrank_ou":
            raise ValueError("spatial factors require white or diag_ou noise")
        if base.latent != "idiosyncratic" and not shared:
            raise ValueError(
                'spatial factors require latent="idiosyncratic", except latent="shared" '
                'with cross_modal_coupling="across_subject" and no private factors'
            )
        super().__init__(
            base.problem,
            base.noise,
            taper=base.taper,
            latent=base.latent,
            spectrum=base.spectrum,
            ranges=base.ranges,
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
        self.coupling = coupling
        self.reference = reference
        group = {key: i for i, key in enumerate(self.problem.groups)}
        self.row_group = np.array([group[k[:2]] for k in self.problem.keys])
        self.row_owner = self.owner[self.row_group]
        # Each person's row group for the view whose sign orients the person:
        # the reference, or the first one of a person who lacks it.
        first = {}
        for person, m in self.problem.groups:
            if person not in first or m == reference:
                first[person] = m
        self.anchor_group = np.array([group[key] for key in first.items()])
        self.parts = {}
        for m, r in self.private.items():
            self.parts[m] = slice(self.n_extra, self.n_extra + self.people * r)
            self.n_extra += self.people * r
        self.length = slice(self.n_extra, self.n_extra + len(private))
        self.n_extra += len(private)

    def fitted_screen(self, data, kernels, alignment=None):
        """Repeat the rank diagnostic without treating the fitted filters as prespecified."""
        _, _, maps = _pooled_moments(data, self.problem, kernels, alignment)
        screen = _pooled_rank(maps, self.K)
        del screen["p_value"]
        screen["templates"] = {m: k.metadata for m, k in kernels.items()}
        return screen

    def spatial_data(self, data, d, alignment=None, shifts=None, rank=None):
        """Attach the fixed directions to the likelihood data.

        shifts and rank recompute the across-subject directions with the
        starting responses moved by those delays, without repeating the screen.
        """
        p = self.problem
        if self.coupling == "across_subject":
            paired, private, diagnostics = _pooled_directions(
                data, p, self.private, self.K, alignment, shifts, rank
            )
        else:
            paired, private, rank = _directions(data, p, self.private, self.K)
            diagnostics = dict(paired_rank=rank)
        axes = np.stack([paired[s, m][j] for s, m, j in p.keys])
        if self.K == 1 and axes[p.keys.index(p.anchor), 0] < 0:
            axes *= -1
        # Unit directions. Each person's amplitude in each view is fitted.
        norm = np.zeros((len(p.groups), self.K))
        np.add.at(norm, self.row_group, axes**2)
        lines = axes / np.sqrt(np.where(norm > 0, norm, 1))[self.row_group]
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
        """Restrict each person's loadings in each view to the fixed directions."""
        _, jnp, _, _ = runtime()
        n = self.nk * self.K
        w = x[:n].reshape(self.nk, self.K)
        if self.coupling != "none":
            lines = jnp.asarray(data["lines"])
            shape = (len(self.problem.groups), self.K)
            coeff = jnp.zeros(shape).at[self.row_group].add(w * lines)
            if orient and self.coupling == "across_subject" and self.latent == "idiosyncratic":
                # The likelihood is invariant to each personal column sign.
                # Keep the spatial screen's orientation in the result. With
                # a shared drive the sign of a person's amplitude is fitted.
                sign = jnp.where(coeff[self.anchor_group] < 0, -1.0, 1.0)
                coeff = coeff * sign[self.owner]
            w = lines * coeff[self.row_group]
        else:
            for m, v in data["private"].items():
                a = (
                    jnp.zeros((self.people, self.private[m], self.K))
                    .at[self.row_owner]
                    .add(v[:, :, None] * w[:, None, :])
                )
                w -= jnp.einsum("ir,irk->ik", v, a[self.row_owner])
        return x.at[:n].set(w.ravel())

    def reversed_views(self, x, data):
        """(participant, modality, factor) whose fitted map opposes the pooled orientation.

        Relative to the view whose sign orients each person, the reference if they have it.
        """
        w = np.asarray(x)[: self.nk * self.K].reshape(self.nk, self.K)
        coeff = np.zeros((len(self.problem.groups), self.K))
        np.add.at(coeff, self.row_group, w * np.asarray(data["lines"]))
        relative = coeff * coeff[self.anchor_group][self.owner]
        return [(*self.problem.groups[g], int(k)) for g, k in zip(*np.nonzero(relative < 0))]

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
                jnp.log1p(ratio)
                - ratio / (1 + ratio) * (projected.real**2 + projected.imag**2) / noise[:, None, :]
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
