"""One balanced objective and its quadratic coordinate solvers.

Ridges average over fitted pairs / participant-runs. Loading ridges optionally
normalize each pair by its fitted feature count. Temporal penalties are duration
averages on the grid with trapezoid nodes.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .data import constant_features
from .grouping import latent_groups
from .operators import observation_operator, response_operator_derivatives


def _validate_loading_penalty_scaling(value):
    if value not in ("pair", "feature"):
        raise ValueError("loading_penalty_scaling must be 'pair' or 'feature'")
    return value


def _loading_penalty_divisor(loading, scaling):
    return loading.shape[0] if scaling == "feature" else 1


@dataclass
class ObservationBlock:
    subject: str
    run: str
    modality: str
    values: np.ndarray
    mask: np.ndarray
    times: np.ndarray
    H: object
    coefficients: np.ndarray
    valid: np.ndarray


class PreparedBlocks:
    """Fit-local fixed preprocessing with a bounded response-operator cache.

    Fixed support envelopes keep scored rows and all normalization independent
    of kernel candidates. Construct anew for each fit; never reuse across folds
    or datasets. Only H changes, while feature arrays are shared read-only by
    convention with the original blocks.

    An operator depends on the run grid, native timestamps, response support
    and kernel parameters, never on the participant. Blocks with bytewise
    identical timestamps in one run and modality therefore share one cached
    operator; treat cached matrices as read-only.
    """

    def __init__(self, blocks, grids, responses):
        self.blocks = blocks
        self.grids = grids
        self.supports = {m: r.support_envelope() for m, r in responses.items()}
        self.pairs = {(b.subject, b.modality) for b in blocks}
        self.cache = {}
        clocks = {}
        self.clocks = {
            (b.subject, b.run, b.modality): clocks.setdefault(
                (b.run, b.modality, b.times.tobytes()), len(clocks)
            )
            for b in blocks
        }

    def operator(self, block, kernel, derivatives=False):
        key = (
            self.clocks[block.subject, block.run, block.modality],
            tuple(kernel.parameters.items()),
        )
        cached = self.cache.get(key)
        if cached is None or (derivatives and cached[1] is None):
            args = (self.grids[block.run], block.times, kernel, self.supports[block.modality])
            if derivatives:
                h, gradients, _ = response_operator_derivatives(*args)
            else:
                h, _ = observation_operator(*args)
                gradients = None
            cached = (h, gradients)
            if key not in self.cache and len(self.cache) >= 256:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = cached
        return cached

    def __call__(self, kernels):
        if not self.pairs.issubset({(s, m) for s, mods in kernels.items() for m in mods}):
            raise ValueError("kernel candidates must retain all fitted pairs")
        return [
            replace(b, H=self.operator(b, kernels[b.subject][b.modality])[0]) for b in self.blocks
        ]


def response_reach(responses, weights=None):
    """How far the latent must extend (before, after) a run to score every row.

    A response reads the latent over its support envelope. A positive upper
    envelope edge reaches before the first observation; a negative lower edge
    reaches after the last one.
    """
    envelopes = [
        r.support_envelope()
        for m, r in responses.items()
        if weights is None or weights.get(m, 0) > 0
    ]
    if not envelopes:
        return (0.0, 0.0)
    return (
        float(max(0.0, max(hi for _, hi in envelopes))),
        float(max(0.0, -min(lo for lo, _ in envelopes))),
    )


def core_slice(grid, domain, dt):
    """The part of a padded latent grid that an unpadded grid would hold."""
    before = int(round((domain[0] - grid[0]) / dt))
    return slice(before, before + int(np.ceil((domain[1] - domain[0]) / dt)) + 1)


def build_grids(data, dt, reach=(0.0, 0.0)):
    """Latent grids and observed domains; ``reach`` pads each grid, not its domain.

    Padding is a whole number of cells, so the grid points inside a run are
    the same with and without it.
    """
    domains = {}
    for runs in data.values():
        for r, mods in runs.items():
            for ts in mods.values():
                t = ts.times[np.any(ts.mask, axis=1)]
                a, b = domains.get(r, (np.inf, -np.inf))
                domains[r] = (min(a, t[0]), max(b, t[-1]))
    grids = {}
    for r, (a, b) in domains.items():
        if b <= a:
            raise ValueError(f"run {r} needs positive observed duration")
        before = int(np.ceil(reach[0] / dt - 1e-12))
        after = int(np.ceil((b + reach[1] - a) / dt - 1e-12))
        grids[r] = a + dt * np.arange(-before, max(after, int(np.ceil((b - a) / dt))) + 1)
    return grids, domains


def fit_preprocessing(data, weights):
    stats = {}
    for s, runs in data.items():
        stats[s] = {}
        for m in dict.fromkeys(m for mods in runs.values() for m in mods if weights[m] > 0):
            series = [mods[m] for mods in runs.values() if m in mods]
            x = np.concatenate([ts.values for ts in series])
            mask = np.concatenate([ts.mask for ts in series])
            count = mask.sum(0)
            if np.any(count == 0):
                raise ValueError(f"no observed training values for feature in {s}/{m}")
            mean = np.where(mask, x, 0).sum(0) / count
            scale = np.sqrt(np.where(mask, (x - mean) ** 2, 0).sum(0) / count)
            constant = constant_features(x, mask, scale)
            scale[constant] = 1
            stats[s][m] = dict(mean=mean, scale=scale, constant_features=constant)
    return stats


def timestamp_weights(times, gap_threshold=None):
    """Trapezoid cells per segment; singleton cell uses median native interval."""
    if len(times) == 1:
        return np.ones(1)
    delta = np.diff(times)
    median = np.median(delta)
    threshold = 2 * median if gap_threshold is None else gap_threshold
    segments = np.split(np.arange(len(times)), np.flatnonzero(delta > threshold) + 1)
    q = np.zeros(len(times))
    for seg in segments:
        if len(seg) == 1:
            q[seg] = median
        else:
            d = np.diff(times[seg])
            q[seg] = np.r_[d[0] / 2, (d[:-1] + d[1:]) / 2, d[-1] / 2]
    return q / q.sum()


def make_blocks(
    data,
    grids,
    domains,
    preprocessing,
    kernels,
    responses,
    weights,
    gap_threshold=None,
    operator_cache=None,
    reach=(0.0, 0.0),
):
    """Build scored blocks. Optional cache must be scoped to fixed data/grids/responses.

    Cache holds at most 256 native observation operators; it never changes scores.
    Participants with bytewise identical timestamps in a run and modality share
    one operator, which callers must treat as read-only. ``reach`` is the
    latent padding before and after each run's observed domain: a row is scored
    when its support envelope fits inside the padded latent grid.
    """
    envelopes = {m: response.support_envelope() for m, response in responses.items()}
    blocks = []
    for s, runs in data.items():
        for r, mods in runs.items():
            local = []
            for m, ts in mods.items():
                if weights[m] <= 0 or m not in kernels.get(s, {}):
                    continue
                support = envelopes[m]
                kernel = kernels[s][m]
                key = (r, m, ts.times.tobytes(), type(kernel), tuple(kernel.parameters.items()))
                cached = None if operator_cache is None else operator_cache.get(key)
                if cached is None:
                    H, valid = observation_operator(grids[r], ts.times, kernels[s][m], support)
                    if operator_cache is not None:
                        if len(operator_cache) >= 256:
                            operator_cache.pop(next(iter(operator_cache)))
                        operator_cache[key] = (H, valid.copy())
                else:
                    H, valid = cached
                    valid = valid.copy()
                valid &= (ts.times - support[1] >= domains[r][0] - reach[0] - 1e-10) & (
                    ts.times - support[0] <= domains[r][1] + reach[1] + 1e-10
                )
                valid &= ts.mask.any(1)
                if not valid.any():
                    continue
                stats = preprocessing[s][m]
                if len(stats["mean"]) != ts.values.shape[1]:
                    raise ValueError("feature count differs from fitted mapping")
                x = np.where(ts.mask, (ts.values - stats["mean"]) / stats["scale"], 0)
                q = np.zeros(len(ts.times))
                q[valid] = timestamp_weights(ts.times[valid], gap_threshold)
                c = weights[m] * q[:, None] * ts.mask / np.maximum(ts.mask.sum(1), 1)[:, None]
                local.append(ObservationBlock(s, r, m, x, ts.mask, ts.times, H, c, valid))
            if not local:
                raise ValueError(f"no positively weighted usable observations in {s}/{r}")
            mass = sum(weights[b.modality] for b in local)
            for b in local:
                b.coefficients /= mass
            blocks.extend(local)
    nblocks = len({(b.subject, b.run) for b in blocks})
    for b in blocks:
        b.coefficients /= nblocks
    return blocks


def _penalty(
    grids,
    subjects,
    pooling,
    strength,
    ridge,
    temporal,
    affinity,
    population_reference=None,
):
    """Run matrices over participant x time, component identity is implicit."""
    result = {}
    n = len(subjects)
    for r, grid in grids.items():
        t = len(grid)
        dt = grid[1] - grid[0]
        duration = grid[-1] - grid[0]
        q = np.ones(t) * dt / duration
        q[[0, -1]] *= 0.5
        Q = sparse.diags(q)
        D = sparse.diags([-np.ones(t - 1), np.ones(t - 1)], [0, 1], shape=(t - 1, t))
        base = ridge * Q + temporal * (D.T @ D) / (dt * duration)
        if pooling in ("shared", "components"):
            groups = latent_groups(subjects, pooling, affinity)
            result[r] = sparse.block_diag([len(g) / n * base / len(grids) for g in groups]).tocsr()
            continue
        P = sparse.kron(sparse.eye(n), base) / (n * len(grids))
        if pooling == "population":
            L = np.eye(n) if population_reference is not None else np.eye(n) - np.ones((n, n)) / n
            P += strength * sparse.kron(L, Q) / (n * len(grids))
        elif pooling == "neighborhood":
            A = np.array([[affinity.get(i, {}).get(j, 0.0) for j in subjects] for i in subjects])
            L = np.diag(A.sum(1)) - A
            P += strength * sparse.kron(L, Q) / (max(n, 1) * len(grids))
        result[r] = P.tocsr()
    return result


def _latent_normals(blocks, loadings, group_index):
    """Yield normal equations for one run, sharing cached operators by identity.

    Keep temporal Grams used by multiple latent groups separate. Within a
    group, collect the remaining weight patterns and feature-specific masks
    for each operator before choosing which dimension to contract first.
    """
    by_weight = {}
    by_group = {}
    for b in blocks:
        index = group_index[b.subject]
        c = b.coefficients
        if np.all(c == c[:, :1]):
            # Include the final normalization and zeros for missing rows.
            key = (id(b.H), c.dtype, c[:, 0].tobytes())
            by_weight.setdefault(key, {}).setdefault(index, []).append(b)
        else:
            _, masked = by_group.setdefault((index, id(b.H)), ([], []))
            masked.append(b)

    for groups in by_weight.values():
        if len(groups) > 1:
            # Only the temporal Gram can be shared across latent coordinates.
            first = next(iter(groups.values()))[0]
            temporal = first.H.T @ first.H.multiply(first.coefficients[:, :1])
            for index, batch in groups.items():
                yield index, _kronecker_normal(batch, loadings, temporal)
        else:
            index, batch = next(iter(groups.items()))
            batches, _ = by_group.setdefault((index, id(batch[0].H)), ([], []))
            batches.append(batch)

    for (index, _), (batches, masked) in by_group.items():
        # Per distinct weight pattern: one temporal product, one Kronecker
        # expansion and one sparse addition. Row-wise: K(K+1)/2 products for
        # the whole group, whatever the number of patterns. The expansions
        # and additions cost more than the products: measured at K = 2, 3 and
        # 5, row-wise costs about 2.5 patterns' worth, so it wins from three.
        if not masked:
            first = batches[0][0]
            k = loadings[first.subject][first.modality].shape[1]
            if len(batches) <= min(2, k * (k + 1) // 2):
                for batch in batches:
                    yield index, _kronecker_normal(batch, loadings)
                continue
        yield index, _row_weighted_normal(batches, masked, loadings)


def _loading_sums(batch, loadings):
    gram = projected = 0
    for b in batch:
        w = loadings[b.subject][b.modality]
        gram += w.T @ w
        projected += (b.coefficients * b.values) @ w
    return gram, projected


def _kronecker_normal(batch, loadings, temporal=None):
    first = batch[0]
    h = first.H
    if temporal is None:
        temporal = h.T @ h.multiply(first.coefficients[:, :1])
    gram, projected = _loading_sums(batch, loadings)
    return sparse.kron(temporal, gram, format="csr"), np.asarray(h.T @ projected).ravel()


def _row_weighted_normal(batches, masked, loadings):
    """Sum W.T diag(c_t) W per observation row before applying the common H.

    For scalar row weights this is c_t * (W.T W). Linearity gives the
    (i, j) factor block H.T diag(gram[:, i, j]) H, symmetric in i and j.
    """
    gram = projected = 0
    for batch in batches:
        b = batch[0]
        loading_gram, projection = _loading_sums(batch, loadings)
        gram += b.coefficients[:, :1, None] * loading_gram
        projected += projection
    for b in masked:
        w = loadings[b.subject][b.modality]
        gram += np.einsum("tf,fi,fj->tij", b.coefficients, w, w, optimize=True)
        projected += (b.coefficients * b.values) @ w

    h = (masked[0] if masked else batches[0][0]).H
    k = gram.shape[1]
    rows, cols, values = [], [], []
    for i in range(k):
        for j in range(i + 1):
            temporal = (h.T @ h.multiply(gram[:, i, j, None])).tocoo()
            # Time-major order: latent coordinate (t, i) is at t * k + i.
            rows.append(temporal.row * k + i)
            cols.append(temporal.col * k + j)
            values.append(temporal.data)
            if i != j:
                rows.append(temporal.row * k + j)
                cols.append(temporal.col * k + i)
                values.append(temporal.data)
    size = h.shape[1] * k
    normal = sparse.coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(size, size),
    ).tocsr()
    return normal, np.asarray(h.T @ projected).ravel()


def solve_latents(
    blocks,
    grids,
    subjects,
    loadings,
    features,
    pooling,
    strength,
    ridge,
    temporal,
    affinity=None,
    fixed_latents=None,
    population_reference=None,
):
    penalties = _penalty(
        grids,
        subjects,
        pooling,
        strength,
        ridge,
        temporal,
        affinity,
        population_reference,
    )
    groups = latent_groups(subjects, pooling, affinity)
    group_index = {s: i for i, group in enumerate(groups) for s in group}
    output = {s: {} for s in subjects}
    diagnostics = []
    for r, grid in grids.items():
        n = len(groups)
        size = len(grid) * features
        normal = sparse.kron(penalties[r], sparse.eye(features)).tocsr()
        rhs = np.zeros(n * size)
        if pooling == "population" and population_reference is not None:
            q = np.ones(len(grid)) * (grid[1] - grid[0]) / (grid[-1] - grid[0])
            q[[0, -1]] *= 0.5
            anchor_rhs = strength * q[:, None] * population_reference[r] / (n * len(grids))
            rhs += np.tile(anchor_rhs.ravel(), n)
        run_blocks = (b for b in blocks if b.run == r)
        for index, (local_normal, local_rhs) in _latent_normals(run_blocks, loadings, group_index):
            offset = index * size
            if n == 1:
                normal += local_normal
            else:
                coo = local_normal.tocoo()
                normal += sparse.csr_matrix(
                    (coo.data, (coo.row + offset, coo.col + offset)),
                    shape=(n * size, n * size),
                )
            rhs[offset : offset + size] += local_rhs
        fixed_latents = fixed_latents or {}
        fixed_indices, fixed_values = [], []
        for i, group in enumerate(groups):
            fixed = [
                np.asarray(fixed_latents[s][r]) for s in group if r in fixed_latents.get(s, {})
            ]
            if fixed:
                if any(not np.array_equal(fixed[0], value) for value in fixed[1:]):
                    raise ValueError("fixed latent donors in a shared group must agree")
                fixed_indices.extend(range(i * size, (i + 1) * size))
                fixed_values.extend(fixed[0].ravel())
        z = np.zeros(n * size)
        if fixed_indices:
            free = np.setdiff1d(np.arange(n * size), fixed_indices)
            z[fixed_indices] = fixed_values
            conditional_rhs = rhs[free] - (normal @ z)[free]
            system = normal[free][:, free]
        else:
            # No fixed donors: avoid slicing copies of the entire sparse matrix.
            free, system, conditional_rhs = slice(None), normal, rhs
        if conditional_rhs.size:
            z[free] = spsolve(system.tocsc(), conditional_rhs)
        error = (normal @ z - rhs)[free]
        residual = np.linalg.norm(error) / max(np.linalg.norm(conditional_rhs), 1e-15)
        success = bool(np.isfinite(z).all() and residual < 1e-7)
        diagnostics.append(
            dict(
                run=r,
                success=success,
                relative_residual=float(residual),
                solver="spsolve",
            )
        )
        if not success:
            raise RuntimeError(f"latent sparse solve failed in {r}: residual {residual}")
        for i, s in enumerate(subjects):
            index = group_index[s]
            output[s][r] = z[index * size : (index + 1) * size].reshape(len(grid), features).copy()
    return output, diagnostics


def solve_loadings(blocks, latents, ridge, loading_penalty_scaling="pair"):
    loading_penalty_scaling = _validate_loading_penalty_scaling(loading_penalty_scaling)
    pairs = list(dict.fromkeys((b.subject, b.modality) for b in blocks))
    output = {}
    for s, m in pairs:
        local = [b for b in blocks if (b.subject, b.modality) == (s, m)]
        designs = [b.H @ latents[s][b.run] for b in local]
        k = designs[0].shape[1]
        W = np.zeros((local[0].values.shape[1], k))
        penalty = (
            np.eye(k) * ridge / (len(pairs) * _loading_penalty_divisor(W, loading_penalty_scaling))
        )
        if all(np.all(b.coefficients == b.coefficients[:, :1]) for b in local):
            # A single factorization serves all features with common row weights.
            normal, rhs = penalty.copy(), np.zeros((k, len(W)))
            for b, z in zip(local, designs):
                weighted = z.T * b.coefficients[:, 0]
                normal += weighted @ z
                rhs += weighted @ b.values
            W[:] = np.linalg.solve(normal, rhs).T
        else:
            # Arbitrary feature masks retain separate systems, solved in batches.
            products = [np.einsum("ti,tj->tij", z, z).reshape(len(z), k * k) for z in designs]
            for start in range(0, len(W), 256):
                stop = min(start + 256, len(W))
                normal = np.broadcast_to(penalty, (stop - start, k, k)).copy()
                rhs = np.zeros((stop - start, k))
                for b, z, zz in zip(local, designs, products):
                    c = b.coefficients[:, start:stop]
                    normal += (c.T @ zz).reshape(-1, k, k)
                    rhs += (c * b.values[:, start:stop]).T @ z
                W[start:stop] = np.linalg.solve(normal, rhs[..., None])[..., 0]
        output.setdefault(s, {})[m] = W
    return output


def complete_objective(
    blocks,
    grids,
    latents,
    loadings,
    pooling,
    strength,
    ridge,
    temporal,
    loading_ridge,
    affinity=None,
    kernel_penalty=0.0,
    population_reference=None,
    loading_penalty_scaling="pair",
):
    loading_penalty_scaling = _validate_loading_penalty_scaling(loading_penalty_scaling)
    value = float(kernel_penalty)
    for b in blocks:
        residual = b.values - (b.H @ latents[b.subject][b.run]) @ loadings[b.subject][b.modality].T
        value += np.sum(b.coefficients * residual**2)
    pairs = [w for mods in loadings.values() for w in mods.values()]
    value += (
        loading_ridge
        * sum(np.sum(w * w) / _loading_penalty_divisor(w, loading_penalty_scaling) for w in pairs)
        / len(pairs)
    )
    subjects = list(latents)
    penalties = _penalty(
        grids,
        subjects,
        pooling,
        strength,
        ridge,
        temporal,
        affinity,
        population_reference,
    )
    for r, P in penalties.items():
        z = np.concatenate([latents[g[0]][r] for g in latent_groups(subjects, pooling, affinity)])
        value += np.sum(z * (P @ z))
        if pooling == "population" and population_reference is not None:
            grid = grids[r]
            q = np.ones(len(grid)) * (grid[1] - grid[0]) / (grid[-1] - grid[0])
            q[[0, -1]] *= 0.5
            center = population_reference[r]
            factor = strength / (len(subjects) * len(grids))
            for subject in subjects:
                value += factor * np.sum(
                    q[:, None] * (center**2 - 2 * latents[subject][r] * center)
                )
    return float(value)
