"""Coherent debiased Whittle likelihood of the GP model, per frequency.

The exact GP likelihood factorises the covariance of every observation of a
run. Here each series is transformed with a discrete Fourier transform and
coefficients at different frequencies are treated as independent, which makes
the cost linear in the number of samples. Three points keep that approximation
honest.

Debiased
    The second moments of the coefficients are computed for the finite record,
    window and missing samples that were actually used (the Fourier transform of
    the model's time-domain covariance times the window's correlation), not from
    the continuous spectrum, so windows, masks and aliasing cost no bias in the
    moments themselves.

Mixed sampling rates
    A modality sampled every ``R`` fine-grid steps has coefficients that are
    periodic in the frequency index: its coefficient at ``k`` is also its
    coefficient at every alias of ``k``. Coefficients are therefore grouped into
    alias sets, all coefficients whose index is plus or minus ``c`` modulo the
    slowest modality's length, and a set is modelled jointly. Sets are treated
    as independent. The slowest sampling interval must be a whole multiple of
    every other one, so that no alias relation falls between sets. A set at
    frequency zero or at the slowest modality's Nyquist frequency can hold both
    real and complex coefficients; it is split into a real and a complex subset
    that are treated as independent, which drops their covariance.

Coherent
    On a finite record the signal's expected cross-periodogram is not rank one
    per latent factor: a response that changes within one resolution bandwidth
    leaves a remainder that a per-frequency Gaussian reads as a new shared
    component at every frequency, with variance proportional to the squared
    loadings. That remainder can favour a wide response with inflated loadings.
    Project onto the latent's finite-record coefficients instead. When every
    observation clock is slow, resolve the latent at half a GP length scale or
    finer. Distinct latent frequencies can then contribute to one observed
    bin even when both modalities have the same clock.

Private noise is white, or white plus one Ornstein-Uhlenbeck process per
feature with a variance per participant and modality and a length scale per
modality (``"diag_ou"``). ``"lowrank_ou"`` adds a unit-variance Matern-3/2
process shared by the features of each participant and modality.

For simultaneous recordings the individual drive can supply a fraction
``q`` of each participant's latent variance. With coherent loading matrix
``F_i`` in one alias set, the signal covariance between people i and j is
``(1 - q) F_i F_j^H`` for different people and ``F_i F_i^H`` for one person.
The shared and individual models fix q at zero and one respectively.
The joint model estimates one q for all runs, factors and participants.
"""

from math import lcm

import numpy as np

from ._backend import runtime, temporal_values

NOISE = ("white", "diag_ou", "lowrank_ou")
TAU2_PRIOR = (np.log(0.1), 3.0)
LENGTH_SCALE_PRIOR_SD = 2.0
GRID_TOLERANCE = 1e-6
HESSIAN_CHUNK = 64


def tukey(fraction, n):
    """Tukey window with ``fraction`` of its length tapered, scaled to mean square one."""
    g = np.ones(n)
    m = int(np.floor(fraction * n / 2))
    if m:
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(m) + 0.5) / m)
        g[:m], g[n - m :] = ramp, ramp[::-1]
    return g * np.sqrt(n / np.sum(g**2))


def _common_step(steps):
    """Fine-grid step and the integer number of fine steps in each modality's interval."""
    base = float(min(steps))
    for q in range(1, 41):
        ratios = np.asarray(steps) * q / base
        if np.allclose(ratios, np.rint(ratios), rtol=0.0, atol=1e-6):
            return base / q, np.rint(ratios).astype(int)
    raise ValueError(
        "sampling intervals need a common divisor of at least a fortieth of the shortest"
    )


class Run:
    """One run: every modality's regular grid embedded in a common fine grid."""

    def __init__(self, problem, run, taper, *, minimum_length=None):
        system = problem.systems[run]
        key_index, group_index, modality_index = problem._packed[run]
        times, values = np.asarray(system.times), np.asarray(system.values)
        keys, first = np.unique(key_index, return_index=True)
        self.keys, self.key_group, self.key_modality = (
            keys,
            group_index[first],
            modality_index[first],
        )
        count = len(problem.modalities)
        starts, steps, slots = np.zeros(count), np.zeros(count), np.zeros(count, int)
        for m in range(count):
            t = np.unique(times[modality_index == m])
            if len(t) < 2:
                raise ValueError(
                    "every modality needs at least two samples in every run; runs that lack a "
                    "modality are not supported"
                )
            starts[m], steps[m] = t[0], np.min(np.diff(t))
            slots[m] = int(round((t[-1] - t[0]) / steps[m])) + 1
        elapsed = times - starts[modality_index]
        column = np.rint(elapsed / steps[modality_index]).astype(int)
        if np.any(np.abs(elapsed - column * steps[modality_index]) > GRID_TOLERANCE * steps.min()):
            raise ValueError("each modality's samples must lie on a regular grid within a run")
        dt0, R = _common_step(steps)
        if np.any(R.max() % R):
            # Alias sets are exact only when every transform length divides the others.
            raise ValueError(
                "the slowest sampling interval must be a whole multiple of every other interval"
            )
        # Resolve the GP even when all observations are slow. At half a
        # Matérn-3/2 length scale less than 1% of its power lies above Nyquist.
        # The grid must stay fixed during optimization, even for a learned length.
        prior = problem.length_scale_prior
        length = problem.length_scale if prior is None else prior.lower
        if minimum_length is not None:
            length = minimum_length
        self.refinement = max(1, int(np.ceil(2 * dt0 / length - GRID_TOLERANCE)))
        if self.refinement > 1:
            # Keep boundary protection local. A fixed fractional taper correlates
            # adjacent bins even as the record grows.
            edge = np.ceil(2 * length / dt0)
            taper = min(taper, 2 * edge / np.max(slots * R))
            dt0 /= self.refinement
            R = R * self.refinement
        multiple = lcm(*[int(v) for v in R])
        N = int(np.ceil(np.max(slots * R) / multiple)) * multiple
        n = N // R
        # Starts are kept relative to the run's first sample. The latent's own coefficient is
        # taken over a window that begins there, so absolute starts would tie the likelihood
        # to the clock's origin and decorrelate data from latent as timestamps grow.
        self.origin = float(starts.min())
        starts = starts - self.origin
        self.starts, self.steps, self.dt0, self.R, self.N, self.n = starts, steps, dt0, R, N, n
        self.nf = n // 2 + 1
        self.nf_max = int(self.nf.max())
        rows = len(keys)
        row = np.searchsorted(keys, key_index)
        longest = int(n.max())
        y, g = np.zeros((rows, longest)), np.zeros((rows, longest))
        seen = np.zeros((rows, longest), bool)
        y[row, column] = values
        seen[row, column] = True
        for i in range(rows):
            m = self.key_modality[i]
            g[i, : slots[m]] = tukey(taper, int(slots[m]))
        self.missing = int(
            sum((~seen[i, : slots[self.key_modality[i]]]).sum() for i in range(rows))
        )
        g = g * seen
        self.g = g
        # Series sharing a modality and a window (hence a mask) form one block.
        lookup, block = {}, np.empty(rows, int)
        for i in range(rows):
            block[i] = lookup.setdefault((int(self.key_modality[i]), g[i].tobytes()), len(lookup))
        self.block = block
        B = self.B = len(lookup)
        self.block_modality = np.array([m for m, _ in lookup])
        self.members = [np.flatnonzero(block == b) for b in range(B)]
        J = np.zeros((rows, self.nf_max), complex)
        window = np.zeros((rows, self.nf_max), complex)
        for i in range(rows):
            m = self.key_modality[i]
            J[i, : self.nf[m]] = np.fft.rfft((g[i] * y[i])[: n[m]]) / np.sqrt(n[m])
            window[i, : self.nf[m]] = np.fft.rfft(g[i, : n[m]]) / np.sqrt(n[m])
        self.J, self.window = J, window
        # Window correlations on the fine grid, between blocks and with the latent window.
        L = 2 * N
        fine = np.zeros((B, N))
        for b in range(B):
            m = self.block_modality[b]
            fine[b, :: R[m]] = g[self.members[b][0], : n[m]]
        transformed = np.fft.fft(fine, n=L, axis=1)
        # On the refined grid project onto latent coefficients with the same
        # taper in seconds. Keep the original rectangular projection otherwise.
        latent = tukey(taper, N) if self.refinement > 1 else np.ones(N)
        latent_fft = np.fft.fft(latent, n=L)
        nb = n[self.block_modality].astype(float)
        self._transformed, self._r = transformed, None
        own = np.real(np.fft.ifft(np.abs(transformed) ** 2, axis=1)) / nb[:, None]
        self.r_latent = np.real(
            np.fft.ifft(transformed * np.conj(latent_fft)[None, :], axis=1)
        ) / np.sqrt(nb[:, None] * N)
        self.r_latent_own = np.real(np.fft.ifft(latent_fft * np.conj(latent_fft))) / N
        tau = np.arange(L)
        self.tau = np.where(tau < N, tau, tau - L).astype(float)
        self.r_own, self.tau_own = [], []
        for b in range(B):
            m = self.block_modality[b]
            t = np.arange(2 * n[m])
            t = np.where(t < n[m], t, t - 2 * n[m])
            self.tau_own.append(t.astype(float))
            self.r_own.append(own[b, (t * R[m]) % L])
        self.count = int(sum(n[self.key_modality]))
        self._alias_sets()
        pieces = {}
        for i in range(rows):
            pieces.setdefault((int(self.key_group[i]), int(block[i])), []).append(i)
        self.one_block_per_group = len(pieces) == len(set(self.key_group))
        classes = {}
        for (group, b), index in pieces.items():
            classes.setdefault((b, len(index)), []).append((group, index))
        self.classes = [
            (b, np.array([q for q, _ in items]), np.array([index for _, index in items]))
            for (b, _), items in sorted(classes.items())
        ]

    @property
    def r(self):
        """Window correlations between every pair of blocks, at every fine-grid separation.

        Only the full expected periodogram needs them. They take the square of the
        number of blocks times twice the run's fine-grid length, so they are built
        when first asked for.
        """
        if self._r is None:
            t = self._transformed
            nb = self.n[self.block_modality].astype(float)
            self._r = np.real(
                np.fft.ifft(t[:, None, :] * np.conj(t[None, :, :]), axis=2)
            ) / np.sqrt(nb[:, None, None] * nb[None, :, None])
        return self._r

    def _alias_sets(self):
        B, N = self.B, self.N
        nb = self.n[self.block_modality]
        shortest = int(nb.min())
        sets = {}
        self.element_weight = []
        for b in range(B):
            weight = np.ones(nb[b] // 2 + 1)
            for j in range(nb[b] // 2 + 1):
                residue = j % shortest
                c = min(residue, shortest - residue) if residue else 0
                sign = 1 if residue == c else -1
                real = j == 0 or (nb[b] % 2 == 0 and j == nb[b] // 2)
                if real:
                    weight[j] = 0.5
                # Keying on ``real`` splits an edge set into a real and a complex subset.
                sets.setdefault((c, real), []).append((b, j, sign))
            self.element_weight.append(weight)
        order = sorted(sets)
        S, E = len(order), max(len(v) for v in sets.values())
        blk, idx = np.zeros((S, E), int), np.zeros((S, E), int)
        sgn, present = np.ones((S, E), int), np.zeros((S, E), bool)
        weight = np.ones(S)
        for s, key in enumerate(order):
            weight[s] = 0.5 if key[1] else 1.0
            for e, (b, j, sign) in enumerate(sets[key]):
                blk[s, e], idx[s, e], sgn[s, e], present[s, e] = b, j, sign, True
        kappa = sgn * idx
        length = nb[blk]
        slower = length[:, :, None] <= length[:, None, :]
        fast_index = np.where(slower, kappa[:, None, :], kappa[:, :, None])
        slow_length = np.where(slower, length[:, :, None], length[:, None, :])
        related = (kappa[:, :, None] - kappa[:, None, :]) % slow_length == 0
        self.set_blk, self.set_idx, self.set_sgn = blk, idx, sgn
        self.set_present, self.set_weight = present, weight
        self.set_k = fast_index % N
        self.set_mask = related & present[:, :, None] & present[:, None, :]
        self.S, self.E = S, E
        # Fine-grid frequencies that each set's coefficients alias onto.
        aliases = N // shortest
        c = np.array([int(kappa[s][present[s]][0] % shortest) for s in range(S)])
        self.set_fine = (c[:, None] + shortest * np.arange(aliases)[None, :]) % N
        self.set_member = present[:, :, None] & (
            (self.set_fine[:, None, :] - kappa[:, :, None]) % length[:, :, None] == 0
        )

    def same_structure(self, other):
        return (
            self.N == other.N
            and self.dt0 == other.dt0
            and np.array_equal(self.R, other.R)
            and np.array_equal(self.keys, other.keys)
            and np.array_equal(self.g, other.g)
            and np.array_equal(self.key_group, other.key_group)
            and np.allclose(self.steps, other.steps, rtol=GRID_TOLERANCE, atol=0)
            and np.all(np.abs(self.starts - other.starts) <= GRID_TOLERANCE * self.steps.min())
        )


class CoherentWhittle:
    """Negative log posterior density of a ``BayesianProblem`` in the frequency domain.

    Parameters are the problem's own, followed by the private-noise extras of
    ``noise``. ``objective`` takes them in unconstrained coordinates,
    ``objective_physical`` in physical ones.
    """

    def __init__(
        self,
        problem,
        noise="diag_ou",
        *,
        taper=0.2,
        coherent=True,
        latent="shared",
        spectrum="single",
    ):
        if noise not in NOISE:
            raise ValueError(f"noise must be one of {NOISE}")
        jax, _, _, _ = runtime()
        self.problem, self.noise, self.taper, self.coherent = problem, noise, taper, coherent
        self.K, self.M = problem.features, len(problem.modalities)
        self.G, self.nk, self.n = len(problem.groups), len(problem.keys), len(problem.names)
        self.rq = problem.response_quadrature
        self.spectrum = spectrum
        if spectrum not in ("single", "two_matern"):
            raise ValueError("spectrum must be 'single' or 'two_matern'")
        self.minimum_length = None
        if spectrum == "two_matern":
            if latent != "idiosyncratic":
                raise ValueError("two_matern requires idiosyncratic latents")
            if problem.length_scale_prior is not None:
                raise ValueError("two_matern needs a fixed length_scale to separate the two ranges")
            self.minimum_length = problem.length_scale / 2
            if self.rq is not None:
                for response in problem.responses.values():
                    lo, hi = response.support_envelope()
                    if np.sqrt(3.0) * (hi - lo) / self.minimum_length > 300:
                        raise ValueError("increase length_scale for stable two_matern quadrature")
        self.struct = self._runs(problem)
        self.latent = latent
        if latent not in ("shared", "idiosyncratic", "partial"):
            raise ValueError("latent must be 'shared', 'idiosyncratic' or 'partial'")
        people = {}
        self.owner = np.array([people.setdefault(s, len(people)) for s, _ in problem.groups])
        self.people = len(people)
        self.first = np.unique(self.owner, return_index=True)[1]
        if latent != "shared":
            if not coherent:
                raise ValueError("idiosyncratic latents require the coherent likelihood")
            if self.M < 2 or any(
                len(np.unique(st.key_group)) != self.people * self.M for st in self.struct.values()
            ):
                raise ValueError(
                    "idiosyncratic latents require all participants and at least two modalities in every run"
                )
            if latent == "partial" and self.people < 2:
                raise ValueError("joint latents require at least two participants")
        self.data = self._data(self.struct)
        runs = list(self.struct.values())
        self.ell_lo = np.log(np.max([run.steps for run in runs], axis=0))
        self.ell_hi = np.log(max(run.N * run.dt0 for run in runs) / 2) * np.ones(self.M)
        self.group_modality = np.array([problem.modalities.index(m) for _, m in problem.groups])
        sizes = {} if noise == "white" else {"tau2": self.G, "ell": self.M}
        if noise == "lowrank_ou":
            if not all(run.one_block_per_group for run in runs):
                raise ValueError(
                    "lowrank_ou needs one missing-sample pattern per participant and modality "
                    "within each run"
                )
            sizes.update(V=self.nk, private_ell=self.M)
        if latent == "partial":
            sizes["fraction"] = 1
        if spectrum == "two_matern":
            sizes["spectrum"] = 3
        self.slices, at = {}, 0
        for name, size in sizes.items():
            self.slices[name] = slice(at, at + size)
            at += size
        self.n_extra = at
        self.value_gradient = jax.jit(jax.value_and_grad(self.objective))
        self._hessian = None
        self._influence = None
        self._pinned = {}

    @property
    def missing(self):
        return sum(run.missing for run in self.struct.values())

    @staticmethod
    def _data(struct):
        _, jnp, _, _ = runtime()
        return {
            run: dict(J=jnp.asarray(d.J), window=jnp.asarray(d.window)) for run, d in struct.items()
        }

    def _runs(self, problem):
        return {
            run: Run(problem, run, self.taper, minimum_length=self.minimum_length)
            for run in problem.systems
        }

    def data_for(self, problem):
        """Coefficients of another dataset with this likelihood's structure."""
        struct = self._runs(problem)
        if problem.names != self.problem.names or struct.keys() != self.struct.keys():
            raise ValueError("data structure differs from the data the estimator was built with")
        for run, d in struct.items():
            if not self.struct[run].same_structure(d):
                raise ValueError(
                    "data structure differs from the data the estimator was built with"
                )
        return self._data(struct)

    # ---- private-noise extras ------------------------------------------------------------
    def start_extras(self):
        e = np.zeros(self.n_extra)
        if "tau2" in self.slices:
            e[self.slices["tau2"]] = TAU2_PRIOR[0]
        if "V" in self.slices:
            # Sign symmetry makes zero a stationary point.
            e[self.slices["V"]] = np.random.default_rng(0).normal(scale=0.2, size=self.nk)
        return e

    def extras(self, e):
        jax, jnp, _, _ = runtime()
        out = {}
        if "tau2" in self.slices:
            out["tau2"] = jnp.exp(e[self.slices["tau2"]])
        if "V" in self.slices:
            out["V"] = e[self.slices["V"]]
        for name in ("ell", "private_ell"):
            if name in self.slices:
                fraction = jax.nn.sigmoid(e[self.slices[name]])
                out[name] = jnp.exp(self.ell_lo + (self.ell_hi - self.ell_lo) * fraction)
        if "fraction" in self.slices:
            out["fraction"] = jax.nn.sigmoid(e[self.slices["fraction"]][0])
        if "spectrum" in self.slices:
            short, long, weight = jax.nn.sigmoid(e[self.slices["spectrum"]])
            center = self.problem.length_scale
            out["lengths"] = jnp.stack([center * 2 ** (short - 1), center * 4**long])
            out["variances"] = jnp.stack([1 - weight, weight])
        return out

    def extra_log_prior(self, e):
        _, jnp, _, _ = runtime()
        prior = 0.0
        if "fraction" in self.slices:
            prior = -0.5 * (e[self.slices["fraction"]][0] / 3.0) ** 2
        if "spectrum" in self.slices:
            prior -= 0.5 * jnp.sum((e[self.slices["spectrum"]] / 2.5) ** 2)
        if "tau2" not in self.slices:
            return prior
        prior = prior - 0.5 * jnp.sum(
            ((e[self.slices["tau2"]] - TAU2_PRIOR[0]) / TAU2_PRIOR[1]) ** 2
        )
        for name in ("ell", "private_ell"):
            if name in self.slices:
                prior -= 0.5 * jnp.sum((e[self.slices[name]] / LENGTH_SCALE_PRIOR_SD) ** 2)
        if "V" in self.slices:
            prior -= 0.5 * jnp.sum((e[self.slices["V"]] / self.problem.priors.loading_sd) ** 2)
        return prior

    # ---- signal second moments -----------------------------------------------------------
    def _cross(self, st, x):
        """Covariance between modalities' signals at every fine-grid separation, unit loadings."""
        _, jnp, _, _ = runtime()
        p = self.problem
        tau = jnp.asarray(st.tau * st.dt0)
        length = p.gp_length_scale(x)
        if self.rq is None:
            _, _, _, widths, lags = p.arrays(x)
            shift = lags - jnp.asarray(st.starts)
            delta = tau[None, None, :] - shift[:, None, None] + shift[None, :, None]
            return temporal_values(delta, widths[:, None, None], widths[None, :, None], length)
        nodes = [self.rq.nodes(x, m) for m in range(self.M)]
        return jnp.stack(
            [
                jnp.stack(
                    [
                        self.rq.pair(
                            tau + (st.starts[a] - st.starts[b]), nodes[a], nodes[b], length
                        )
                        for b in range(self.M)
                    ]
                )
                for a in range(self.M)
            ]
        )

    def expected_periodogram(self, st, x):
        """Expected signal cross-periodogram of the blocks at every fine-grid frequency."""
        _, jnp, _, _ = runtime()
        bm = st.block_modality
        c = self._cross(st, x)
        spectrum = jnp.fft.fft(c[bm][:, bm] * jnp.asarray(st.r), axis=2)
        return jnp.moveaxis(spectrum[:, :, 0 : 2 * st.N : 2], 2, 0)

    def _latent_moments(self, st, x, extras=None):
        # Mix the covariances before projecting onto the total latent drive.
        # Combining coherent gains would mix response amplitudes instead.
        if self.spectrum == "single":
            return self._component_moments(st, x, self.problem.gp_length_scale(x))
        if extras is None:
            extras = self.extras(self.start_extras())
        short, long = extras["lengths"]
        a, b = extras["variances"]
        first = self._component_moments(st, x, short)
        second = self._component_moments(st, x, long)
        return tuple(a * u + b * v for u, v in zip(first, second))

    def _component_moments(self, st, x, length):
        """Cross-moments of each block with the latent's own coefficient, and the latent's power."""
        _, jnp, _, _ = runtime()
        p = self.problem
        tau = jnp.asarray(st.tau * st.dt0)
        bm = st.block_modality
        if self.rq is None:
            _, _, _, widths, lags = p.arrays(x)
            shift = (lags - jnp.asarray(st.starts))[bm]
            with_latent = temporal_values(
                tau[None, :] - shift[:, None], widths[bm][:, None], jnp.zeros((1, 1)), length
            )
            own = temporal_values(tau, jnp.zeros(1), jnp.zeros(1), length)
        else:
            impulse = (jnp.zeros(1), jnp.ones(1))
            # ``pair`` sums over its left nodes at every separation and looks its right
            # ones up, so the response's many nodes go on the right; the covariance is
            # even, which is why the separation changes sign with the order.
            per = [
                self.rq.pair(-(tau + st.starts[m]), impulse, self.rq.nodes(x, m), length)
                for m in range(self.M)
            ]
            with_latent = jnp.stack([per[m] for m in bm])
            own = self.rq.pair(tau, impulse, impulse, length)
        cross = jnp.fft.fft(with_latent * jnp.asarray(st.r_latent), axis=1)[:, 0 : 2 * st.N : 2]
        power = jnp.real(jnp.fft.fft(own * jnp.asarray(st.r_latent_own))[0 : 2 * st.N : 2])
        return cross, power

    def _set_moments(self, st, x):
        """Signal second moments inside every alias set, unit loadings."""
        _, jnp, _, _ = runtime()
        if not self.coherent:
            full = self.expected_periodogram(st, x)
            return full[st.set_k, st.set_blk[:, :, None], st.set_blk[:, None, :]] * jnp.asarray(
                st.set_mask
            )
        gain = self._set_gain(st, x)
        return jnp.einsum("seq,sfq->sef", gain, jnp.conj(gain))

    def _set_gain(self, st, x, extras=None):
        """Each set's coherent signal moments are ``gain @ gain^H``: one column per alias."""
        _, jnp, _, _ = runtime()
        cross, power = self._latent_moments(st, x, extras)
        return (
            cross[st.set_blk[:, :, None], st.set_fine[:, None, :]]
            / jnp.sqrt(power[st.set_fine])[:, None, :]
            * jnp.asarray(st.set_member)
        )

    # ---- private noise -------------------------------------------------------------------
    def _block_noise(self, st, block, groups, extras, white):
        """Diagonal noise and optional private latent spectra on the block's own grid."""
        _, jnp, _, _ = runtime()
        m = int(st.block_modality[block])
        nf = int(st.nf[m])
        correlation = jnp.asarray(st.r_own[block])
        level = white[groups][:, None] * correlation[0] * jnp.ones((len(groups), nf))
        if self.noise == "white":
            return level, None
        separation = np.abs(st.tau_own[block]) * st.steps[m]
        decay = jnp.exp(-separation / extras["ell"][m])
        spectrum = jnp.real(jnp.fft.fft(decay * correlation)[0 : 2 * nf : 2])
        noise = level + extras["tau2"][groups][:, None] * spectrum[None, :]
        if "V" not in extras:
            return noise, None
        distance = np.sqrt(3.0) * separation / extras["private_ell"][m]
        matern = (1 + distance) * jnp.exp(-distance)
        return noise, jnp.real(jnp.fft.fft(matern * correlation)[0 : 2 * nf : 2])

    def _block_terms(self, st, block, groups, index, extras, white, loadings, residual, xp):
        """Apply the rank-one correction before dividing by the diagonal noise."""
        noise, spectrum = self._block_noise(st, block, groups, extras, white)
        noise = xp.asarray(noise)
        w, r = loadings[index], residual[index][:, :, : noise.shape[1]]
        power = xp.sum(xp.abs(r) ** 2, axis=1)
        gram = xp.einsum("pfk,pfl->pkl", w, w)
        projected = xp.einsum("pfk,pfj->pjk", w, r)
        gram = gram[:, None]
        update = None
        if spectrum is not None:
            # (N I + s v v.T)^-1 = (I - a v v.T) / N, with a = s / (N + s v.T v).
            v = xp.asarray(extras["V"])[st.keys[index]]
            ratio = xp.asarray(spectrum) / noise
            update = ratio * xp.sum(v**2, axis=1)[:, None]
            a = ratio / (1 + update)
            wv = xp.einsum("pfk,pf->pk", w, v)
            vr = xp.einsum("pf,pfj->pj", v, r)
            outer = wv[:, :, None] * wv[:, None, :]
            gram = gram - a[:, :, None, None] * outer[:, None]
            projected = projected - (a * vr)[:, :, None] * wv[:, None, :]
            power = power - a * xp.real(xp.conj(vr) * vr)
        return noise, gram, projected, power, update

    # ---- likelihood ----------------------------------------------------------------------
    def _run_nll(self, x, e, run, data, weights=None):
        _, jnp, _, _ = runtime()
        p, st, K = self.problem, self.struct[run], self.K
        loadings, offsets, white = p.arrays(x)[:3]
        loadings = loadings.reshape(self.nk, K)[st.keys]
        extras = self.extras(e)
        residual = data["J"] - offsets[st.keys][:, None] * data["window"]
        shared = self.latent == "shared"
        shape = (st.B, st.nf_max) if shared else (self.people, st.B, st.nf_max)
        precision = jnp.zeros((*shape, K, K))
        score = jnp.zeros((*shape, K), complex)
        total = 0.0
        for block, groups, index in st.classes:
            nf = int(st.nf[st.block_modality[block]])
            noise, gram, projected, power, update = self._block_terms(
                st, block, groups, index, extras, white, loadings, residual, jnp
            )
            if shared and weights is not None:
                # Weight conditional densities before integrating out the common latent.
                gram = gram * weights[groups, None, None, None]
                projected = projected * weights[groups, None, None]
            gram = gram / noise[:, :, None, None]
            projected = projected / noise[:, :, None]
            if shared:
                precision = precision.at[block, :nf].add(gram.sum(0))
                score = score.at[block, :nf].add(projected.sum(0))
            else:
                owner = self.owner[groups]
                precision = precision.at[owner, block, :nf].add(gram)
                score = score.at[owner, block, :nf].add(projected)
            logdet = index.shape[1] * jnp.log(noise)
            if update is not None:
                logdet = logdet + jnp.log1p(update)
            per_frequency = logdet + power / noise
            if weights is not None:
                per_frequency = per_frequency * weights[groups, None]
            total = total + jnp.sum(jnp.asarray(st.element_weight[block]) * per_frequency.sum(0))
        if not shared:
            correction = self._participant_terms(st, x, extras, precision, score, weights)
            return total + correction + 0.5 * st.count * np.log(2 * np.pi)
        E = st.E
        present = jnp.asarray(st.set_present)
        D = precision[st.set_blk, st.set_idx] * present[:, :, None, None]
        U = score[st.set_blk, st.set_idx]
        U = jnp.where(jnp.asarray(st.set_sgn)[:, :, None] < 0, jnp.conj(U), U)
        U = U * present[:, :, None]
        if self.coherent:
            logdet, quadratic = self._coherent_terms(st, x, D, U)
            return (
                total
                + jnp.sum(jnp.asarray(st.set_weight) * (logdet + quadratic))
                + 0.5 * st.count * np.log(2 * np.pi)
            )
        U = U.reshape(st.S, E * K)
        moments = self._set_moments(st, x)
        system = jnp.eye(E * K)[None] + jnp.einsum("jbc,jckl->jbkcl", moments, D).reshape(
            st.S, E * K, E * K
        )
        loaded = jnp.einsum("jbc,jck->jbk", moments, U.reshape(st.S, E, K)).reshape(st.S, E * K)
        solution = jnp.linalg.solve(system, loaded[:, :, None])[:, :, 0]
        quadratic = -jnp.real(jnp.sum(jnp.conj(U) * solution, axis=1))
        logdet = jnp.linalg.slogdet(system)[1]
        return (
            total
            + jnp.sum(jnp.asarray(st.set_weight) * (logdet + quadratic))
            + 0.5 * st.count * np.log(2 * np.pi)
        )

    def _participant_terms(self, st, x, extras, precision, score, weights):
        """Eliminate each individual drive before the shared drive, one alias set at a time.

        With noise-weighted Gram matrix A and projection b, conditioning on
        the shared drive replaces (A, b) by (I + q A)^-1 (A, b). Weight these
        conditional contributions before integrating out the shared drive.
        """
        _, jnp, _, _ = runtime()
        gain = self._set_gain(st, x, extras)
        D = precision[:, st.set_blk, st.set_idx]
        U = score[:, st.set_blk, st.set_idx]
        U = jnp.where(st.set_sgn[None, :, :, None] < 0, jnp.conj(U), U)
        q = extras.get("fraction", 1.0)
        w = jnp.ones(self.people) if weights is None else weights[self.first]
        fast = np.flatnonzero(st.R[st.block_modality] == 1)
        if self.K <= 2 and st.B == 2 and len(fast):
            # One slow observation adds a rank-one update to independent fast aliases.
            terms = self._two_clock_terms(st, fast[0], gain, D, U, q, w)
        else:
            size = gain.shape[2] * self.K
            A = jnp.einsum("seq,psekl,ser->psqkrl", jnp.conj(gain), D, gain)
            A = A.reshape(self.people, st.S, size, size)
            b = jnp.einsum("seq,psek->psqk", jnp.conj(gain), U).reshape(self.people, st.S, size, 1)
            factor = jnp.linalg.cholesky(jnp.eye(size) + q * A)
            z = self._whiten(factor, b)
            terms = w @ self._cost(factor, z, q)
            if self.latent == "partial":
                # (I + q A)^-1 A = A - q A (I + q A)^-1 A.
                V = self._whiten(factor, A)
                adjoint = jnp.conj(V.swapaxes(-1, -2))
                common = jnp.einsum("p,psij->sij", w, A - q * (adjoint @ V))
                rhs = jnp.einsum("p,psij->sij", w, b - q * (adjoint @ z))
                terms += self._common_terms(common, rhs, q)
        return terms @ jnp.asarray(st.set_weight)

    @staticmethod
    def _whiten(factor, rhs):
        jax, _, _, _ = runtime()
        return jax.scipy.linalg.solve_triangular(factor, rhs, lower=True)

    @staticmethod
    def _cost(factor, z, scale):
        _, jnp, _, _ = runtime()
        diag = jnp.real(jnp.diagonal(factor, axis1=-2, axis2=-1))
        return 2 * jnp.log(diag).sum(-1) - scale * jnp.sum(jnp.abs(z) ** 2, axis=(-2, -1))

    def _common_terms(self, precision, rhs, q):
        _, jnp, _, _ = runtime()
        L = jnp.linalg.cholesky(jnp.eye(precision.shape[-1]) + (1 - q) * precision)
        return self._cost(L, self._whiten(L, rhs), 1 - q)

    def _two_clock_terms(self, st, fast, gain, D, U, q, weights):
        """Fast alias blocks plus one slow observation with rank at most K.

        Invert I + q D_fast separately at each alias. The remaining update
        lives on the K factors at the slow clock. Only the resulting shared
        system couples all aliases in a dense solve.
        """
        _, jnp, _, _ = runtime()
        match = st.set_member & (st.set_blk == fast)[:, :, None]
        rows = np.arange(st.S)[:, None]
        idx = match.argmax(1)
        a = gain[rows, idx, np.arange(idx.shape[1])] * match.any(1)
        slow = (st.set_blk != fast) & st.set_present
        j = slow.argmax(1)
        h = gain[np.arange(st.S), j] * slow.any(1)[:, None]
        if self.K == 2:
            df = D[:, rows, idx] * jnp.abs(a)[..., None, None] ** 2
            ds = D[:, np.arange(st.S), j]
            b = (
                U[:, rows, idx] * a.conj()[..., None]
                + U[:, np.arange(st.S), j, None] * h.conj()[..., None]
            )

            # Adjugate and log determinant of each positive-determinant
            # 2 x 2 system, without dispatching thousands of small solves.
            def inverse(mat):
                x, y = mat[..., 0, 0], mat[..., 0, 1]
                z, w = mat[..., 1, 0], mat[..., 1, 1]
                det = x * w - y * z
                adj = jnp.stack([w, -y, -z, x], -1).reshape(mat.shape)
                return adj / det[..., None, None], jnp.log(det)

            T, ld = inverse(jnp.eye(2) + q * df)
            S = jnp.einsum("sq,psqij->psij", jnp.abs(h) ** 2, T)
            correction, update = inverse(jnp.eye(2) + q * (S @ ds))
            M = ds @ correction
            v = h.conj()[..., None, None] * T
            u = T @ b[..., None]
            slow = (h[..., None, None] * u).sum(2)
            z = (u - q * (v @ (M @ slow)[:, :, None]))[..., 0]
            terms = weights @ (ld.sum(-1) + update - q * (b.conj() * z).sum((-1, -2)).real)
            if self.latent == "partial":
                size = 2 * a.shape[-1]
                diag = jnp.einsum("p,psqij->sqij", weights, df @ T)
                common = jnp.einsum(
                    "psqik,psrjk->sqirj",
                    (v @ M[:, :, None]) * weights[:, None, None, None, None],
                    v.conj(),
                )
                common += diag[:, :, :, None, :] * jnp.eye(a.shape[-1])[None, :, None, :, None]
                rhs = jnp.einsum("p,psqi->sqi", weights, z)
                terms += self._common_terms(
                    common.reshape(st.S, size, size), rhs.reshape(st.S, size, 1), q
                )
            return terms
        D, U = D[..., 0, 0], U[..., 0]
        d = D[:, rows, idx] * jnp.abs(a) ** 2
        b = U[:, rows, idx] * jnp.conj(a) + U[:, np.arange(st.S), j, None] * jnp.conj(h)
        slow_precision = D[:, np.arange(st.S), j]
        t = 1 / (1 + q * d)
        v = t * jnp.conj(h)
        ratio = q * slow_precision * (t * jnp.abs(h) ** 2).sum(-1)
        r = slow_precision / (1 + ratio)
        z = t * b - q * r[..., None] * v * (v.conj() * b).sum(-1, keepdims=True)
        ld = jnp.log1p(q * d).sum(-1) + jnp.log1p(ratio)
        terms = weights @ (ld - q * (b.conj() * z).sum(-1).real)
        if self.latent == "partial":
            diag = jnp.einsum("p,psq->sq", weights, d * t)
            common = jnp.einsum("p,ps,psq,psr->sqr", weights, r, v, v.conj())
            common += diag[..., None] * jnp.eye(a.shape[-1])
            rhs = jnp.einsum("p,psq->sq", weights, z)
            terms += self._common_terms(common, rhs[..., None], q)
        return terms

    # ---- latent reconstruction ------------------------------------------------------------
    def _latent_systems(self, v, data, run, select=None, *, separate=False, responses=None):
        """Noise-weighted latent systems, merged at conjugate edge sets."""
        _, jnp, _, _ = runtime()
        p, st, K = self.problem, self.struct[run], self.K
        x, e = jnp.asarray(v[: self.n]), jnp.asarray(v[self.n :])
        loadings, offsets, white = p.arrays(x)[:3]
        loadings = np.asarray(loadings).reshape(self.nk, K)[st.keys]
        offsets = np.asarray(offsets)
        extras = self.extras(e)
        residual = np.asarray(data["J"]) - offsets[st.keys][:, None] * np.asarray(data["window"])
        shape = (st.B, st.nf_max) if not separate else (self.people, st.B, st.nf_max)
        precision = np.zeros((*shape, K, K))
        score = np.zeros((*shape, K), complex)
        for block, groups, index in st.classes:
            keep = np.ones(len(groups), bool) if select is None else np.asarray(select)[groups]
            if not keep.any():
                continue
            nf = int(st.nf[st.block_modality[block]])
            noise, gram, projected, _, _ = self._block_terms(
                st, block, groups[keep], index[keep], extras, white, loadings, residual, np
            )
            if separate:
                person = self.owner[groups[keep]]
                precision[person, block, :nf] = gram / noise[:, :, None, None]
                score[person, block, :nf] = projected / noise[:, :, None]
            else:
                precision[block, :nf] += (gram / noise[:, :, None, None]).sum(0)
                score[block, :nf] += (projected / noise[:, :, None]).sum(0)
        cross, power = (np.asarray(a) for a in self._latent_moments(st, x, extras))
        if responses is not None:
            # Individual responses change the observation transfer, not latent power.
            cross = np.stack(
                [np.asarray(self._latent_moments(st, row, extras)[0]) for row in responses]
            )
        # A real and a complex subset of an edge set alias onto the same fine frequencies:
        # the latent there is conditioned on both together.
        merged = {}
        for j in range(st.S):
            merged.setdefault(tuple(st.set_fine[j]), []).append(j)
        for fine, members in merged.items():
            fine = np.array(fine)
            _, first = np.unique(fine, return_index=True)
            columns = np.sort(first)
            fine = fine[columns]
            rows = [(j, i) for j in members for i in np.flatnonzero(st.set_present[j])]
            blk = np.array([st.set_blk[j, i] for j, i in rows])
            idx = np.array([st.set_idx[j, i] for j, i in rows])
            sgn = np.array([st.set_sgn[j, i] for j, i in rows])
            member = np.array([st.set_member[j, i][columns] for j, i in rows])
            level = np.sqrt(np.maximum(power[fine], 0.0))
            safe = np.where(level > 0, level, 1.0)
            gain = cross[..., blk[:, None], fine[None, :]] / safe[None, :] * member * (level > 0)
            D = precision[..., blk, idx, :, :]
            U = score[..., blk, idx, :]
            U = np.where(sgn[:, None] < 0, np.conj(U), U)
            size = len(fine) * K
            shape = D.shape[:-3]
            A = np.einsum("...eq,...ekl,...er->...qkrl", np.conj(gain), D, gain).reshape(
                *shape, size, size
            )
            b = np.einsum("...eq,...ek->...qk", np.conj(gain), U).reshape(*shape, size)
            yield fine, power[fine], A, b, blk, idx, gain

    @staticmethod
    def _real_spectrum(Z, solved):
        mirror = (-np.arange(len(Z))) % len(Z)
        shape = (-1,) + (1,) * (Z.ndim - 1)
        both = (solved & solved[mirror]).reshape(shape)
        return np.where(
            both, 0.5 * (Z + Z[mirror].conj()), np.where(solved.reshape(shape), Z, Z[mirror].conj())
        )

    def drive_posterior(self, v, run, q, *, resolution=None, responses=None):
        """Conditional mean drives, component second moments and filtered means.

        T is the conditional covariance of an individual standard drive given
        the shared drive. Integrate over the latter to get marginal individual
        power, including uncertainty propagated through (I - T). For
        independent drives, optionally save the rows of I - T mapping
        standardized aliases into each base-frequency posterior mean.
        """
        st = self.struct[run]
        n, K, N = self.people, self.K, st.N
        Z = np.zeros((N, n + 1, K), complex)
        moments = np.zeros((N, 2, K, K))
        solved = np.zeros(N, bool)
        filtered = np.zeros((st.B, st.nf_max, n, K), complex)
        for fine, power, A, b, blk, idx, gain in self._latent_systems(
            v, self.data[run], run, separate=True, responses=responses
        ):
            eye = np.eye(A.shape[-1])
            T = np.linalg.inv(eye + q * A)
            z = (T @ b[..., None])[..., 0]
            shared = (1 - q) * np.linalg.inv(eye + (1 - q) * (T @ A).sum(0))
            mean = shared @ z.sum(0)
            other = eye - T
            if resolution is not None and 0 < fine[0] < min(st.n) / 2:
                resolution[fine[0]] = other[:, :K].reshape(n, K, len(fine), K)
            own = q * z - other @ mean
            cov = q * T + other @ shared @ other.conj().swapaxes(-1, -2)
            co = shared + np.outer(mean, mean.conj())
            ind = (cov + own[:, :, None] * own[:, None, :].conj()).mean(0)
            for j, m in enumerate((co, ind)):
                blocks = m.reshape(len(fine), K, len(fine), K)
                moments[fine, j] = power[:, None, None] * np.einsum("qiqj->qij", blocks).real
            drives = np.vstack([mean, own]).reshape(n + 1, len(fine), K)
            Z[fine] = np.sqrt(power)[:, None, None] * drives.swapaxes(0, 1)
            filtered[blk, idx] = np.einsum("...eq,...qk->e...k", gain, drives[:1] + drives[1:])
            solved[fine] = True
        return self._real_spectrum(Z, solved), self._real_spectrum(moments, solved), filtered

    def latent_coefficients(self, v, data, run, select=None, shrink=True):
        """Posterior of the latent's Fourier coefficients on a run's fine grid.

        The likelihood integrates the latent out; this is the conditional mean it
        integrates over, at physical parameters ``v``. Each series' signal
        coefficient is modelled as its loading times a gain times the latent's own
        finite-record coefficient (the coherent approximation), so within an alias
        set the latent coefficients have precision ``I + G^H D G`` and the mean
        solves it against ``G^H U``, with ``D`` and ``U`` the noise-weighted Gram
        matrix and projection of the loadings that the likelihood also forms.

        ``select`` is a boolean per participant-modality group: only those series
        are conditioned on. ``shrink=False`` drops the prior (the ``I``), which is
        the noise-weighted projection of the data alone; coefficients the selected
        data do not determine are then left at zero and reported.

        Returns the coefficients (``N`` by ``K``, of the latent sampled at the
        fine grid, transform divided by ``sqrt(N)``), their posterior variances,
        and a boolean per fine frequency that is False where ``shrink=False`` met a
        coefficient the data do not determine.
        """
        K, st = self.K, self.struct[run]
        N = st.N
        Z, variance = np.zeros((N, K), complex), np.zeros((N, K))
        solved, determined = np.zeros(N, bool), np.ones(N, bool)
        for fine, power, A, b, _, _, _ in self._latent_systems(v, data, run, select):
            Q = len(fine)
            level = np.sqrt(np.maximum(power, 0.0))
            if shrink:
                covariance = np.linalg.inv(np.eye(Q * K) + A)
                mean = covariance @ b
            else:
                values, vectors = np.linalg.eigh(A)
                usable = values > 1e-9 * max(values.max(), 1e-300)
                inverse = np.where(usable, 1.0 / np.where(usable, values, 1.0), 0.0)
                covariance = (vectors * inverse) @ np.conj(vectors.T)
                mean = covariance @ b
                determined[fine] = usable.all()
            Z[fine] = level[:, None] * mean.reshape(Q, K)
            variance[fine] = power[:, None] * np.real(np.diag(covariance)).reshape(Q, K)
            solved[fine] = True
        # The latent is real: a coefficient and its mirror are conjugates. Alias sets cover a
        # frequency or its mirror (both at an edge set, where the two estimates are averaged).
        mirror = (-np.arange(N)) % N
        both = solved & solved[mirror]
        only_mirror = ~solved & solved[mirror]
        Z = self._real_spectrum(Z, solved)
        variance = np.where(
            both[:, None],
            0.5 * (variance + variance[mirror]),
            np.where(only_mirror[:, None], variance[mirror], variance),
        )
        determined = determined & determined[mirror]
        return Z, variance, determined

    def _coherent_terms(self, st, x, D, U):
        """Log determinant and quadratic form of every set, in the latent's coordinates.

        With signal moments ``G G^H`` and ``F = G (x) I``, a set's system is
        ``I + F F^H D``. Its determinant is that of ``I + F^H D F`` and its quadratic
        form is ``-b^H (I + F^H D F)^{-1} b`` with ``b = F^H U``. That matrix is
        Hermitian positive definite and has one row per alias and factor, not one per
        block and factor, so one Cholesky factor gives both terms.
        """
        jax, jnp, _, _ = runtime()
        gain = self._set_gain(st, x)
        size = gain.shape[2] * self.K
        inner = jnp.einsum("seq,sekl,ser->sqkrl", jnp.conj(gain), D, gain)
        system = jnp.eye(size)[None] + inner.reshape(st.S, size, size)
        b = jnp.einsum("seq,sek->sqk", jnp.conj(gain), U).reshape(st.S, size)
        factor = jnp.linalg.cholesky(system)
        z = jax.scipy.linalg.solve_triangular(factor, b[:, :, None], lower=True)[:, :, 0]
        logdet = 2 * jnp.sum(jnp.log(jnp.real(jnp.diagonal(factor, axis1=1, axis2=2))), axis=1)
        return logdet, -jnp.sum(jnp.abs(z) ** 2, axis=1)

    def nll_physical(self, x, e, data):
        return sum(self._run_nll(x, e, run, data[run]) for run in self.struct)

    def objective_physical(self, v, data):
        x, e = v[: self.n], v[self.n :]
        return self.nll_physical(x, e, data) - self.problem.log_prior(x) - self.extra_log_prior(e)

    def objective(self, u, data):
        _, jnp, _, _ = runtime()
        x = self.problem.from_unconstrained(u[: self.n])[0]
        return self.objective_physical(jnp.concatenate([x, u[self.n :]]), data)

    def pinned_value_gradient(self, indices):
        """Value and gradient with the problem parameters ``indices`` held at given values."""
        jax, jnp, _, _ = runtime()
        key = tuple(int(i) for i in indices)
        if key not in self._pinned:
            index = np.array(key)

            def objective(u, values, data):
                x = self.problem.from_unconstrained(u[: self.n])[0].at[index].set(values)
                return self.objective_physical(jnp.concatenate([x, u[self.n :]]), data)

            self._pinned[key] = jax.jit(jax.value_and_grad(objective))
        return self._pinned[key]

    def pinned_batch_value_gradient(self, indices):
        """``pinned_value_gradient`` for a stack of points, each with its own pinned values."""
        jax, jnp, _, _ = runtime()
        key = ("batch", *(int(i) for i in indices))
        if key not in self._pinned:
            index = np.array(key[1:])

            def objective(u, values, data):
                x = self.problem.from_unconstrained(u[: self.n])[0].at[index].set(values)
                return self.objective_physical(jnp.concatenate([x, u[self.n :]]), data)

            batched = jax.vmap(jax.value_and_grad(objective), in_axes=(0, 0, None))
            self._pinned[key] = jax.jit(batched)
        return self._pinned[key]

    def _weighted_nll(self, x, data, weights):
        w = weights[self.owner]
        return sum(
            self._run_nll(x[: self.n], x[self.n :], run, data[run], w) for run in self.struct
        )

    def participant_influence(self, v, data, columns):
        """Change in each free response per unit of participant weight, with priors fixed."""
        jax, jnp, _, _ = runtime()
        if self._influence is None:
            scores = jax.grad(self._weighted_nll, argnums=2)

            def influence(x, data, directions):
                def score_at(y):
                    return scores(y, data, jnp.ones(self.people))

                def along(direction):
                    return -jax.jvp(score_at, (x,), (direction,))[1]

                return jax.vmap(along, in_axes=1, out_axes=1)(directions)

            self._influence = jax.jit(influence)
        return np.asarray(self._influence(v, data, columns))

    def hessian(self, v, data):
        """Hessian in physical coordinates, built a block of columns at a time.

        Differentiating the gradient along every coordinate at once keeps one copy of
        the gradient's intermediates per parameter: about 200 GB for 3,900 parameters
        on 27 participants. Blocks of ``HESSIAN_CHUNK`` columns bound that.
        """
        jax, jnp, _, _ = runtime()
        if self._hessian is None:
            gradient = jax.grad(self.objective_physical)

            def columns(v, data, directions):
                def along(direction):
                    return jax.jvp(lambda q: gradient(q, data), (v,), (direction,))[1]

                return jax.vmap(along)(directions)

            self._hessian = jax.jit(columns)
        v = jnp.asarray(v)
        n = len(v)
        size = min(n, HESSIAN_CHUNK)
        H = np.zeros((n, n))
        for start in range(0, n, size):
            stop = min(start + size, n)
            # Every block has the same shape, so the function is compiled once.
            directions = np.zeros((size, n))
            directions[np.arange(stop - start), np.arange(start, stop)] = 1.0
            block = np.asarray(self._hessian(v, data, jnp.asarray(directions)))
            H[start:stop] = block[: stop - start]
        return H

    def physical(self, u):
        _, jnp, _, _ = runtime()
        x = np.asarray(self.problem.from_unconstrained(jnp.asarray(u[: self.n]))[0])
        return np.concatenate([x, u[self.n :]])
