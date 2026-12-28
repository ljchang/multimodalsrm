"""Exploit conditional independence to solve for GPAlign timing covariance."""

from functools import cached_property

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .bayesian._backend import compiled, runtime


class ParticipantHessian:
    """Colored Hessian columns and a small Schur complement.

    The individual objective is a sum over people plus parameter priors.
    Two different people's local parameters have zero cross derivative.
    Consequently one Hessian-vector product can probe a local coordinate in
    each person. Only the shared parameter columns need separate products.
    """

    def __init__(self, model):
        self.model = model
        lik = model.likelihood
        # Feature order is repeated for loadings, offsets and optional noise maps.
        groups = {key: i for i, key in enumerate(model.problem.groups)}
        person = lik.owner[[groups[k[:2]] for k in model.problem.keys]]
        owner = np.full(lik.n + lik.n_extra, -1)
        n = lik.nk * lik.K
        owner[:n] = np.repeat(person, lik.K)
        owner[n : n + lik.nk] = person
        owner[n + lik.nk : n + lik.nk + lik.G] = lik.owner
        extra = owner[lik.n :]
        if "tau2" in lik.slices:
            extra[lik.slices["tau2"]] = lik.owner
        if "V" in lik.slices:
            extra[lik.slices["V"]] = person
        for sl in getattr(lik, "parts", {}).values():
            extra[sl].reshape(lik.people, -1)[:] = np.arange(lik.people)[:, None]
        self.shared = np.flatnonzero(owner < 0)
        self.local = [np.flatnonzero(owner == i) for i in range(lik.people)]
        self.width = max(map(len, self.local))
        self.batch = min(8, self.width)

    @cached_property
    def _products(self):
        jax, _, _, _ = runtime()
        grad = jax.grad(self.model.likelihood.objective_physical)

        def columns(v, d, directions):
            def along(t):
                return jax.jvp(lambda z: grad(z, d), (v,), (t,))[1]

            return jax.vmap(along)(directions)

        return compiled(columns)

    def blocks(self, v, d, fixed=()):
        local = [np.empty((len(i), len(i))) for i in self.local]
        common = np.empty((len(self.shared), len(v)))
        for start in range(0, self.width, self.batch):
            directions = np.zeros((self.batch, len(v)))
            for j in self.local:
                take = j[start : start + self.batch]
                directions[np.arange(len(take)), take] = 1
            block = np.asarray(self._products(v, d, directions))
            for j, a in zip(self.local, local):
                stop = min(len(j), start + self.batch)
                if start < stop:
                    a[start:stop] = block[: stop - start, j]
        for start in range(0, len(common), self.batch):
            cols = self.shared[start : start + self.batch]
            directions = np.zeros((self.batch, len(v)))
            directions[np.arange(len(cols)), cols] = 1
            common[start : start + len(cols)] = np.asarray(self._products(v, d, directions))[
                : len(cols)
            ]
        held = [*self.model._held(v), *fixed]
        if len(held):
            row = np.searchsorted(self.shared, held)
            scale = abs(common[:, self.shared].diagonal()).mean()
            common[row], common[:, held] = 0.0, 0.0
            common[row, held] = scale
        q = self.model._rotations(v)
        if q is not None:
            scale = (sum(np.trace(a) for a in local) + np.trace(common[:, self.shared])) / len(v)
            for j, a in zip(self.local, local):
                a += scale * (q[j] @ q[j].T)
        return common, [(a + a.T) * 0.5 for a in local]

    def solve(self, v, d, rtol, fixed=()):
        common, local = self.blocks(v, d, fixed)
        # Scale to a unit diagonal: a nearly noiseless recording has 1e10 times
        # the curvature of the others, and would set the cutoff for them all.
        size = np.empty(len(v))
        size[self.shared] = common[:, self.shared].diagonal()
        for j, a in zip(self.local, local):
            size[j] = a.diagonal()
        if not np.all(size > 0):
            raise np.linalg.LinAlgError("negative curvature")
        size = np.sqrt(size)
        common = common / size[self.shared, None] / size
        local = [a / size[j, None] / size[j] for j, a in zip(self.local, local)]
        # As in the dense covariance, certify positive curvature before
        # solving the original, unshifted system. A failed certificate is
        # returned to the caller for the original eigensystem checks.
        bound = np.max(abs(common).sum(1))
        for j, a in zip(self.local, local):
            bound = max(bound, np.max(abs(a).sum(1) + abs(common[:, j]).sum(0)))
        shift = 2 * max(rtol, self.width**2 * np.finfo(float).eps) * bound
        idx = np.searchsorted(self.shared, list(self.model.free.values()))
        rhs = np.eye(len(self.shared))[:, idx]
        result = np.empty((len(v), len(idx)))
        solutions = []
        for margin in (shift, 0.0):
            schur = common[:, self.shared].copy()
            for j, a in zip(self.local, local):
                c = common[:, j].T
                work = a.copy(order="F")
                work[np.diag_indices(len(a))] -= margin
                z = cho_solve(cho_factor(work, lower=True, overwrite_a=True), c)
                schur -= c.T @ z
                if not margin:
                    solutions.append(z)
            schur[np.diag_indices(len(schur))] -= margin
            factor = cho_factor((schur + schur.T) * 0.5, lower=True)
        result[self.shared] = cho_solve(factor, rhs)
        for j, z in zip(self.local, solutions):
            result[j] = -z @ result[self.shared]
        return result / size[:, None] / size[list(self.model.free.values())]
