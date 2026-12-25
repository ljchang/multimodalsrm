"""Timing covariance of large fits, from Hessian-vector products alone.

The covariance needs a few columns of the inverse Hessian. The Hessian itself
has one row per loading: 24 GB at 55,000 parameters. Here preconditioned
conjugate gradients solve for the columns, and a Lanczos run looks for negative
curvature.
"""

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

PROBES = 16
SMALL_GROUP = 32  # groups with fewer loadings enter the preconditioner exactly
TOLERANCE = 1e-8
MAXITER = 5000


class Curvature:
    """The Hessian at ``v`` as an operator, with a preconditioner.

    Features of one person and modality share a noise level and a drive, so
    their loading blocks are close to one K by K matrix. Random signs over the
    features estimate it. The few remaining parameters (noise, responses, time
    scales) are far apart in scale and enter exactly.
    """

    def __init__(self, lik, v, d, *, held=(), rotations=None):
        self.lik, self.v, self.d, self.n = lik, np.asarray(v), d, len(v)
        self.held, self.rotations, self.scale = np.asarray(held, int), None, 1.0
        labels = np.array([lik.problem.groups.index(k[:2]) for k in lik.problem.keys])
        loadings = np.arange(lik.nk * lik.K).reshape(lik.nk, lik.K)
        self.blocks = []  # one array per block: features by coordinates
        covered = np.zeros(self.n, bool)
        vectors = [loadings, lik.nk * lik.K + np.arange(lik.nk)[:, None]]
        if "V" in lik.slices:
            vectors.append(np.arange(self.n)[lik.n :][lik.slices["V"]][:, None])
        for group in np.unique(labels):
            for index in vectors:
                rows = index[labels == group]
                if len(rows) >= SMALL_GROUP:
                    self.blocks.append(rows)
                    covered[rows] = True
        self.exact = np.flatnonzero(~covered)
        self._precondition()
        # The factor rotations leave the objective unchanged: give them curvature.
        self.rotations = rotations

    def product(self, x):
        """Hessian times the columns of ``x``."""
        x = np.array(x, float).reshape(self.n, -1)
        fixed = x[self.held].copy()
        x[self.held] = 0.0
        out = self.lik.hessian_products(self.v, self.d, x.T).T
        out[self.held] = self.scale * fixed
        if self.rotations is not None:
            out = out + self.scale * (self.rotations @ (self.rotations.T @ x))
        return out

    def _precondition(self):
        rng = np.random.default_rng(0)
        width = max((b.shape[1] for b in self.blocks), default=0)
        sums = [np.zeros((b.shape[1],) * 2) for b in self.blocks]
        for column in range(width):
            signs = np.zeros((self.n, PROBES))
            for b in self.blocks:
                if column < b.shape[1]:
                    signs[b[:, column]] = rng.choice([-1.0, 1.0], (len(b), PROBES))
            image = self.product(signs)
            for b, total in zip(self.blocks, sums):
                if column < b.shape[1]:
                    z = signs[b[:, column]]
                    total[:, column] = np.einsum("fcp,fp->c", image[b], z) / z.size
        self.factors = [_positive(a) for a in sums]
        diagonal = [np.repeat(a.diagonal(), len(b)) for a, b in zip(sums, self.blocks)]
        if diagonal:
            self.scale = float(np.median(np.abs(np.concatenate(diagonal))))
        units = np.zeros((self.n, len(self.exact)))
        units[self.exact, np.arange(len(self.exact))] = 1.0
        self.columns = self.product(units)
        self.corner = _positive(self.columns[self.exact])

    def _map(self, x, solve):
        """Apply ``solve(factor, block)`` to every block of the columns of ``x``."""
        out = np.empty_like(x)
        for b, factor in zip(self.blocks, self.factors):
            part = x[b].transpose(1, 0, 2)
            out[b] = (
                solve(factor, part.reshape(len(part), -1)).reshape(part.shape).transpose(1, 0, 2)
            )
        out[self.exact] = solve(self.corner, x[self.exact])
        return out

    def _precondition_solve(self, x):
        return self._map(x, lambda f, y: cho_solve((f, True), y))

    def lowest(self):
        """Lowest eigenvalue and vector of the preconditioned Hessian.

        The number of negative eigenvalues is the Hessian's own (Sylvester).
        """

        def matvec(y):
            x = self._map(y.reshape(-1, 1), lambda f, b: solve_triangular(f.T, b))
            return self._map(
                self.product(x), lambda f, b: solve_triangular(f, b, lower=True)
            ).ravel()

        operator = LinearOperator((self.n, self.n), matvec=matvec, dtype=float)
        start = np.random.default_rng(1).normal(size=self.n)
        try:
            values, vectors = eigsh(operator, k=1, which="SA", v0=start, tol=1e-3, maxiter=100)
        except ArpackNoConvergence as error:
            if not len(error.eigenvalues):
                return np.nan, None
            values, vectors = error.eigenvalues, error.eigenvectors
        vector = self._map(vectors[:, :1], lambda f, b: solve_triangular(f.T, b))
        return float(values[0]), vector[:, 0]

    def solve(self, indices):
        """Columns of the inverse Hessian. None where the curvature is not positive."""
        b = np.zeros((self.n, len(indices)))
        b[indices, np.arange(len(indices))] = 1.0
        x, r = np.zeros_like(b), b.copy()
        z = self._precondition_solve(r)
        p, rz = z.copy(), (r * z).sum(0)
        target = TOLERANCE * np.sqrt(rz)
        self.iterations = 0
        while np.any(np.sqrt(np.abs(rz)) > target):
            if self.iterations == MAXITER:
                return None
            self.iterations += 1
            q = self.product(p)
            curvature = (p * q).sum(0)
            active = np.sqrt(np.abs(rz)) > target
            if not np.all(curvature[active] > 0):
                return None
            step = np.where(active, rz / np.where(active, curvature, 1.0), 0.0)
            x += step * p
            r -= step * q
            z = self._precondition_solve(r)
            new = (r * z).sum(0)
            p = z + np.where(active, new / rz, 0.0) * p
            rz = np.where(active, new, rz)
        return x


def _positive(a):
    """Cholesky factor of the nearest matrix with safely positive curvature."""
    a = (a + a.T) * 0.5
    size = np.sqrt(np.abs(a.diagonal()))
    size = np.where(size > 0, size, 1.0)
    values, vectors = np.linalg.eigh(a / np.outer(size, size))
    values = np.maximum(np.abs(values), 1e-6 * np.abs(values).max(initial=1.0))
    return cholesky((vectors * values) @ vectors.T * np.outer(size, size), lower=True)


def equilibrated(H):
    """``H`` with a unit diagonal, and the scales: H = outer(size, size) * unit."""
    size = np.sqrt(np.abs(H.diagonal()))
    size = np.where(size > 0, size, 1.0)
    return H / size[:, None] / size, size
