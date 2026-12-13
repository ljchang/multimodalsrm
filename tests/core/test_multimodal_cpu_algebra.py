"""Numerical and workspace contracts for feature-exact CPU coordinate updates."""

import numpy as np
import pytest
from scipy import sparse

from multimodalsrm import Gaussian, Identity, Response, TimeSeries, objective
from multimodalsrm.grouping import latent_groups


def quadratic_case(common_weights=False, features=3):
    rng = np.random.default_rng(923)
    subjects = ["a", "b", "c"]
    grids = {"r0": np.arange(7.0), "r1": np.arange(6.0)}
    loadings = {
        s: {m: rng.normal(size=(f, features)) for m, f in [("brain", 11), ("face", 2)]}
        for s in subjects
    }
    blocks = []
    for si, s in enumerate(subjects):
        for r, grid in grids.items():
            for m, w in loadings[s].items():
                if s == "b" and m == "face":
                    continue
                t = len(grid) + si
                h = np.zeros((t, len(grid)))
                for row in h:
                    ix = rng.choice(len(grid), 2, replace=False)
                    row[ix] = [0.35, 0.65]
                c = rng.uniform(0.1, 1.0, size=(t, 1 if common_weights else len(w)))
                c[rng.random(c.shape) < 0.2] = 0
                c = np.broadcast_to(c, (t, len(w))).copy()
                c[0] = 0
                x = rng.normal(size=c.shape)
                blocks.append(
                    objective.ObservationBlock(
                        s,
                        r,
                        m,
                        x,
                        c > 0,
                        np.linspace(0, grid[-1], t),
                        sparse.csr_matrix(h),
                        c,
                        c.any(axis=1),
                    )
                )
    affinity = {"a": {"b": 1.0}, "b": {"a": 1.0}, "c": {}}
    return dict(
        blocks=blocks,
        grids=grids,
        subjects=subjects,
        loadings=loadings,
        features=features,
        strength=0.2,
        ridge=0.13,
        temporal=0.07,
        affinity=affinity,
    )


def dense_latent_oracle(a):
    """QR/SVD least squares on explicit observations, independent of contractions."""
    groups = latent_groups(a["subjects"], a["pooling"], a["affinity"])
    indices = {s: i for i, group in enumerate(groups) for s in group}
    penalties = objective._penalty(
        a["grids"],
        a["subjects"],
        a["pooling"],
        a["strength"],
        a["ridge"],
        a["temporal"],
        a["affinity"],
        a.get("population_reference"),
    )
    out = {s: {} for s in a["subjects"]}
    for r, grid in a["grids"].items():
        size = len(grid) * a["features"]
        p = np.kron(penalties[r].toarray(), np.eye(a["features"]))
        design = [np.linalg.cholesky(p).T]
        target = [np.zeros(len(p))]
        if a.get("population_reference") is not None:
            q = np.ones(len(grid)) * (grid[1] - grid[0]) / (grid[-1] - grid[0])
            q[[0, -1]] *= 0.5
            rhs = np.tile(
                (
                    a["strength"]
                    * q[:, None]
                    * a["population_reference"][r]
                    / (len(groups) * len(a["grids"]))
                ).ravel(),
                len(groups),
            )
            target[0] = np.linalg.solve(design[0].T, rhs)
        for b in a["blocks"]:
            if b.run != r:
                continue
            local = np.kron(b.H.toarray(), a["loadings"][b.subject][b.modality])
            full = np.zeros((len(local), len(p)))
            offset = indices[b.subject] * size
            full[:, offset : offset + size] = local
            root = np.sqrt(b.coefficients.ravel())
            design.append(root[:, None] * full)
            target.append(root * b.values.ravel())
        design, target = np.vstack(design), np.concatenate(target)
        z = np.zeros(len(p))
        fixed = []
        for s, runs in a.get("fixed_latents", {}).items():
            if r in runs:
                ix = np.arange(indices[s] * size, (indices[s] + 1) * size)
                z[ix] = runs[r].ravel()
                fixed.extend(ix)
        free = np.setdiff1d(np.arange(len(p)), fixed)
        z[free] = np.linalg.lstsq(design[:, free], target - design @ z, rcond=None)[0]
        for s in out:
            out[s][r] = z[indices[s] * size : (indices[s] + 1) * size].reshape(-1, a["features"])
    return out


@pytest.mark.parametrize("pooling", ["shared", "population", "neighborhood", "components"])
@pytest.mark.parametrize("common_weights", [False, True])
def test_latent_update_matches_observation_space_least_squares(pooling, common_weights):
    """Catches dropped masks, component transposes, group offsets and run mixing."""
    a = quadratic_case(common_weights) | {"pooling": pooling}
    a["fixed_latents"] = {"a": {"r0": np.arange(21.0).reshape(7, 3) / 20}}
    if pooling == "population":
        a["population_reference"] = {r: np.ones((len(g), 3)) * 0.3 for r, g in a["grids"].items()}
    expected = dense_latent_oracle(a)
    actual, diagnostics = objective.solve_latents(**a)
    assert all(d["success"] for d in diagnostics)
    for s, runs in expected.items():
        for r, z in runs.items():
            np.testing.assert_allclose(actual[s][r], z, atol=3e-12, rtol=3e-12)


@pytest.mark.parametrize("pooling", ["shared", "population", "neighborhood", "components"])
@pytest.mark.parametrize(
    "case, shared, components, individual",
    [
        # Weighted operator products per run for (x, y). Two factors need
        # three products when contracting the row-specific loading Grams.
        ("complete", (1, 1), (1, 1), (1, 1)),
        ("missing", (2, 1), (2, 1), (2, 1)),
        ("mixed_rates", (1, 2), (1, 2), (1, 2)),
        ("two_runs", (1, 1), (1, 1), (1, 1)),
        ("individual_responses", (1, 2), (1, 2), (1, 2)),
        ("unequal_mass", (2, 1), (2, 1), (2, 1)),
        ("feature_mask", (3, 1), (4, 1), (4, 1)),
        # Five distinct gaps. Components pool four subjects and leave one alone.
        ("gaps", (3, 3), (4, 4), (5, 5)),
        ("gaps_repeated", (2, 2), (2, 2), (2, 2)),
        ("gaps_feature_masks", (3, 3), (4, 4), (9, 5)),
        ("gaps_two_runs", (3, 3), (4, 4), (5, 5)),
        ("gaps_mixed_rates", (3, 4), (4, 4), (5, 5)),
        ("gaps_omitted_times", (5, 3), (5, 4), (5, 5)),
        ("gaps_individual_responses", (3, 5), (4, 5), (5, 5)),
        ("gaps_fixed", (3, 3), (4, 4), (5, 5)),
    ],
)
def test_temporal_gram_reuse_matches_per_block_design(
    monkeypatch, pooling, case, shared, components, individual
):
    rng = np.random.default_rng(21)
    gaps = case.startswith("gaps")
    subjects = list("abcde" if gaps else "abc")
    responses = {
        "x": Response(Identity(), estimate=False),
        "y": Response(
            Gaussian(0.4), pooling="none", fixed={"lag": 0.0}, bounds={"width": (0.2, 0.6)}
        ),
    }
    weights = {"x": 1.0, "y": 2.0}
    runs = ["r", "s"] if case in ("two_runs", "gaps_two_runs", "gaps_fixed") else ["r"]
    data, kernels, loadings = {}, {}, {}
    for i, s in enumerate(subjects):
        kernels[s] = {m: response.initial_kernel() for m, response in responses.items()}
        if case == "individual_responses" and s == "c":
            kernels[s]["y"] = Gaussian(0.55)
        if case == "gaps_individual_responses":
            kernels[s]["y"] = Gaussian(0.3 + i * 0.05)
        loadings[s] = {m: rng.normal(size=(3, 2)) for m in responses}
        data[s] = {}
        for r in runs:
            data[s][r] = {}
            for m in responses:
                if case == "unequal_mass" and s == "c" and m == "y":
                    continue  # Same x operator and mask, different normalized weights.
                step = 2 if case == "mixed_rates" and s == "c" and m == "y" else 1
                if case == "gaps_mixed_rates" and m == "y" and s != "e":
                    step = 2
                t = np.arange(13.0)[::step]
                if case == "gaps_omitted_times" and m == "x":
                    t = np.delete(t, i + 1)
                mask = np.ones((len(t), 3), dtype=bool)
                if gaps:
                    start = 1 + (i % 2 if case == "gaps_repeated" else i)
                    mask[start : start + 2] = False
                if case == "gaps_feature_masks" and m == "x" and i < 2:
                    mask[-3:, i] = False
                if case == "missing" and s != "c" and m == "x":
                    mask[2:5] = False
                if case == "feature_mask" and s == "c" and m == "x":
                    mask[2:5, 1] = False
                data[s][r][m] = TimeSeries(rng.normal(size=mask.shape), t, mask)

    reach = objective.response_reach(responses)
    grids, domains = objective.build_grids(data, 1.0, reach)
    blocks = objective.make_blocks(
        data,
        grids,
        domains,
        objective.fit_preprocessing(data, weights),
        kernels,
        responses,
        weights,
        reach=reach,
    )
    blocks = objective.PreparedBlocks(blocks, grids, responses)(kernels)
    affinity = {s: {} for s in subjects}
    for s in subjects[1:-1]:
        affinity[s]["a"] = affinity["a"][s] = 1.0
    args = dict(
        blocks=blocks,
        grids=grids,
        subjects=subjects,
        loadings=loadings,
        features=2,
        pooling=pooling,
        strength=0.2,
        ridge=0.13,
        temporal=0.07,
        affinity=affinity,
    )
    if case == "gaps_fixed":
        args["fixed_latents"] = {"a": {"r": rng.normal(size=(len(grids["r"]), 2))}}
        if pooling == "population":
            args["population_reference"] = {
                r: rng.normal(size=(len(grid), 2)) for r, grid in grids.items()
            }
    expected = dense_latent_oracle(args)
    # Count weighted observation operators, excluding penalty matrix operations.
    operators = {id(b.H): (b.run, b.modality) for b in blocks}
    multiply = sparse.csr_matrix.multiply
    calls = []

    def count_weights(h, weights):
        if id(h) in operators:
            calls.append(operators[id(h)])
        return multiply(h, weights)

    monkeypatch.setattr(sparse.csr_matrix, "multiply", count_weights)
    actual, _ = objective.solve_latents(**args)
    counts = {"shared": shared, "components": components}.get(pooling, individual)
    for r in runs:
        assert (calls.count((r, "x")), calls.count((r, "y"))) == counts
    for s in subjects:
        for r in runs:
            np.testing.assert_allclose(actual[s][r], expected[s][r], atol=3e-12, rtol=3e-12)


@pytest.mark.parametrize(
    "k, patterns, products, expansions",
    [(1, 1, 1, 1), (1, 2, 1, 0), (3, 2, 2, 2), (3, 3, 6, 0), (3, 7, 6, 0)],
)
def test_gap_assembly_crossover(monkeypatch, k, patterns, products, expansions):
    """Count both operations to tell the paths apart either side of the crossover."""
    rng = np.random.default_rng(17)
    t = np.arange(10.0)
    h = sparse.eye(len(t), format="csr")
    blocks, loadings = [], {}
    for i in range(8):
        s = str(i)
        c = np.ones((len(t), 4))
        c[i % patterns] = 0
        blocks.append(
            objective.ObservationBlock(
                s, "r", "x", rng.normal(size=c.shape), c > 0, t, h, c, c.any(axis=1)
            )
        )
        loadings[s] = {"x": rng.normal(size=(4, k))}

    multiply, kron = sparse.csr_matrix.multiply, sparse.kron
    counts = {"products": 0, "expansions": 0}

    def count_weights(operator, weights):
        counts["products"] += int(operator is h)
        return multiply(operator, weights)

    def count_expansions(*args, **kwargs):
        counts["expansions"] += 1
        return kron(*args, **kwargs)

    monkeypatch.setattr(sparse.csr_matrix, "multiply", count_weights)
    monkeypatch.setattr(sparse, "kron", count_expansions)
    normals = list(objective._latent_normals(blocks, loadings, dict.fromkeys(loadings, 0)))
    assert counts == {"products": products, "expansions": expansions}
    design = np.vstack([np.kron(h.toarray(), loadings[b.subject]["x"]) for b in blocks])
    weighted = design.T * np.concatenate([b.coefficients.ravel() for b in blocks])
    expected_rhs = weighted @ np.concatenate([b.values.ravel() for b in blocks])
    actual = sum(m.toarray() for _, (m, _) in normals)
    np.testing.assert_allclose(actual, weighted @ design, atol=3e-12, rtol=3e-12)
    np.testing.assert_allclose(
        sum(rhs for _, (_, rhs) in normals), expected_rhs, atol=3e-12, rtol=3e-12
    )


def test_latent_update_avoids_observation_by_latent_workspace(monkeypatch):
    """Keep the sparse workspace bounded by latent dimension, not voxel count."""
    a = quadratic_case() | {"pooling": "shared"}
    expected = dense_latent_oracle(a)
    native_kron = sparse.kron
    limit = max(len(g) for g in a["grids"].values()) * a["features"]

    def bounded_kron(left, right, *args, **kwargs):
        assert left.shape[0] * right.shape[0] <= limit, (
            "expanded observation-space design exceeds latent workspace"
        )
        return native_kron(left, right, *args, **kwargs)

    monkeypatch.setattr(sparse, "kron", bounded_kron)
    actual, _ = objective.solve_latents(**a)
    for s, runs in expected.items():
        for r, z in runs.items():
            np.testing.assert_allclose(actual[s][r], z, atol=3e-12, rtol=3e-12)


@pytest.mark.parametrize("common_weights", [False, True])
@pytest.mark.parametrize("scaling", ["pair", "feature"])
def test_loading_update_batches_features_and_preserves_weighted_fit(
    monkeypatch, common_weights, scaling
):
    """Catch per-feature solve dispatch and pooling or feature-mask errors."""
    rng = np.random.default_rng(431)
    f, k, ridge = 513, 3, 0.2
    latents, blocks, designs = {"a": {}}, [], []
    for r, t in [("r0", 21), ("r1", 17)]:
        z = rng.normal(size=(t, k))
        latents["a"][r] = z
        c = rng.uniform(0.2, 1.0, size=(t, 1 if common_weights else f))
        c[rng.random(c.shape) < 0.2] = 0
        c = np.broadcast_to(c, (t, f)).copy()
        x = rng.normal(size=(t, f))
        blocks.append(
            objective.ObservationBlock(
                "a",
                r,
                "brain",
                x,
                c > 0,
                np.arange(t),
                sparse.eye(t, format="csr"),
                c,
                c.any(axis=1),
            )
        )
        designs.append(z)
    expected = []
    penalty = np.eye(k) * np.sqrt(ridge / (f if scaling == "feature" else 1))
    for feature in range(f):
        matrix, target = [penalty], [np.zeros(k)]
        for b, z in zip(blocks, designs):
            root = np.sqrt(b.coefficients[:, feature])
            matrix.append(root[:, None] * z)
            target.append(root * b.values[:, feature])
        expected.append(np.linalg.lstsq(np.vstack(matrix), np.concatenate(target), rcond=None)[0])
    native_solve = np.linalg.solve
    calls = 0

    def bounded_dispatch(*args, **kwargs):
        nonlocal calls
        calls += 1
        assert calls <= 4, "per-feature dispatch exceeds batched loading budget"
        return native_solve(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "solve", bounded_dispatch)
    actual = objective.solve_loadings(blocks, latents, ridge, scaling)["a"]["brain"]
    np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=3e-12)
