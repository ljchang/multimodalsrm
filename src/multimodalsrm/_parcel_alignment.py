"""Connectivity alignment for pooled spatial directions in GPAlign."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


def parcel_indices(data, align):
    """Validate the partition once. Each voxel stays in its own parcel."""
    if not isinstance(align, Mapping) or len(align) != 1:
        raise ValueError("within_modality_alignment must map one modality to its parcel labels")
    ((view, labels),) = align.items()
    if isinstance(labels, Mapping) and labels.keys() != data.keys():
        raise ValueError("per-person parcels must name every participant")
    indices = {}
    sizes = None
    for person in sorted(data, key=repr):
        run = next((run for run in data[person].values() if view in run), None)
        if run is None:
            continue
        a = np.asarray(labels[person] if isinstance(labels, Mapping) else labels)
        if a.shape != (run[view].values.shape[1],):
            raise ValueError("expected one parcel label per feature of the aligned view")
        if a.dtype.kind not in "iuUSf" or (a.dtype.kind == "f" and not np.isfinite(a).all()):
            raise ValueError("parcel labels must be strings or finite numbers")
        blocks = {k: np.flatnonzero(a == k) for k in np.unique(a).tolist()}
        counts = {k: len(v) for k, v in blocks.items()}
        if sizes is not None and counts != sizes:
            raise ValueError(
                "need the same parcel labels and feature counts per parcel across people"
            )
        sizes = counts
        indices[person] = blocks
    if not indices:
        raise ValueError("within_modality_alignment must name a recorded modality")
    return view, indices


def _profiles(runs, view, blocks):
    values = [run[view].values for run in runs.values() if view in run]
    x = np.concatenate([v - v.mean(0) for v in values])
    means = np.column_stack([x[:, idx].mean(1) for idx in blocks.values()])
    scale = means.std(0)
    means /= np.where(scale > 0, scale, 1)
    return x.T @ means / len(x)


def _agreement(profiles):
    """Mean cosine over distinct people, flattening each parcel as one profile."""
    x = profiles.reshape(len(profiles), -1)
    size = np.linalg.norm(x, axis=1)
    x = x[size > 0] / size[size > 0, None]
    n = len(x)
    if n < 2:
        return np.nan
    return float((np.sum(x.sum(0) ** 2) - n) / (n * (n - 1)))


@dataclass
class ParcelAlignment:
    """Block transforms from native feature order to the first person's order."""

    view: str
    indices: dict
    transforms: dict
    diagnostics: dict

    def to_aligned(self, person, values):
        """Apply the fitted rotations to a time-by-feature array."""
        out = np.empty_like(values, dtype=float)
        target = next(iter(self.indices.values()))
        for label, idx in self.indices[person].items():
            out[:, target[label]] = values[:, idx] @ self.transforms[person][label]
        return out

    def to_native(self, person, loadings):
        """Map a feature-by-factor array back into this person's native order."""
        out = np.empty_like(loadings, dtype=float)
        target = next(iter(self.indices.values()))
        for label, idx in self.indices[person].items():
            out[idx] = self.transforms[person][label] @ loadings[target[label]]
        return out


def fit_alignment(data, view, indices):
    """Estimate square maps from within-view profiles, independently in each parcel."""
    people = list(indices)
    if len(people) < 8:
        raise ValueError(
            "pooled spatial factors require at least eight participants with each modality"
        )
    profiles = {s: _profiles(data[s], view, indices[s]) for s in people}
    iterations = 4
    transforms = {s: {} for s in people}
    parcels = {}
    for label, idx in indices[people[0]].items():
        c = np.stack([profiles[s][indices[s][label]] for s in people])
        a = c
        if len(idx) == 1:
            rotations = np.ones((len(people), 1, 1))
            min_rank = None
        else:
            for step in range(iterations):
                template = c[:1] if step == 0 else (a.sum(0) - a) / (len(people) - 1)
                u, values, vt = np.linalg.svd(c @ template.swapaxes(1, 2))
                rotations = u @ vt
                a = rotations.swapaxes(1, 2) @ c
            # Wide parcels can have many more voxels than anchors or samples.
            tol = values[:, :1] * len(idx) * np.finfo(float).eps
            min_rank = int((values > tol).sum(axis=1).min())
        for s, rotation in zip(people, rotations):
            transforms[s][label] = rotation
        parcels[label] = dict(
            size=len(idx), min_rank=min_rank, before=_agreement(c), after=_agreement(a)
        )
    diagnostics = dict(
        method="connectivity",
        view=view,
        reference=people[0],
        iterations=iterations,
        parcels=parcels,
    )
    for name in ("before", "after"):
        valid = [p for p in parcels.values() if np.isfinite(p[name])]
        diagnostics[name] = (
            sum(p[name] * p["size"] for p in valid) / sum(p["size"] for p in valid)
            if valid
            else np.nan
        )
    return ParcelAlignment(view, indices, transforms, diagnostics)
