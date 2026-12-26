"""Post-fit descriptions for experimental GP alignment."""

import numpy as np


def _axes(gram, energy, paired=False):
    """Synchronize signs or orthogonal frames, then order by pooled loading energy."""
    n, k = energy.shape[:2]
    if paired:
        # Spectral pairs have their own order. Only their signs are free.
        axes = np.zeros_like(energy)
        for i in range(k):
            sign = np.linalg.eigh(gram[i::k, i::k])[1][:, -1]
            axes[:, i, i] = np.where(sign < 0, -1.0, 1.0)
        return axes
    basis = np.linalg.eigh(gram)[1][:, -k:].reshape(n, k, k)
    left, _, right = np.linalg.svd(basis)
    axes = left @ right
    pooled = (axes.transpose(0, 2, 1) @ energy @ axes).sum(0)
    return axes @ np.linalg.eigh(pooled)[1][:, ::-1]


def _individual_spectra(runs, frequencies, energy, rank=None, pooled=False):
    # Each row of Z contains all participants at a single positive frequency.
    z = np.concatenate([runs[key][0][idx, 1:] for key, idx in frequencies.items()])
    bins, n, k = z.shape
    flat = z.reshape(bins, n * k)
    if pooled:
        # Pooled loadings already have a common spatial orientation.
        axes = np.broadcast_to(np.eye(k), (n, k, k))
    else:
        gram = (flat.conj().T @ flat).real
        axes = _axes(gram, energy, rank is not None)
    out = {}
    start = 0
    for key, idx in frequencies.items():
        # Withhold the scored bins and a guard bin either side when finding
        # the relative orientations. A single sign per person for k=1.
        shared = np.full((len(idx), k), np.nan)
        total = np.full_like(shared, np.nan)
        for j in range(0, len(idx), 6):
            stop = min(j + 6, len(idx))
            rot = axes
            if not pooled:
                skip = flat[start + max(j - 1, 0) : start + min(stop + 1, len(idx))]
                rot = _axes(gram - (skip.conj().T @ skip).real, energy, rank is not None)
            y = np.einsum("bpi,pik->bpk", z[start + j : start + stop], rot)
            response = np.stack([runs[key][3][m] for m in idx[j:stop]])
            # Transfer from independent standardized aliases to the
            # base-frequency estimate, in aligned coordinates on both sides.
            h = np.einsum("pik,bpiax,pxl->bpkal", rot, response, rot, optimize=True)
            r = np.diagonal(h[:, :, :, 0, :], axis1=-2, axis2=-1).real.sum(1)
            auto = (abs(y) ** 2).sum(1)
            np.divide(auto, r, out=total[j:stop], where=r > 0)
            if n == 1 or (not pooled and len(skip) == bins):
                continue
            cross = abs(y.sum(1)) ** 2 - auto
            folded = (abs(h.sum(1)) ** 2 - (abs(h) ** 2).sum(1)).sum((-1, -2))
            np.divide(cross, folded, out=shared[j:stop], where=folded > 0)
        if rank is not None:
            shared[:, rank:] = 0
            total[:, rank:] = 0
        out[key] = shared, total
        start += len(idx)
    return axes, out


def _contributions(fit, lik, runs, axes, interval):
    """Fitted variance in the band relative to full observed variance."""
    ev = np.zeros((lik.G, lik.K + 1))
    counts = np.zeros(lik.G)
    for run, (_, _, filtered, _) in runs.items():
        st = lik.struct[run]
        for block, groups, index in st.classes:
            m = st.block_modality[block]
            nf = st.nf[m]
            owner = lik.owner[groups]
            rotation = axes[owner]
            w = fit.loadings[st.keys[index]] @ rotation
            u = filtered[block, 1:nf, owner, :] @ rotation
            weight = st.element_weight[block][1:]
            observed = (np.abs(st.J[index, 1:nf]) ** 2) @ weight
            if interval is not None:
                lo, hi = interval
                f = np.arange(1, nf) / (st.N * st.dt0)
                weight = weight * ((f >= lo) & (f < min(hi, 0.5 / max(st.steps))))
            parts = u[:, None, :, :] * w[:, :, None, :]
            full = parts.sum(-1, keepdims=True)
            fitted = np.einsum(
                "gfjk,j->gfk", np.abs(np.concatenate((parts, full), axis=-1)) ** 2, weight
            )
            ev[groups] += (fitted / observed[:, :, None]).sum(1) * st.n[m]
            counts[groups] += index.shape[1] * st.n[m]
    ev /= counts[:, None]
    by_modality = np.stack([ev[lik.group_modality == i].mean(0) for i in range(lik.M)])
    explained = by_modality[:, : lik.K]
    with np.errstate(invalid="ignore"):
        share = explained / explained.sum(0)
    names = fit._problem.modalities
    return dict(
        explained_variance=dict(zip(names, explained)),
        total_explained_variance=dict(zip(names, by_modality[:, lik.K])),
        modality_share=dict(zip(names, share)),
    )


def alignment_report(fit, lik, runs, bands):
    frequencies = {run: np.arange(1, (min(st.n) + 1) // 2) for run, st in lik.struct.items()}
    names = list(dict.fromkeys(s for s, _ in fit._problem.groups))
    if fit.latent == "idiosyncratic":
        energy = np.zeros((lik.people, lik.K, lik.K))
        for (s, _, _), w in zip(fit.keys, fit.loadings):
            energy[names.index(s)] += np.outer(w, w)
        axes, spectra = _individual_spectra(
            runs,
            frequencies,
            energy,
            fit.common_rank if fit._patterns is None else None,
            pooled="spatial_screen" in fit.search,
        )
        rotation = dict(zip(names, axes))
    else:
        moments = {run: runs[run][1][idx] for run, idx in frequencies.items()}
        pooled = sum(lik.struct[key].dt0 * a.sum(0) for key, a in moments.items())
        shared, private = pooled
        # Shared power beyond the prior's share, which can vary over frequency.
        matrix = sum(
            lik.struct[key].dt0
            * (
                a[:, 0]
                - lik.prior_shared_share(fit.x, key)[frequencies[key], None, None] * a.sum(1)
            ).sum(0)
            for key, a in moments.items()
        )
        if fit.latent == "shared":
            matrix = fit.loadings.T @ fit.loadings
        rotation = np.linalg.eigh(matrix)[1][:, ::-1]
        if fit.latent == "partial":
            ratio = np.diag(rotation.T @ shared @ rotation) / np.diag(
                rotation.T @ (shared + private) @ rotation
            )
            rotation = rotation[:, np.argsort(-ratio, kind="stable")]
        axes = np.broadcast_to(rotation, (lik.people, lik.K, lik.K))
        spectra = {}
        for key, a in moments.items():
            s, p = np.diagonal(rotation.T @ a @ rotation, axis1=-2, axis2=-1).transpose(1, 0, 2)
            spectra[key] = s, s + p

    # One-sided Parseval power averaged over represented seconds. DC and
    # the slow Nyquist are excluded, so every bin has a negative partner.
    duration = sum(st.N * st.dt0 for st in lik.struct.values())

    def summarize(lo, hi):
        components = np.zeros((2, lik.K))
        for key, idx in frequencies.items():
            st = lik.struct[key]
            f = idx / (st.N * st.dt0)
            keep = (f >= lo) & (f < hi)
            components += st.dt0 * np.stack(spectra[key])[:, keep].sum(1)
        shared, total = components
        with np.errstate(invalid="ignore", divide="ignore"):
            fraction = shared / total
            pooled = shared.sum() / total.sum()
        return dict(
            shared=fraction,
            idiosyncratic=1 - fraction,
            total_shared=pooled,
            total_idiosyncratic=1 - pooled,
            power=2 * total / duration,
            total_power=2 * total.sum() / duration,
        )

    return dict(
        rotation=rotation,
        **_contributions(fit, lik, runs, axes, None),
        synchrony=summarize(0, np.inf),
        bands={
            name: dict(**summarize(*interval), **_contributions(fit, lik, runs, axes, interval))
            for name, interval in bands.items()
        },
    )
