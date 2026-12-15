"""Monte-Carlo estimators of Ricci-flatness accuracy with statistical errors."""
from __future__ import annotations

import numpy as np


def sigma_energy_with_errors(g: np.ndarray, pts: dict[str, np.ndarray], n_blocks: int = 20) -> dict[str, float]:
    """Monge-Ampere ``sigma`` and Headrick-Nassar ``E`` with delete-one block-jackknife errors.

    With ``eta = det(g) * dpb2`` (``dpb2 = 1/|Omega|^2``) and point weights ``w``,
    ``sigma = <|eta/<eta> - 1|>_w`` and ``E = <(eta/<eta> - 1)^2>_w``. The points are split into
    ``n_blocks`` random (not contiguous) blocks with a fixed seed, so repeated calls agree exactly.

    Parameters
    ----------
    g : (n, 3, 3) complex array
        Pulled-back metric at the points.
    pts : dict
        Point set from :func:`calabio.geometry.make_points` (needs ``"w"`` and ``"dpb2"``).
    n_blocks : int
        Number of jackknife blocks.

    Returns
    -------
    dict
        ``sigma``, ``sigma_err``, ``E``, ``E_err``.
    """
    detg = np.real(np.linalg.det(g))
    eta = detg * pts["dpb2"]
    w = np.asarray(pts["w"], dtype=float)

    def est(mask: np.ndarray) -> tuple[float, float]:
        ww, ee = w[mask], eta[mask]
        r = ee / (np.sum(ww * ee) / ww.sum())
        return float(np.sum(ww * np.abs(r - 1.0)) / ww.sum()), float(np.sum(ww * (r - 1.0) ** 2) / ww.sum())

    n = len(w)
    full = est(np.ones(n, dtype=bool))
    # Random (not contiguous) blocks: sampler output is ordered by root index.
    labels = np.random.default_rng(12345).permutation(n) % n_blocks
    jk = np.array([est(labels != b) for b in range(n_blocks)])
    var = (n_blocks - 1) / n_blocks * np.sum((jk - jk.mean(axis=0)) ** 2, axis=0)
    err = np.sqrt(var)
    return {"sigma": full[0], "sigma_err": float(err[0]), "E": full[1], "E_err": float(err[1])}
