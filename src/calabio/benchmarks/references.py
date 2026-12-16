"""Published and exact reference values used by the benchmark suite.

Every literature number below is also stored with its digitized curve in
``data/benchmarks/literature_digitized.json`` (see ``scripts/digitize_literature.py`` and
``docs/reports/literature_benchmark_report.md``). Values are quoted in the conventions of the source; the
Monge-Ampere ``sigma`` measure and the Headrick-Nassar energy ``E`` coincide across all
codes listed here, so they can be compared directly.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Reference:
    """A single reference value with its uncertainty and citation."""

    value: float
    err: float = 0.0
    source: str = ""
    note: str = ""


HEADRICK_NASSAR = "Headrick & Nassar (2009), arXiv:0908.2635, Fig. 8"
CYMETRIC = "Larfors, Lukas, Ruehle & Schneider (2022), cymetric, arXiv:2205.13408"
CYJAX = "Gerdes & Krippendorf (2022), CYJAX, arXiv:2211.12520, Fig. 3"
CYMYC = "Berglund et al. (2024), cymyc, arXiv:2410.19728 (Table 1, P5[3,3] mirror, psi=0.05)"
BERGLUND = "Berglund et al. (2022), arXiv:2211.09801, Table 7"
BBDO = "Braun, Brelidze, Douglas & Ovrut (2008), arXiv:0805.3689, Table 2"
EXACT = "exact (analytic)"
CFKM_P11226 = "Candelas, Font, Katz & Morrison (1994), hep-th/9403187 (P11226[12]: chi = -252, J1^3 = 4, J1^2 J2 = 2)"

#: Headrick-Nassar optimal algebraic sigma on the Fermat quintic, by degree k (symmetry-reduced).
HN_OPTIMAL_SIGMA: dict[int, Reference] = {
    1: Reference(0.37445, source=HEADRICK_NASSAR, note="k=1 is the Fubini-Study metric"),
    2: Reference(0.054341, source=HEADRICK_NASSAR),
    3: Reference(0.029964, source=HEADRICK_NASSAR),
    4: Reference(0.0062344, source=HEADRICK_NASSAR),
}

#: Headrick-Nassar log10 E_min for the Fubini-Study metric (k = 1) along the Dwork family (Fig. 7).
HN_FS_LOG10_E: dict[float, Reference] = {
    0.0: Reference(-0.5701, source=HEADRICK_NASSAR.replace("Fig. 8", "Fig. 7")),
    0.4: Reference(-0.5937, source=HEADRICK_NASSAR.replace("Fig. 8", "Fig. 7")),
    0.8: Reference(-0.6452, source=HEADRICK_NASSAR.replace("Fig. 8", "Fig. 7")),
    1.2: Reference(-0.7862, source=HEADRICK_NASSAR.replace("Fig. 8", "Fig. 7")),
}

CYMETRIC_QUINTIC_PHI_SIGMA = Reference(0.0086, source=CYMETRIC, note="Phi model, 3x64 GELU, 198k points, 5-run mean")
CYJAX_QUINTIC_K6_SIGMA = Reference(0.0186, source=CYJAX, note="k=6 H-network amortized over psi")
CYMYC_P533_DDC_SIGMA = Reference(0.0047, err=0.0012, source=CYMYC, note="ddc ansatz, 200k points, 5 runs")
BERGLUND_QUINTIC_CHI = Reference(-203.55, source=BERGLUND, note="Chern-Gauss-Bonnet on a learned metric, exact -200")
BBDO_QUINTIC_LAMBDA1 = Reference(41.1, err=0.4, source=BBDO, note="first massive level, 20-fold degenerate, Vol=1 units")

#: Exact Euler characteristics of catalog CICYs (Candelas et al. CICY list).
CICY_EULER: dict[str, int] = {
    "quintic": -200,
    "p5_24": -176,
    "p5_33": -144,
    "p6_223": -144,
    "p7_2222": -128,
    "bicubic": -162,
    "p1_p3_24": -168,
    "p1_p1_p2": -144,
    "tetraquadric": -128,
    "schoen": 0,
    "tian_yau": -18,
    "five_p1": -80,
}
