"""Diagnostic and live QA plotting utilities for Calabi-Yau metrics, geometry, spectra, HYM, and Yukawas."""
from .figures import (
    generate_all_figures,
    plot_hym_convergence,
    plot_kk_spectrum,
    plot_metric_convergence,
    plot_yukawa_summary,
)
from .qa_figures import (
    plot_qa_adaptive_importance,
    plot_qa_cp3_laplacian,
    plot_qa_general_cicy_landscape,
    plot_qa_gpu_parity_and_speedup,
    plot_qa_phase3_metric_zoo_and_kahler,
    plot_qa_phase3_quintic_phi_network,
    plot_qa_phase4_hybrid_line_bundle_hym,
    plot_qa_phase4_monad_su3_hym,
    plot_qa_phase4_standard_embedding,
    plot_qa_quotients_and_wilson_lines,
    plot_qa_ricci_flat_and_hym_live,
    plot_qa_toric_hypersurfaces,
)

__all__ = [
    "generate_all_figures",
    "plot_hym_convergence",
    "plot_kk_spectrum",
    "plot_metric_convergence",
    "plot_qa_adaptive_importance",
    "plot_qa_cp3_laplacian",
    "plot_qa_general_cicy_landscape",
    "plot_qa_gpu_parity_and_speedup",
    "plot_qa_phase3_metric_zoo_and_kahler",
    "plot_qa_phase3_quintic_phi_network",
    "plot_qa_phase4_hybrid_line_bundle_hym",
    "plot_qa_phase4_monad_su3_hym",
    "plot_qa_phase4_standard_embedding",
    "plot_qa_quotients_and_wilson_lines",
    "plot_qa_ricci_flat_and_hym_live",
    "plot_qa_toric_hypersurfaces",
    "plot_yukawa_summary",
]
