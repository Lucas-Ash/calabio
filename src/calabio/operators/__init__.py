"""Differential operators on numerical Calabi-Yau metrics: Geometry, Laplacian, Hodge, Spectroscopy & HYM."""
from .background import Geometry
from .hodge import (
    BundleForm01Basis,
    Form01Basis,
    LocalAxisStencil,
    hodge01_laplacian_matrices,
    hodge01_spectrum,
    torus6_hodge_spectrum,
)
from .hym import H0, curvature_norm_F0, hym_residual_metrics, hym_solve, lambda_F0
from .hym_hybrid import (
    NeuralScalarPotential,
    hym_solve_hybrid,
    hym_solve_line_bundle_sum_hybrid,
    orthonormal_tangent_directions,
    scalar_ddbar_trace_stencil,
)
from .hym_nonabelian import (
    DonaldsonBalancedBundleMetric,
    NonAbelianHYMDataset,
    NonAbelianHYMModel,
    directional_F_from_stencil,
    eval_nonabelian_curvature,
    lambda_F_from_stencil,
    train_nonabelian_hym,
    verify_bundle_metric_covariance,
)
from .laplacian import eval_function, laplacian_matrices, orthonormalize, spectrum
from .spectroscopy import (
    MatrixFreeScalarLaplacian,
    lobpcg_generalized,
    weyl_diagnostics,
    weyl_law_count,
)

__all__ = [
    "BundleForm01Basis",
    "DonaldsonBalancedBundleMetric",
    "Form01Basis",
    "Geometry",
    "H0",
    "LocalAxisStencil",
    "MatrixFreeScalarLaplacian",
    "NeuralScalarPotential",
    "NonAbelianHYMDataset",
    "NonAbelianHYMModel",
    "curvature_norm_F0",
    "directional_F_from_stencil",
    "eval_function",
    "eval_nonabelian_curvature",
    "hodge01_laplacian_matrices",
    "hodge01_spectrum",
    "hym_residual_metrics",
    "hym_solve",
    "hym_solve_hybrid",
    "hym_solve_line_bundle_sum_hybrid",
    "lambda_F0",
    "lambda_F_from_stencil",
    "laplacian_matrices",
    "lobpcg_generalized",
    "orthonormal_tangent_directions",
    "orthonormalize",
    "scalar_ddbar_trace_stencil",
    "spectrum",
    "torus6_hodge_spectrum",
    "train_nonabelian_hym",
    "verify_bundle_metric_covariance",
    "weyl_diagnostics",
    "weyl_law_count",
]
