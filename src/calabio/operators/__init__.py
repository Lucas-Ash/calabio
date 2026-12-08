"""Differential operators on numerical Calabi-Yau metrics: Geometry, Laplacian, and abelian/non-abelian HYM."""
from .background import Geometry
from .hym import H0, hym_solve, lambda_F0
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
    eval_nonabelian_curvature,
    lambda_F_from_stencil,
    train_nonabelian_hym,
    verify_bundle_metric_covariance,
)
from .laplacian import eval_function, laplacian_matrices, orthonormalize, spectrum

__all__ = [
    "DonaldsonBalancedBundleMetric",
    "Geometry",
    "H0",
    "NeuralScalarPotential",
    "NonAbelianHYMDataset",
    "NonAbelianHYMModel",
    "eval_function",
    "eval_nonabelian_curvature",
    "hym_solve",
    "hym_solve_hybrid",
    "hym_solve_line_bundle_sum_hybrid",
    "lambda_F0",
    "lambda_F_from_stencil",
    "laplacian_matrices",
    "orthonormal_tangent_directions",
    "orthonormalize",
    "scalar_ddbar_trace_stencil",
    "spectrum",
    "train_nonabelian_hym",
    "verify_bundle_metric_covariance",
]
