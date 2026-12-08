"""Monge-Ampere Ricci-flat metric ansatz, neural/hybrid models, trainers, and verification."""
from .ansatz import (
    Ansatz,
    Data,
    MetricDataset,
    MetricModel,
    Model,
    Piece,
    alg_G,
    alg_G_factor,
    eta_of,
)
from .moduli import MANIFOLDS, TETRAQUADRIC_BUNDLES, esym, slope_zero_t
from .neural import (
    DirectMetric,
    HybridMetric,
    PhiNetworkMetric,
    SpectralFeatureMap,
    local_wirtinger_hessian,
)
from .optimizer import diagnostics, export_metric, optimize
from .trainer import (
    NeuralMetricDataset,
    donaldson_init_model,
    donaldson_t_operator,
    export_neural_metric,
    neural_diagnostics,
    train_neural_metric,
)
from .verify import patch_consistency_error, verify_metric

__all__ = [
    "Ansatz",
    "Data",
    "DirectMetric",
    "HybridMetric",
    "MANIFOLDS",
    "MetricDataset",
    "MetricModel",
    "Model",
    "NeuralMetricDataset",
    "PhiNetworkMetric",
    "Piece",
    "SpectralFeatureMap",
    "TETRAQUADRIC_BUNDLES",
    "alg_G",
    "alg_G_factor",
    "diagnostics",
    "donaldson_init_model",
    "donaldson_t_operator",
    "esym",
    "eta_of",
    "export_metric",
    "export_neural_metric",
    "local_wirtinger_hessian",
    "neural_diagnostics",
    "optimize",
    "patch_consistency_error",
    "slope_zero_t",
    "train_neural_metric",
    "verify_metric",
]
