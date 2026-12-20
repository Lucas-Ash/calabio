# `calabio.metrics`

## Accuracy estimators and verification

::: calabio.metrics.estimators.sigma_energy_with_errors

::: calabio.metrics.verify.verify_metric

::: calabio.metrics.verify.riemann_invariants

## Algebraic metrics

::: calabio.metrics.optimal_algebraic.fit_optimal_algebraic_metric

::: calabio.metrics.optimal_algebraic.algebraic_metric_fn

## Neural metrics

::: calabio.metrics.neural.PhiNetworkMetric
    options:
      members: false

::: calabio.metrics.trainer.train_neural_metric

::: calabio.metrics.trainer.export_neural_metric

## Near-conifold metrics

::: calabio.metrics.conifold
    options:
      members: false

::: calabio.metrics.conifold.ThroatFeatureMap
    options:
      members: false

::: calabio.metrics.conifold.sample_throat_points

::: calabio.metrics.conifold.dwork_conifold_nodes

::: calabio.metrics.conifold.train_conifold_metric

::: calabio.metrics.conifold.conifold_diagnostics

## Amortized metrics over moduli space

::: calabio.metrics.amortized.train_amortized_metric

::: calabio.metrics.amortized.slope_zero_family

::: calabio.metrics.amortized.kahler_cone_family

## Amortized non-abelian HYM bundle metrics

::: calabio.metrics.amortized_hym_nonabelian
    options:
      members: false

::: calabio.metrics.amortized_hym_nonabelian.ConditionalNonAbelianHYMModel
    options:
      members: [conditioned, eval_on_stencil_at]

::: calabio.metrics.amortized_hym_nonabelian.AmortizedNonAbelianHYMDataset
    options:
      members: false

::: calabio.metrics.amortized_hym_nonabelian.train_amortized_nonabelian_hym

::: calabio.metrics.amortized_hym_nonabelian.amortized_nonabelian_diagnostics

::: calabio.metrics.amortized_hym_nonabelian.adapt_nonabelian_hym_to_moduli

## Moduli-space geometry

::: calabio.metrics.moduli.kahler_moduli_metric

::: calabio.metrics.moduli.kahler_moduli_path_length

::: calabio.metrics.moduli.kahler_moduli_geodesic

::: calabio.metrics.moduli.weil_petersson_metric

::: calabio.metrics.moduli.weil_petersson_distance

::: calabio.metrics.moduli.dwork_lcs_asymptotics

## Exact periods of the Dwork quintic (SDC near the conifold)

::: calabio.metrics.periods
    options:
      members: [dwork_periods, dwork_kahler_potential, dwork_wp_metric, dwork_wp_curvature, dwork_wp_distance, dwork_conifold_monodromy, integral_periods, kahler_metric_matrix, hypergeometric_gv_invariants]
