#!/usr/bin/env python3
"""Regenerate all committed live QA graphs in ``figures/qa/`` by running the visual QA tests.

Sets ``CALABIO_WRITE_QA_FIGURES=1`` so the tests write into the tracked ``figures/qa/`` and
``data/benchmarks/phase7/`` locations (by default the test suite writes to a scratch directory).
Pass extra pytest arguments after the script name, e.g. ``-k phase7``.
"""
import os
import sys

import pytest

VISUAL_QA_MODULES = [
    "tests/test_qa_visual_diagnostics.py",
    "tests/test_qa_phase3_neural_metrics.py",
    "tests/test_qa_phase4_bundles_and_hym.py",
    "tests/test_qa_phase5_spectroscopy.py",
    "tests/test_upgrades_toric_moduli_autograd_hym.py",
    "tests/test_qa_phase6_cohomology_and_yukawas.py",
    "tests/test_qa_phase7_moduli_and_pheno.py",
]


def main() -> None:
    os.environ["CALABIO_WRITE_QA_FIGURES"] = "1"
    sys.exit(pytest.main(["-v", *VISUAL_QA_MODULES, *sys.argv[1:]]))


if __name__ == "__main__":
    main()
