#!/usr/bin/env python3
"""Run the visual QA suite to regenerate all live compliance graphs in figures/qa/."""
import sys
import pytest


def main() -> None:
    sys.exit(pytest.main(["-v", "tests/test_qa_visual_diagnostics.py"]))


if __name__ == "__main__":
    main()
