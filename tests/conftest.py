"""Shared fixtures: small solver configurations so the suite runs in about a minute."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import DisasterRamseyModel  # noqa: E402
from src.parameters import ModelParams  # noqa: E402
from src.solver import SolverConfig  # noqa: E402


@pytest.fixture(scope="session")
def params() -> ModelParams:
    return ModelParams.default()


@pytest.fixture(scope="session")
def model(params) -> DisasterRamseyModel:
    return DisasterRamseyModel(params)


@pytest.fixture(scope="session")
def quick_config() -> SolverConfig:
    # explicit h_max: the provisional parameters want a wide H grid (see README)
    return SolverConfig.quick(h_max=0.15)


@pytest.fixture(scope="session")
def optimal_solution(model, quick_config):
    return model.solve(config=quick_config, allow_prevention=True)


@pytest.fixture(scope="session")
def restricted_solution(model, quick_config):
    return model.solve(config=quick_config, allow_prevention=False)


@pytest.fixture(scope="session")
def fixed_solution(model, quick_config):
    return model.solve(config=quick_config, fixed_prevention_share=0.002)


@pytest.fixture(scope="session")
def no_disaster_model(params) -> DisasterRamseyModel:
    return DisasterRamseyModel(replace(params, p=0.0))
