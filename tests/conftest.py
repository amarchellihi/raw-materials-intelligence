"""Fixtures communes."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def settings_path() -> str:
    return str(ROOT / "config" / "settings.yaml")


@pytest.fixture(scope="session")
def config(settings_path: str):
    from rmi.config import load_config

    return load_config(settings_path)


@pytest.fixture(scope="session")
def prices(config):
    """Matrice prix x indices issue du generateur, pour tout le module de test."""
    from rmi.ingestion import SyntheticSource

    source = SyntheticSource(seed=1234)
    frame = source.fetch("2016-01", "2026-10", config.index_names)
    return source.to_wide(frame)[config.index_names].astype(float)
