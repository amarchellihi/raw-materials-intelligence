"""Interface en ligne de commande.

Les points d'entree meritent des tests meme simples : une erreur
d'arguments ou un `print` casse ne se voit pas dans les tests unitaires des
modules, mais c'est la premiere chose que rencontre quelqu'un qui clone le
depot.
"""

from __future__ import annotations

import json

import pytest

from rmi.cli import main


def test_requires_a_subcommand(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code != 0


def test_rejects_unknown_subcommand():
    with pytest.raises(SystemExit):
        main(["telepathie"])


def test_ingest_reports_coverage(settings_path, tmp_path, capsys, monkeypatch):
    """`rmi ingest` doit collecter et resumer la profondeur d'historique."""
    from rmi.config import load_config

    original = load_config

    def patched(path=settings_path):
        config = original(path)
        config.settings["paths"]["cache_dir"] = str(tmp_path / "cache")
        return config

    monkeypatch.setattr("rmi.cli.load_config", patched)
    assert main(["--config", settings_path, "ingest"]) == 0

    output = capsys.readouterr().out
    assert "synthetic" in output
    assert "aluminium" in output
    assert "n_points" in output


def test_diagnostics_emits_valid_json(settings_path, capsys):
    """La sortie de `rmi diagnostics` doit etre du JSON exploitable."""
    assert main(["--config", settings_path, "diagnostics"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["quick_mode"] is True
    assert payload["indices"] == 10
    assert payload["brief_violations"] == []
    assert payload["volatility_skill_ewma_vs_naive"] > 0


def test_brief_prints_the_note(settings_path, capsys):
    assert main(["--config", settings_path, "brief", "--quick"]) == 0
    output = capsys.readouterr().out
    assert "Ecart budgetaire" in output
    assert "M EUR" in output
