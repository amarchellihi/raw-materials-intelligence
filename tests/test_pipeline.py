"""Integration : le pipeline complet produit des sorties coherentes.

Un seul test lourd, en mode rapide. Il ne verifie pas des valeurs precises -
elles dependent du generateur - mais les invariants qui lient les etapes
entre elles. C'est ce que les tests unitaires ne peuvent pas attraper : une
etape peut etre juste isolement et mal cablee dans l'enchainement.
"""

from __future__ import annotations

import json

import pytest

from rmi.config import load_config
from rmi.pipeline import run_pipeline, write_outputs


@pytest.fixture(scope="module")
def pipeline(settings_path, tmp_path_factory):
    """Execute le pipeline en redirigeant cache et sorties vers un dossier temporaire."""
    directory = tmp_path_factory.mktemp("pipeline")
    config = load_config(settings_path)
    config.settings["paths"]["cache_dir"] = str(directory / "cache")
    config.settings["paths"]["processed_dir"] = str(directory / "processed")
    config.settings["paths"]["output_dir"] = str(directory / "outputs")
    # Les chemins ci-dessus sont absolus. `Config.path` les joint a la racine
    # du projet, ce qui est sans effet sur un chemin absolu (`pathlib` fait
    # gagner le chemin absolu de droite) : les sorties du test n'ecrasent donc
    # pas celles du depot.
    result = run_pipeline(config, quick=True, verbose=False)
    written = write_outputs(config, result, verbose=False)
    return config, result, written


def test_pipeline_produces_every_artifact(pipeline):
    _, result, written = pipeline
    assert not result.prices.empty
    assert not result.exposure.empty
    assert not result.variance.empty
    assert not result.forecasts.empty
    assert not result.materials_db.empty
    assert result.brief.text


def test_pipeline_writes_brief_and_bi_tables(pipeline):
    _, _, written = pipeline
    assert written["brief_markdown"].exists()
    assert written["brief_html"].exists()
    assert written["diagnostics"].exists()

    tables = list(written["powerbi_dir"].glob("*.csv"))
    assert len(tables) >= 12
    assert any(path.name.startswith("dim_") for path in tables)
    assert any(path.name.startswith("fait_") for path in tables)


def test_pipeline_brief_passes_numeric_verification(pipeline):
    """Le controle de redaction doit etre vert de bout en bout."""
    _, result, _ = pipeline
    assert result.brief.verification.violations == []
    assert result.brief.verification.checked > 20


def test_diagnostics_are_serialisable_and_complete(pipeline):
    _, _, written = pipeline
    payload = json.loads(written["diagnostics"].read_text(encoding="utf-8"))
    for key in (
        "as_of", "months", "indices", "source", "horizon_months",
        "price_skill_vs_random_walk", "volatility_skill_ewma_vs_naive",
        "net_variance_eur", "cbam_cost_full_eur", "correlation_uplift",
    ):
        assert key in payload, key
    assert payload["quick_mode"] is True
    assert "warning" in payload   # le mode rapide doit s'annoncer


def test_price_forecasting_does_not_claim_implausible_skill(pipeline):
    """Garde-fou d'integration contre une fuite temporelle.

    Le niveau de prix d'une matiere premiere est quasi une marche aleatoire.
    Un skill eleve ne serait pas une performance, ce serait le symptome d'une
    erreur de protocole quelque part dans la chaine.
    """
    _, result, _ = pipeline
    assert result.diagnostics["price_skill_vs_random_walk"] < 0.5


def test_volatility_skill_is_reported_and_finite(pipeline):
    """Le skill de volatilite doit etre calcule et remonte, pas teste au seuil.

    Ce test ne verifie PAS que l'EWMA bat le modele naif, volontairement. Le
    pipeline tourne ici en mode rapide, avec six origines de backtest au lieu
    de vingt-quatre : la metrique est alors tres bruitee - mesuree entre
    +0,007 et +0,12 selon la version de l'environnement, pour une valeur de
    +0,117 sur le backtest complet. Une assertion `> 0` sur une telle
    grandeur passe le plus souvent et echoue au hasard, ce qui est le pire
    des deux mondes : elle ne protege rien et elle discredite la suite.

    L'affirmation de fond - l'EWMA bat le modele naif - est testee dans
    `test_analytics.py::test_ewma_beats_naive_on_volatility`, avec assez
    d'origines pour que le seuil ait un sens.
    """
    _, result, _ = pipeline
    skill = result.diagnostics["volatility_skill_ewma_vs_naive"]
    assert skill == skill, "skill non calcule (NaN)"
    assert -1.0 < skill < 0.8, f"valeur invraisemblable : {skill}"


def test_correlation_increases_portfolio_risk(pipeline):
    _, result, _ = pipeline
    assert result.diagnostics["correlation_uplift"] > 0.0


def test_cbam_cost_grows_with_phase_in(pipeline):
    _, result, _ = pipeline
    assert (
        result.diagnostics["cbam_cost_full_eur"]
        > result.diagnostics["cbam_cost_reference_year_eur"]
    )


def test_exposure_is_a_strict_subset_of_budget_spend(pipeline):
    """Invariant transverse : on ne peut pas etre expose au-dela de la depense."""
    _, result, _ = pipeline
    assert result.exposure["exposed_value"].sum() > 0
    assert (result.exposure["hedge_ratio"] <= 1.0).all()
