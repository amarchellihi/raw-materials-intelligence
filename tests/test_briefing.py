"""Alertes et redaction : seuils, extraction numerique, verification.

Le gros de ce fichier porte sur `numeric.py`. C'est justifie : la
verification numerique est le seul garde-fou entre un modele de langage et
une note destinee a un comite de direction. Un garde-fou qui produit des
fausses alertes en permanence ne sera pas lu, donc ne protege rien - chacune
des trois regressions testees ici rendait le controle inutilisable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rmi.briefing.alerts import build_alerts
from rmi.briefing.llm import write_brief
from rmi.briefing.numeric import (
    collect_numbers,
    extract_numbers,
    format_fr,
    tolerance,
    verify_numbers,
)
from rmi.briefing.render import render_html, render_markdown

# --- formatage -----------------------------------------------------------

def test_format_fr_uses_comma_decimal_and_spaced_thousands():
    assert format_fr(834.6) == "834,6"
    assert format_fr(-0.019, 3) == "-0,019"
    assert format_fr(1234567.0, 0).replace(" ", " ") == "1 234 567"


def test_format_fr_round_trips_through_extraction():
    """Formatage et extraction doivent etre inverses l'un de l'autre."""
    for value in (0.0, 1.5, -33.3, 834.6, 2048.0, 1234567.25, -0.019):
        decimals = 3 if abs(value) < 1 else 2
        rendered = format_fr(value, decimals)
        assert extract_numbers(rendered) == [pytest.approx(value)]


# --- extraction ----------------------------------------------------------

def test_extraction_handles_both_decimal_separators():
    """Regression : alternation de motif qui coupait les decimales en point.

    Une branche << virgule decimale >> placee avant une branche << point
    decimal >> capture le prefixe entier de << 35.8 >> et laisse << 8 >>
    comme nombre distinct. Avant correction, la verification remontait 62
    violations sur 78 nombres d'une note pourtant batie sur les faits.
    """
    assert extract_numbers("35.8 M EUR et -33.3 M EUR") == [35.8, -33.3]
    assert extract_numbers("35,8 M EUR et -33,3 M EUR") == [35.8, -33.3]


def test_extraction_ignores_iso_dates():
    """Regression : << 2026-10 >> produisait un faux nombre -10."""
    assert extract_numbers("Situation au 2026-10") == []
    assert extract_numbers("Arrete au 2026-10-31, soit 4,29 %") == [4.29]


def test_extraction_ignores_digits_glued_to_letters():
    """Regression : chiffres dans les mots pris pour des grandeurs.

    Le << 2 >> de << ktCO2e >> et de << CO2 >>, le << 0 >> de << P10 >> ne
    sont pas des grandeurs. La garde arriere inclut les chiffres, sinon
    << P10 >> perd son 1 mais livre un 0.
    """
    assert extract_numbers("2 048 ktCO2e") == [2048.0]
    assert extract_numbers("par tonne de CO2 evitee") == []
    assert extract_numbers("le decile P10 a -28,9 M EUR") == [-28.9]
    assert extract_numbers("P90 a 151,0 M EUR") == [151.0]


def test_extraction_keeps_numbers_separated_from_labels():
    assert extract_numbers("Nickel classe 1") == [1.0]
    assert extract_numbers("Acier inoxydable 304") == [304.0]


def test_extraction_handles_grouped_thousands():
    assert extract_numbers("1 234 567 EUR") == [1234567.0]
    assert extract_numbers("sur 10 matieres dont 541,9") == [10.0, 541.9]


# --- tolerance -----------------------------------------------------------

def test_tolerance_is_tight_on_integers():
    """Une annee de montee en charge fausse change la conclusion."""
    assert tolerance(2027.0) <= 0.01


def test_tolerance_is_tight_on_small_values():
    assert tolerance(0.019) < 0.001


def test_tolerance_absorbs_rounding_on_large_values():
    assert tolerance(35.8) >= 0.05


# --- verification --------------------------------------------------------

WHITELIST = {35.8, -33.3, 4.29, 2027.0, 3.3, -0.019, 65.0, 6.0, 2048.0}


def test_verification_accepts_faithful_text():
    report = verify_numbers("Ecart 35,8 M EUR, CBAM 2027 a 3,3, skill -0,019", WHITELIST)
    assert report.ok
    assert report.checked == 4


def test_verification_accepts_legitimate_rounding():
    assert verify_numbers("Ecart de 35,76 M EUR", WHITELIST).ok


def test_verification_catches_an_invented_number():
    report = verify_numbers("Ecart 35,8 mais la marge recule de 7,4 points", WHITELIST)
    assert not report.ok
    assert report.violations == [7.4]


def test_verification_catches_a_wrong_year():
    report = verify_numbers("La montee en charge s'acheve en 2030", WHITELIST)
    assert not report.ok
    assert report.violations == [2030.0]


def test_verification_catches_a_wrong_skill():
    report = verify_numbers("Le skill ressort a -0,045", WHITELIST)
    assert not report.ok


def test_whitelist_includes_numbers_found_in_labels():
    """Un redacteur qui ecrit << Nickel classe 1 >> reprend un libelle fourni."""
    collected = collect_numbers(
        {"label": "Nickel classe 1", "value": 35.8, "other": "Acier inoxydable 304"}
    )
    assert collected == {1.0, 35.8, 304.0}


def test_whitelist_ignores_booleans_and_nan():
    collected = collect_numbers({"flag": True, "missing": float("nan"), "value": 2.5})
    assert collected == {2.5}


# --- alertes -------------------------------------------------------------

def _alert_inputs(prices, config):
    from rmi.analytics.disruption import disruption_events
    from rmi.analytics.trend import trend_table
    from rmi.analytics.volatility import volatility_table
    from rmi.impact.variance import variance_decomposition

    return (
        trend_table(prices),
        volatility_table(prices),
        variance_decomposition(config, prices.iloc[-1]),
        disruption_events(prices, config.analytics["disruption"]),
    )


def test_alerts_respect_the_configured_cap(prices, config):
    trend, volatility, variance, disruptions = _alert_inputs(prices, config)
    alerts = build_alerts(trend, volatility, variance, disruptions, config, config.alerts)
    assert len(alerts) <= config.alerts["max_alerts_in_brief"]


def test_alerts_are_sorted_by_severity(prices, config):
    trend, volatility, variance, disruptions = _alert_inputs(prices, config)
    alerts = build_alerts(trend, volatility, variance, disruptions, config, config.alerts)
    order = {"critique": 0, "elevee": 1, "moderee": 2}
    ranks = [order[severity] for severity in alerts["severity"]]
    assert ranks == sorted(ranks)


def test_no_alerts_when_thresholds_are_unreachable(prices, config):
    trend, volatility, variance, disruptions = _alert_inputs(prices, config)
    strict = {
        "price_move_z": 99.0,
        "volatility_regime": "impossible",
        "budget_impact_eur": 1e15,
        "require_disruption": False,
        "max_alerts_in_brief": 6,
    }
    alerts = build_alerts(trend, volatility, variance, disruptions, config, strict)
    assert alerts.empty


def test_significant_adverse_variance_always_triggers_an_action(prices, config):
    """Regression : une derive large sans mouvement ponctuel anormal.

    L'electricite affichait +16,4 M EUR d'ecart et ressortait en
    << surveiller >>, parce que l'ordre des regles donnait la priorite au
    z-score. Une derive lente mais large est precisement le cas que les
    seuils en z-score ne voient pas, et c'est le plus couteux.
    """
    trend, volatility, variance, disruptions = _alert_inputs(prices, config)
    alerts = build_alerts(trend, volatility, variance, disruptions, config, config.alerts)
    adverse = alerts[alerts["budget_impact_eur"] > config.alerts["budget_impact_eur"]]
    assert not adverse.empty
    for recommendation in adverse["recommendation"]:
        assert "Surveiller" not in recommendation


# --- note de synthese ----------------------------------------------------

def _fact_pack(prices, config):
    from rmi.analytics.features import to_log_returns
    from rmi.briefing.facts import build_fact_pack
    from rmi.carbon.aluminium import aluminium_route_benchmark
    from rmi.carbon.materials_db import footprint_summary, materials_database
    from rmi.impact.exposure import exposure_table
    from rmi.impact.scenarios import monte_carlo_variance, run_scenarios
    from rmi.impact.variance import (
        variance_by_family,
        variance_summary,
    )

    spot = prices.iloc[-1]
    trend, volatility, variance, disruptions = _alert_inputs(prices, config)
    exposure = exposure_table(config, spot)
    alerts = build_alerts(trend, volatility, variance, disruptions, config, config.alerts)
    sigma = pd.Series(0.15, index=prices.columns)
    simulation = monte_carlo_variance(
        config, spot, sigma, to_log_returns(prices).dropna().corr(),
        n_simulations=4_000, seed=1,
    )
    database = materials_database(config, {"FR", "DE", "IT", "ES", "PL", "NO"})

    return build_fact_pack(
        as_of=prices.index[-1],
        horizon=6,
        exposure=exposure,
        variance_totals=variance_summary(variance),
        variance_by_material=variance,
        family_variance=variance_by_family(config, variance),
        monte_carlo=simulation,
        trend=trend,
        alerts=alerts,
        scenarios=run_scenarios(config, spot, scenarios=config.impact["scenarios"]),
        carbon_summary=footprint_summary(database),
        cbam_year=2027,
        cbam_cost_year=3_250_000.0,
        cbam_cost_full=65_060_000.0,
        aluminium_benchmark=aluminium_route_benchmark(config, 2725.0, 78.0, 0.05),
        price_skill=-0.014,
        vol_skill=0.198,
    )


def test_template_brief_contains_no_unverifiable_number(prices, config):
    """Garantie d'integration : le gabarit ne peut pas inventer de chiffre.

    La note par gabarit est construite a partir du pack de faits. Si ce test
    echoue, ce n'est pas le gabarit qui a derive mais l'extracteur ou la
    tolerance - ce test est donc la sentinelle de `numeric.py`.
    """
    pack = _fact_pack(prices, config)
    brief = write_brief(pack, provider="none")
    assert brief.provider == "template"
    assert brief.verification.checked > 20
    assert brief.verification.violations == []


def test_unknown_provider_is_rejected(prices, config):
    pack = _fact_pack(prices, config)
    with pytest.raises(ValueError, match="Fournisseur inconnu"):
        write_brief(pack, provider="telepathy")


def test_llm_failure_falls_back_to_template(prices, config, monkeypatch):
    """Une panne du fournisseur ne doit pas interrompre la production."""
    pack = _fact_pack(prices, config)

    def boom(*args, **kwargs):
        raise RuntimeError("fournisseur indisponible")

    monkeypatch.setattr("rmi.briefing.llm._call_anthropic", boom)
    brief = write_brief(pack, provider="anthropic")
    assert brief.fell_back
    assert brief.provider == "template"
    assert "gabarit" in brief.text


def test_violating_llm_output_falls_back_to_template(prices, config, monkeypatch):
    """Un chiffre invente doit faire basculer sur le gabarit, pas passer."""
    pack = _fact_pack(prices, config)

    monkeypatch.setattr(
        "rmi.briefing.llm._call_anthropic",
        lambda *a, **k: "L'ecart atteint 999,9 M EUR et la marge recule de 7,4 points.",
    )
    brief = write_brief(pack, provider="anthropic")
    assert brief.fell_back
    assert brief.provider == "template"
    assert brief.verification.violations == []


def test_renderers_produce_non_empty_documents(prices, config):
    pack = _fact_pack(prices, config)
    brief = write_brief(pack, provider="none")

    markdown = render_markdown(pack, brief)
    assert "Note de synthese" in markdown
    assert "Fiabilite des modeles" in markdown

    html = render_html(pack, brief)
    assert html.startswith("<!DOCTYPE html>")
    assert "Controle de la redaction" in html
    assert np.isfinite(len(html))
