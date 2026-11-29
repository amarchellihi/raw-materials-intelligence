"""Orchestration : de la collecte des indices a la note de synthese.

Enchainement
------------
1. collecte des indices et mise a jour du cache ;
2. analytics descriptives (tendance, volatilite, ruptures) ;
3. backtests walk-forward : prix puis volatilite ;
4. previsions a l'horizon, avec intervalles issus des residus de backtest ;
5. impact economique : exposition, decomposition d'ecart, scenarios, Monte Carlo ;
6. carbone : base matieres, CBAM, benchmark aluminium ;
7. alertes, pack de faits, redaction verifiee, exports.

L'ordre n'est pas arbitraire : les previsions de volatilite alimentent le
Monte Carlo, qui alimente le pack de faits, qui alimente la note. Chaque
etape ne consomme que des sorties des etapes precedentes, ce qui rend le
pipeline rejouable par morceaux et testable etape par etape.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .analytics.disruption import disruption_events
from .analytics.features import to_log_returns
from .analytics.forecast import (
    holdout_model_selection,
    produce_forecasts,
    selected_model_performance,
    walk_forward_backtest,
)
from .analytics.trend import trend_table
from .analytics.vol_forecast import (
    produce_volatility_forecasts,
    select_volatility_model,
    walk_forward_volatility_backtest,
)
from .analytics.volatility import volatility_table
from .briefing.alerts import build_alerts
from .briefing.facts import build_fact_pack
from .briefing.llm import write_brief
from .briefing.render import render_html, render_markdown
from .carbon.aluminium import aluminium_route_benchmark
from .carbon.cbam import (
    cbam_exposure,
    cbam_summary,
    cbam_trajectory,
    phase_in_factor,
)
from .carbon.materials_db import (
    footprint_summary,
    materials_database,
)
from .config import Config, load_config
from .impact.exposure import exposure_table
from .impact.scenarios import monte_carlo_variance, run_scenarios
from .impact.variance import (
    variance_by_family,
    variance_decomposition,
    variance_summary,
)
from .ingestion import IndexStore, build_source


@dataclass
class PipelineResult:
    prices: pd.DataFrame
    trend: pd.DataFrame
    volatility: pd.DataFrame
    disruptions: pd.DataFrame
    price_metrics: pd.DataFrame
    price_models: dict[str, str]
    price_performance: pd.DataFrame
    forecasts: pd.DataFrame
    vol_metrics: pd.DataFrame
    vol_forecasts: pd.DataFrame
    exposure: pd.DataFrame
    variance: pd.DataFrame
    variance_totals: pd.Series
    family_variance: pd.DataFrame
    scenarios: pd.DataFrame
    monte_carlo: Any
    materials_db: pd.DataFrame
    footprint: pd.DataFrame
    cbam: pd.DataFrame
    cbam_by_material: pd.DataFrame
    cbam_path: pd.DataFrame
    aluminium: pd.DataFrame
    alerts: pd.DataFrame
    fact_pack: Any
    brief: Any
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _log(message: str, verbose: bool) -> None:
    if verbose:
        print(f"  {message}", flush=True)


def run_pipeline(
    config: Config,
    quick: bool = False,
    verbose: bool = True,
) -> PipelineResult:
    """Execute le pipeline complet et retourne tous les artefacts."""
    warnings.filterwarnings("ignore")

    forecast_config = dict(config.analytics["forecast"])
    if quick:
        # Mode rapide pour l'iteration et les tests : moins d'origines de
        # backtest. Les metriques publiees en sont d'autant plus bruitees,
        # d'ou l'avertissement porte dans les diagnostics.
        forecast_config["backtest_folds"] = min(
            6, int(forecast_config["backtest_folds"])
        )

    horizon = int(forecast_config["horizon"])

    # --- 1. collecte --------------------------------------------------
    _log("collecte des indices", verbose)
    source = build_source(config.ingestion)
    store = IndexStore(config.path("cache_dir"))
    raw = source.fetch(
        config.ingestion["start"], config.ingestion["end"], config.index_names
    )
    merged = store.upsert(raw)
    prices = source.to_wide(merged)[config.index_names].astype(float)
    _log(f"{len(prices)} mois x {prices.shape[1]} indices", verbose)

    returns = to_log_returns(prices).dropna()
    spot = prices.iloc[-1]
    as_of = prices.index[-1]

    # --- 2. analytics descriptives ------------------------------------
    _log("tendance, volatilite, ruptures", verbose)
    vol_config = config.analytics["volatility"]
    trend = trend_table(prices)
    volatility = volatility_table(
        prices,
        windows=tuple(vol_config["windows"]),
        ewma_lambda=float(vol_config["ewma_lambda"]),
        quantiles=tuple(vol_config["regime_quantiles"]),
    )
    disruptions = disruption_events(prices, config.analytics["disruption"])
    _log(f"{len(disruptions)} evenements detectes", verbose)

    # --- 3. backtests --------------------------------------------------
    _log("backtest prix (walk-forward)", verbose)
    price_backtest = walk_forward_backtest(
        prices,
        horizon=horizon,
        folds=int(forecast_config["backtest_folds"]),
        min_train_months=int(forecast_config["min_train_months"]),
        xgb_params=forecast_config["xgb_params"],
    )
    price_models, price_holdout = holdout_model_selection(
        price_backtest.predictions,
        float(forecast_config.get("selection_fraction", 0.5)),
    )
    price_performance = selected_model_performance(price_models, price_holdout)

    _log("backtest volatilite (walk-forward)", verbose)
    _, vol_metrics = walk_forward_volatility_backtest(
        prices,
        horizon=horizon,
        folds=int(forecast_config["backtest_folds"]),
        min_train_months=int(forecast_config["min_train_months"]),
        xgb_params=forecast_config["xgb_params"],
    )
    vol_models = select_volatility_model(vol_metrics)

    # --- 4. previsions -------------------------------------------------
    _log("previsions a l'horizon", verbose)
    forecasts = produce_forecasts(
        prices,
        price_models,
        horizon=horizon,
        xgb_params=forecast_config["xgb_params"],
        residual_sigma=price_backtest.residual_sigma,
    )
    vol_forecasts = produce_volatility_forecasts(
        prices, horizon=horizon, chosen=vol_models,
        xgb_params=forecast_config["xgb_params"],
    )

    # --- 5. impact economique ------------------------------------------
    _log("exposition, ecarts, scenarios, Monte Carlo", verbose)
    exposure = exposure_table(
        config, spot, volatility=vol_forecasts["vol_forecast_annual"]
    )
    variance = variance_decomposition(config, spot)
    variance_totals = variance_summary(variance)
    family_variance = variance_by_family(config, variance)

    scenarios = run_scenarios(
        config, spot, forecast=forecasts["forecast"],
        scenarios=config.impact["scenarios"],
    )

    mc_config = config.impact["monte_carlo"]
    monte_carlo = monte_carlo_variance(
        config,
        spot,
        vol_forecasts["sigma_horizon_log"],
        returns.corr(),
        forecast=forecasts["forecast"],
        n_simulations=int(mc_config["n_simulations"]),
        seed=int(mc_config["seed"]),
        quantiles=tuple(mc_config["quantiles"]),
    )

    # --- 6. carbone ----------------------------------------------------
    _log("base matieres, CBAM, benchmark aluminium", verbose)
    exempt = set(config.settings.get("cbam_exempt_origins", []) or [])
    if not exempt:
        import yaml

        materials_raw = yaml.safe_load(
            config.path("materials").read_text(encoding="utf-8")
        )
        exempt = set(materials_raw.get("meta", {}).get("cbam_exempt_origins", []))

    database = materials_database(config, exempt)
    footprint = footprint_summary(database)
    schedule = {int(k): float(v) for k, v in config.carbon["cbam_phase_in"].items()}
    reference_year = int(config.carbon["reference_year"])
    ets_price = float(config.carbon["ets_price_eur_per_t"])

    cbam = cbam_exposure(database, ets_price, schedule, reference_year)
    cbam_by_material = cbam_summary(cbam)
    cbam_path = cbam_trajectory(database, ets_price, schedule)

    aluminium = aluminium_route_benchmark(
        config,
        float(spot[config.materials["aluminium"].market_index]),
        ets_price,
        phase_in_factor(reference_year, schedule),
    )

    # --- 7. alertes, faits, note ---------------------------------------
    _log("alertes et note de synthese", verbose)
    alerts = build_alerts(
        trend, volatility, variance, disruptions, config, config.alerts
    )

    price_skill = (
        float(np.average(
            price_performance["skill_vs_rw"],
            weights=price_performance["n_forecasts"],
        ))
        if not price_performance.empty else float("nan")
    )
    vol_overall = vol_metrics[vol_metrics["index"] == "__all__"]
    chosen_vol_skill = (
        float(vol_overall.set_index("model").loc["ewma", "skill_vs_naive"])
        if "ewma" in set(vol_overall["model"]) else float("nan")
    )

    fact_pack = build_fact_pack(
        as_of=as_of,
        horizon=horizon,
        exposure=exposure,
        variance_totals=variance_totals,
        variance_by_material=variance,
        family_variance=family_variance,
        monte_carlo=monte_carlo,
        trend=trend,
        alerts=alerts,
        scenarios=scenarios,
        carbon_summary=footprint,
        cbam_year=reference_year,
        cbam_cost_year=float(cbam["cbam_cost_year"].sum()),
        cbam_cost_full=float(cbam["cbam_cost_full"].sum()),
        aluminium_benchmark=aluminium,
        price_skill=price_skill,
        vol_skill=chosen_vol_skill,
    )

    briefing_config = config.briefing
    brief = write_brief(
        fact_pack,
        provider=str(briefing_config.get("llm_provider", "none")),
        model=str(briefing_config.get("llm_model", "")),
        temperature=float(briefing_config.get("temperature", 0.2)),
    )

    diagnostics = {
        "as_of": as_of.strftime("%Y-%m"),
        "months": int(len(prices)),
        "indices": int(prices.shape[1]),
        "source": config.ingestion["source"],
        "horizon_months": horizon,
        "backtest_folds": int(forecast_config["backtest_folds"]),
        "quick_mode": bool(quick),
        "price_skill_vs_random_walk": price_skill,
        "volatility_skill_ewma_vs_naive": chosen_vol_skill,
        "price_models": price_models,
        "volatility_models": vol_models,
        "disruption_events": int(len(disruptions)),
        "alerts": int(len(alerts)),
        "net_variance_eur": float(variance_totals["net_variance"]),
        "cbam_cost_reference_year_eur": float(cbam["cbam_cost_year"].sum()),
        "cbam_cost_full_eur": float(cbam["cbam_cost_full"].sum()),
        "correlation_uplift": float(monte_carlo.correlation_uplift),
        "brief_provider": brief.provider,
        "brief_numbers_checked": brief.verification.checked,
        "brief_violations": brief.verification.violations,
    }
    if quick:
        diagnostics["warning"] = (
            "Mode rapide : nombre d'origines de backtest reduit, metriques bruitees."
        )

    return PipelineResult(
        prices=prices,
        trend=trend,
        volatility=volatility,
        disruptions=disruptions,
        price_metrics=price_holdout,
        price_models=price_models,
        price_performance=price_performance,
        forecasts=forecasts,
        vol_metrics=vol_metrics,
        vol_forecasts=vol_forecasts,
        exposure=exposure,
        variance=variance,
        variance_totals=variance_totals,
        family_variance=family_variance,
        scenarios=scenarios,
        monte_carlo=monte_carlo,
        materials_db=database,
        footprint=footprint,
        cbam=cbam,
        cbam_by_material=cbam_by_material,
        cbam_path=cbam_path,
        aluminium=aluminium,
        alerts=alerts,
        fact_pack=fact_pack,
        brief=brief,
        diagnostics=diagnostics,
    )


def write_outputs(
    config: Config, result: PipelineResult, verbose: bool = True
) -> dict[str, Path]:
    """Ecrit la note, les diagnostics et le modele en etoile pour la BI."""
    output_dir = config.path("output_dir")
    processed_dir = config.path("processed_dir")
    bi_dir = output_dir / "powerbi"
    for directory in (output_dir, processed_dir, bi_dir):
        directory.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}

    brief_md = output_dir / "note_synthese.md"
    brief_md.write_text(render_markdown(result.fact_pack, result.brief), encoding="utf-8")
    written["brief_markdown"] = brief_md

    brief_html = output_dir / "note_synthese.html"
    brief_html.write_text(render_html(result.fact_pack, result.brief), encoding="utf-8")
    written["brief_html"] = brief_html

    diagnostics = output_dir / "diagnostics.json"
    diagnostics.write_text(
        json.dumps(result.diagnostics, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    written["diagnostics"] = diagnostics

    facts = output_dir / "faits.json"
    facts.write_text(
        json.dumps(result.fact_pack.as_dict(), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    written["facts"] = facts

    # Modele en etoile : une table de dimension par axe d'analyse, des tables
    # de faits a la maille de leur grain. Format pret a importer dans Power BI
    # ou Qlik sans retraitement.
    dim_material = (
        result.exposure.reset_index()[
            ["material", "label", "category", "unit", "hedge_ratio", "budget_price"]
        ]
    )
    dim_material.to_csv(bi_dir / "dim_matiere.csv", index=False, encoding="utf-8-sig")

    dim_date = pd.DataFrame({"date": result.prices.index})
    dim_date["annee"] = dim_date["date"].dt.year
    dim_date["mois"] = dim_date["date"].dt.month
    dim_date["trimestre"] = dim_date["date"].dt.quarter
    dim_date.to_csv(bi_dir / "dim_date.csv", index=False, encoding="utf-8-sig")

    fact_prices = (
        result.prices.reset_index()
        .melt(id_vars="date", var_name="index", value_name="prix")
        .dropna()
    )
    fact_prices.to_csv(bi_dir / "fait_prix.csv", index=False, encoding="utf-8-sig")

    exports = {
        "fait_ecart.csv": result.variance.reset_index(),
        "fait_exposition.csv": result.exposure.reset_index(),
        "fait_prevision.csv": result.forecasts.reset_index(),
        "fait_volatilite.csv": result.vol_forecasts.reset_index(),
        "fait_cbam.csv": result.cbam,
        "fait_cbam_trajectoire.csv": result.cbam_path.reset_index(),
        "fait_alertes.csv": result.alerts,
        "fait_scenarios.csv": result.scenarios.reset_index(),
        "fait_ruptures.csv": result.disruptions,
        "fait_aluminium_voies.csv": result.aluminium.reset_index(),
        "dim_matiere_origine.csv": result.materials_db,
    }
    for name, frame in exports.items():
        frame.to_csv(bi_dir / name, index=False, encoding="utf-8-sig")
    written["powerbi_dir"] = bi_dir

    result.prices.to_parquet(processed_dir / "prix.parquet")
    result.materials_db.to_parquet(processed_dir / "base_matieres.parquet")
    written["processed_dir"] = processed_dir

    if verbose:
        print(f"  note     : {brief_md}")
        print(f"  note HTML: {brief_html}")
        print(f"  BI       : {bi_dir} ({len(exports) + 3} tables)")
    return written


def run(
    settings_path: str = "config/settings.yaml",
    quick: bool = False,
    verbose: bool = True,
) -> tuple[PipelineResult, dict[str, Path]]:
    config = load_config(settings_path)
    result = run_pipeline(config, quick=quick, verbose=verbose)
    written = write_outputs(config, result, verbose=verbose)
    return result, written
