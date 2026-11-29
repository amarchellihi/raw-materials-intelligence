"""Collecte : format pivot, generateur, cache incrementiel, source publique."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from rmi.ingestion import (
    IndexStore,
    MarketDataSource,
    SourceError,
    SyntheticSource,
    TabularSource,
    WorldBankPinkSheetSource,
    build_source,
)
from rmi.ingestion.synthetic import SPECS

# --- format pivot -------------------------------------------------------

def _valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=3, freq="MS"),
            "index": ["aluminium"] * 3,
            "price": [2000.0, 2010.0, 2020.0],
        }
    )


def test_validate_normalises_and_sorts():
    frame = _valid_frame().iloc[::-1]
    frame["index"] = " ALUMINIUM "
    result = MarketDataSource.validate(frame)
    assert list(result["index"].unique()) == ["aluminium"]
    assert result["date"].is_monotonic_increasing


def test_validate_rejects_missing_columns():
    with pytest.raises(SourceError, match="Colonnes manquantes"):
        MarketDataSource.validate(_valid_frame().drop(columns="price"))


def test_validate_rejects_duplicate_pairs():
    frame = pd.concat([_valid_frame(), _valid_frame()], ignore_index=True)
    with pytest.raises(SourceError, match="double"):
        MarketDataSource.validate(frame)


def test_validate_rejects_non_positive_prices():
    frame = _valid_frame()
    frame.loc[1, "price"] = -5.0
    with pytest.raises(SourceError, match="negatifs"):
        MarketDataSource.validate(frame)


# --- generateur synthetique --------------------------------------------

def test_generator_is_deterministic():
    names = ["aluminium", "copper"]
    first = SyntheticSource(seed=99).fetch("2016-01", "2024-01", names)
    second = SyntheticSource(seed=99).fetch("2016-01", "2024-01", names)
    pd.testing.assert_frame_equal(first, second)


def test_generator_rejects_unknown_index():
    with pytest.raises(ValueError, match="non calibres"):
        SyntheticSource().fetch("2016-01", "2024-01", ["unobtainium"])


def test_generator_rejects_too_short_period():
    with pytest.raises(ValueError, match="trop courte"):
        SyntheticSource().fetch("2023-01", "2023-06", ["aluminium"])


def test_generator_hits_target_end_price(prices):
    for name in prices.columns:
        assert prices[name].iloc[-1] == pytest.approx(SPECS[name].end_price)


def test_generator_respects_target_volatility(prices):
    """La volatilite realisee doit rester proche de la cible.

    La tolerance est large (40 %) a dessein : sur 130 observations, la
    volatilite d'echantillon s'ecarte legitimement du parametre generateur,
    d'autant plus en presence de sauts. Ce test attrape une erreur de
    calibration d'un facteur deux, pas une fluctuation d'echantillon.
    """
    returns = np.log(prices).diff().dropna()
    for name in prices.columns:
        realised = returns[name].std() * np.sqrt(12)
        target = SPECS[name].annual_vol
        assert 0.6 * target <= realised <= 1.4 * target, name


def test_generator_produces_cross_correlation(prices):
    """Sans facteurs communs, le portefeuille paraitrait parfaitement diversifie."""
    returns = np.log(prices).diff().dropna()
    assert returns["aluminium"].corr(returns["copper"]) > 0.25
    assert returns["polypropylene"].corr(returns["electricity"]) > 0.25


def test_generator_paths_stay_in_plausible_range(prices):
    """Regression : facteur commun persistant injecte dans les rendements.

    Un facteur AR(1) a forte persistance utilise directement comme choc de
    rendement s'integre en tendance quasi deterministe. Avant correction, les
    trajectoires montaient d'un facteur 8 a 15 sur la periode et un indice
    affichait +1 600 % sur douze mois. Le correctif injecte la difference
    premiere du facteur, dont la somme cumulee est stationnaire.

    Les bornes sont differenciees par categorie, parce que les ordres de
    grandeur reels le sont : un metal de base varie d'un facteur 2 a 4 sur
    dix ans, l'electricite europeenne a reellement fait un facteur 13 entre
    2016 et 2022. Une borne unique serait soit trop laxiste pour les metaux,
    soit fausse pour l'energie.
    """
    energy = {"electricity"}
    for name in prices.columns:
        amplitude = prices[name].max() / prices[name].min()
        limit = 15.0 if name in energy else 6.0
        assert amplitude < limit, f"{name} : amplitude {amplitude:.1f}x"
        yearly = prices[name].iloc[-1] / prices[name].iloc[-13] - 1.0
        assert abs(yearly) < 1.5, f"{name} : {yearly:+.0%} sur 12 mois"


def test_generator_shows_volatility_clustering(prices):
    """La volatilite doit se regrouper, sinon la detection de regime est vaine.

    Le seuil est volontairement bas. En donnees **mensuelles**, l'auto-
    correlation des rendements absolus d'une matiere premiere se situe
    typiquement entre 0.05 et 0.25 ; le clustering marque que l'on associe
    aux series financieres s'observe en donnees journalieres. Exiger 0.4 ici
    reviendrait a tester une propriete que les donnees reelles n'ont pas.

    Le test porte sur la statistique **agregee** sur tout le panier, moins
    bruitee qu'une serie isolee, et verifie que la majorite des indices
    presentent le phenomene. La preuve fonctionnelle que ce clustering est
    exploitable est ailleurs : la prevision de volatilite par EWMA bat le
    modele naif (cf. `test_analytics.py`).
    """
    returns = np.log(prices).diff().dropna()
    standardised = returns.apply(lambda s: ((s - s.mean()) / s.std()).abs())

    pooled = pd.concat(
        [
            pd.DataFrame(
                {"current": standardised[name].to_numpy()[1:],
                 "previous": standardised[name].to_numpy()[:-1]}
            )
            for name in standardised.columns
        ]
    )
    assert pooled["current"].corr(pooled["previous"]) > 0.03

    positive = sum(
        1 for name in standardised.columns
        if standardised[name].autocorr(1) > 0
    )
    assert positive >= 6, f"seulement {positive}/10 indices avec clustering positif"


# --- cache ---------------------------------------------------------------

def test_store_empty_read_is_typed(tmp_path):
    """Regression : un cache vide en dtype object contamine la colonne prix.

    `pd.DataFrame(columns=[...])` cree des colonnes `object`. Concatenee aux
    donnees reelles, une telle table rendait `price` non numerique, et le
    pipeline echouait bien plus loin sur `np.log`, avec un message qui ne
    designait pas la cause.
    """
    store = IndexStore(tmp_path)
    empty = store.read()
    assert empty.empty
    assert empty["price"].dtype == np.float64


def test_store_upsert_is_incremental_and_keeps_latest(tmp_path):
    store = IndexStore(tmp_path)
    frame = _valid_frame()
    store.upsert(frame.iloc[:2])
    assert len(store.read()) == 2

    revised = frame.copy()
    revised.loc[0, "price"] = 1900.0          # revision du premier point
    merged = store.upsert(revised)

    assert len(merged) == 3
    assert not merged.duplicated(["date", "index"]).any()
    assert merged.sort_values("date")["price"].iloc[0] == 1900.0
    assert merged["price"].dtype == np.float64


def test_store_roundtrip_preserves_numeric_dtype(tmp_path):
    store = IndexStore(tmp_path)
    store.upsert(SyntheticSource(seed=1).fetch("2016-01", "2020-01", ["aluminium"]))
    reread = store.read()
    assert pd.api.types.is_numeric_dtype(reread["price"])
    assert np.isfinite(np.log(reread["price"].to_numpy())).all()


def test_store_coverage_reports_depth(tmp_path):
    store = IndexStore(tmp_path)
    store.upsert(SyntheticSource(seed=1).fetch("2016-01", "2020-01", ["aluminium", "copper"]))
    coverage = store.coverage()
    assert set(coverage["index"]) == {"aluminium", "copper"}
    assert (coverage["n_points"] == 49).all()


# --- sources fichier et publique ----------------------------------------

def test_tabular_source_reads_wide_csv(tmp_path):
    path = tmp_path / "indices.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=4, freq="MS"),
            "Alu": [2000, 2010, 2020, 2030],
            "Cu": [8000, 8100, 8200, 8300],
        }
    ).to_csv(path, index=False)

    source = TabularSource(path, column_map={"Alu": "aluminium", "Cu": "copper"})
    frame = source.fetch("2020-01", "2020-04", ["aluminium", "copper"])
    assert set(frame["index"]) == {"aluminium", "copper"}
    assert len(frame) == 8


def test_tabular_source_reports_missing_file(tmp_path):
    with pytest.raises(SourceError, match="introuvable"):
        TabularSource(tmp_path / "absent.csv").fetch("2020-01", "2020-04", ["aluminium"])


def test_tabular_source_reports_unmatched_columns(tmp_path):
    path = tmp_path / "indices.csv"
    pd.DataFrame({"date": ["2020-01-01"], "Inconnu": [1.0]}).to_csv(path, index=False)
    with pytest.raises(SourceError, match="correspondance"):
        TabularSource(path).fetch("2020-01", "2020-04", ["aluminium"])


def _pink_sheet_fixture() -> bytes:
    """Reproduit la mise en page du Pink Sheet : en-tete sur plusieurs lignes."""
    header = pd.DataFrame(
        [
            ["", "", "", ""],
            ["World Bank Commodity Price Data", "", "", ""],
            ["", "Aluminum", "Copper", "Nickel"],
            ["", "($/mt)", "($/mt)", "($/mt)"],
        ]
    )
    data = pd.DataFrame(
        [[f"2024M{month:02d}", 2300 + month, 8800 + month, 16000 + month]
         for month in range(1, 13)]
    )
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.concat([header, data], ignore_index=True).to_excel(
            writer, sheet_name="Monthly Prices", index=False, header=False
        )
    return buffer.getvalue()


def test_worldbank_parse_is_testable_without_network():
    """Le parsing est une fonction pure : il se teste sans acces reseau.

    C'est precisement pourquoi telechargement et parsing sont separes dans
    `WorldBankPinkSheetSource`.
    """
    source = WorldBankPinkSheetSource()
    frame = source.parse(_pink_sheet_fixture(), ["aluminium", "copper", "nickel"])
    assert set(frame["index"]) == {"aluminium", "copper", "nickel"}
    assert len(frame) == 36
    assert frame["date"].min() == pd.Timestamp("2024-01-01")


def test_worldbank_parse_fails_loudly_on_layout_change():
    """Un amont qui change de mise en page doit echouer, pas rendre une table vide."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"Periode": ["2024M01"], "Autre": [1.0]}).to_excel(
            writer, sheet_name="Monthly Prices", index=False
        )
    with pytest.raises(SourceError, match="en-tete|couverte"):
        WorldBankPinkSheetSource().parse(buffer.getvalue(), ["aluminium"])


def test_worldbank_reports_coverage_gap():
    """Le Pink Sheet ne couvre pas les polymeres : cela doit etre explicite."""
    gap = WorldBankPinkSheetSource().coverage_gap(["aluminium", "abs", "glass"])
    assert gap == ["abs", "glass"]


# --- fabrique ------------------------------------------------------------

def test_build_source_dispatches_on_config():
    assert isinstance(build_source({"source": "synthetic"}), SyntheticSource)
    assert isinstance(
        build_source({"source": "csv", "csv_path": "x.csv"}), TabularSource
    )
    assert isinstance(
        build_source({"source": "worldbank"}), WorldBankPinkSheetSource
    )


def test_build_source_rejects_unknown_kind():
    with pytest.raises(SourceError, match="Source inconnue"):
        build_source({"source": "bloomberg"})
