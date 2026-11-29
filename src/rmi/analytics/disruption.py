"""Detection de ruptures, de derives et d'anomalies ponctuelles.

Trois mecanismes complementaires, parce qu'ils ne detectent pas la meme chose
et qu'un acheteur n'y reagit pas de la meme maniere :

- **Rupture de regime** (PELT) : le rendement moyen a change durablement. Vue
  retrospective, utile pour dater un changement de marche et renegocier une
  reference de prix.
- **Derive cumulee** (CUSUM) : le prix s'ecarte lentement mais systematiquement
  de sa reference. Detecte des glissements qu'aucun mois pris isolement ne
  rend visible - typiquement ce qui erode une marge sans declencher d'alerte.
- **Anomalie ponctuelle** (z-score) : le dernier mouvement est hors norme. Vue
  temps reel, c'est elle qui declenche une alerte immediate.

Une note sur la causalite : PELT est un algorithme hors ligne, qui revoit tout
l'historique a chaque execution et peut donc redater une rupture passee. Il
est utilise ici pour le diagnostic, jamais comme variable de prevision - ce
serait une fuite d'information directe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import ruptures as rpt

from .features import log_returns


def detect_changepoints(
    prices: pd.Series,
    penalty: float = 1.2,
    min_size: int = 6,
    model: str = "rbf",
) -> list[pd.Timestamp]:
    """Dates de rupture de regime, par segmentation PELT a noyau.

    Choix du cout
    -------------
    Le cout L2 usuel ne detecte que des ruptures de **moyenne**. Applique aux
    log-rendements d'une matiere premiere, il ne trouve a peu pres rien : le
    rendement moyen mensuel est proche de zero et stable, alors que ce qui
    change reellement de regime, c'est la **dispersion**. Mesure sur ce jeu de
    donnees, L2 ne renvoyait aucune rupture pour toute penalite superieure a 5,
    soit une fonctionnalite morte.

    Le cout a noyau (`rbf`) compare les distributions de part et d'autre d'une
    date candidate, et capte donc aussi bien un changement de moyenne qu'un
    changement de volatilite. C'est ce qui correspond a la question de
    l'acheteur : << le marche a-t-il change de nature ? >>, pas seulement
    << la tendance a-t-elle change de signe ? >>.

    Le signal est standardise au prealable pour qu'une penalite unique soit
    comparable entre matieres de volatilites tres differentes. `min_size = 6`
    impose des segments d'au moins six mois : en dessous, l'algorithme isole
    des episodes trop courts pour etre exploitables par un acheteur.
    """
    returns = log_returns(prices).dropna()
    if len(returns) < 3 * min_size:
        return []

    sigma = returns.std()
    if not sigma or np.isnan(sigma):
        return []
    signal = ((returns - returns.mean()) / sigma).to_numpy().reshape(-1, 1)

    algorithm = rpt.Pelt(model=model, min_size=min_size, jump=1).fit(signal)
    breakpoints = algorithm.predict(pen=penalty)

    # PELT renvoie la longueur du signal comme derniere borne : ce n'est pas
    # une rupture, on l'ecarte.
    return [returns.index[b] for b in breakpoints if 0 < b < len(returns)]


def cusum(
    prices: pd.Series,
    threshold: float = 4.0,
    drift: float = 0.5,
) -> pd.DataFrame:
    """CUSUM tabulaire bilateral sur les rendements standardises.

    `drift` est la tolerance : on n'accumule que la part du mouvement qui
    depasse une demi-unite d'ecart-type, ce qui evite qu'un bruit centre
    finisse par franchir le seuil mecaniquement. `threshold` est exprime en
    ecarts-types cumules.
    """
    returns = log_returns(prices).dropna()
    if returns.empty:
        return pd.DataFrame(columns=["date", "direction", "cusum"])

    sigma = returns.std()
    if not sigma or np.isnan(sigma):
        return pd.DataFrame(columns=["date", "direction", "cusum"])
    standardised = (returns - returns.mean()) / sigma

    high = low = 0.0
    events: list[dict[str, object]] = []
    for date, value in standardised.items():
        high = max(0.0, high + value - drift)
        low = min(0.0, low + value + drift)
        if high > threshold:
            events.append({"date": date, "direction": "up", "cusum": high})
            high = 0.0          # remise a zero apres signalement
        elif low < -threshold:
            events.append({"date": date, "direction": "down", "cusum": low})
            low = 0.0
    return pd.DataFrame(events)


def detect_anomalies(prices: pd.Series, z_threshold: float = 2.75, lookback: int = 36) -> pd.DataFrame:
    """Mouvements mensuels hors norme, en z-score glissant causal.

    La moyenne et l'ecart-type sont calcules sur la fenetre precedente et
    decales : le point evalue ne participe pas a sa propre statistique.
    """
    returns = log_returns(prices).dropna()
    rolling = returns.rolling(lookback, min_periods=12)
    mean = rolling.mean().shift(1)
    sigma = rolling.std().shift(1)
    z = (returns - mean) / sigma

    flagged = z[z.abs() > z_threshold].dropna()
    return pd.DataFrame(
        {
            "date": flagged.index,
            "z_score": flagged.to_numpy(),
            "return": returns.loc[flagged.index].to_numpy(),
        }
    )


def disruption_events(
    wide: pd.DataFrame,
    config: dict[str, object] | None = None,
) -> pd.DataFrame:
    """Table unifiee des evenements detectes, tous indices et tous mecanismes."""
    config = config or {}
    penalty = float(config.get("pelt_penalty", 1.2))
    min_size = int(config.get("min_segment_size", 6))
    model = str(config.get("pelt_model", "rbf"))
    cusum_threshold = float(config.get("cusum_threshold", 4.0))
    cusum_drift = float(config.get("cusum_drift", 0.5))
    z_threshold = float(config.get("anomaly_z_threshold", 2.75))

    records: list[dict[str, object]] = []
    for name in wide.columns:
        prices = wide[name].dropna()
        returns = log_returns(prices)

        for date in detect_changepoints(
            prices, penalty=penalty, min_size=min_size, model=model
        ):
            after = returns.loc[date:].head(6).mean()
            before = returns.loc[:date].tail(6).mean()
            records.append(
                {
                    "index": name,
                    "date": date,
                    "type": "regime_shift",
                    "magnitude": float(after - before),
                    "direction": "up" if after >= before else "down",
                    "detail": "rendement moyen 6m apres vs 6m avant",
                }
            )

        for _, event in cusum(prices, threshold=cusum_threshold, drift=cusum_drift).iterrows():
            records.append(
                {
                    "index": name,
                    "date": event["date"],
                    "type": "cumulative_drift",
                    "magnitude": float(event["cusum"]),
                    "direction": event["direction"],
                    "detail": "CUSUM en ecarts-types cumules",
                }
            )

        for _, event in detect_anomalies(prices, z_threshold=z_threshold).iterrows():
            records.append(
                {
                    "index": name,
                    "date": event["date"],
                    "type": "price_anomaly",
                    "magnitude": float(event["return"]),
                    "direction": "up" if event["return"] >= 0 else "down",
                    "detail": f"z-score {event['z_score']:+.2f}",
                }
            )

    if not records:
        return pd.DataFrame(
            columns=["index", "date", "type", "magnitude", "direction", "detail"]
        )
    return (
        pd.DataFrame(records)
        .sort_values(["date", "index"], ascending=[False, True])
        .reset_index(drop=True)
    )
