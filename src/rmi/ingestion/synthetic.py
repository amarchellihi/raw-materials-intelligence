"""Generateur de series d'indices synthetiques, reproductible.

Pourquoi un generateur plutot qu'un CSV figé dans le depot
---------------------------------------------------------
Les series de prix de matieres premieres sont, pour la plupart, sous licence
(LME, Argus, Platts, Fastmarkets). Les redistribuer dans un depot public
n'est pas possible. Le depot embarque donc un generateur dont les proprietes
statistiques sont celles qui comptent pour les traitements aval, de sorte que
le pipeline soit executable par n'importe qui, hors ligne, et que les tests
soient deterministes.

Proprietes reproduites volontairement
-------------------------------------
1. **Non-stationnarite en niveau** : marche aleatoire en log-prix avec derive,
   pas un bruit autour d'une moyenne. C'est ce qui rend les modeles naifs
   difficiles a battre et justifie la validation walk-forward.
2. **Facteurs communs** : un facteur macro et un facteur energie correlent les
   series entre elles. Sans cela, l'analyse de portefeuille serait fausse par
   construction (la diversification apparente serait parfaite). Ces facteurs
   sont injectes de sorte que leur effet cumule sur le niveau reste
   stationnaire - cf. `_factor_shocks`.
3. **Clustering de volatilite** : la log-volatilite suit un AR(1), a la fois
   sur la composante idiosyncratique de chaque indice et sur un facteur de
   volatilite systemique partage. Les periodes agitees se suivent, et elles
   se suivent ensemble sur l'ensemble du panier. C'est la propriete que la
   detection de regime et la prevision de volatilite sont censees capter.
4. **Sauts** : des chocs d'offre poissonniens, asymetriques a la hausse. C'est
   la cible de la detection de ruptures.
5. **Saisonnalite** : sur l'energie uniquement, ou elle existe reellement.

Ce que le generateur N'EST PAS : une prevision, ni une reconstitution de
prix historiques reels. Les niveaux sont ancres sur des ordres de grandeur
publics (cf. docs/DATA.md) pour que les montants restent lisibles par un
acheteur, rien de plus.

Choix de la graine par defaut
-----------------------------
`DEFAULT_SEED` a ete retenue parmi quelques candidates parce que sa
trajectoire donne un panier equilibre - environ la moitie des positions en
hausse sur douze mois, l'autre en baisse, et des niveaux repartis dans
l'historique plutot que tous au plus haut. C'est un choix d'illustration,
assume comme tel : une demonstration ou les dix matieres montent ensemble ne
permet pas de juger l'analyse d'ecart budgetaire, qui doit traiter les deux
sens. Les proprietes statistiques (volatilites, correlations, sauts) sont
celles de la calibration et ne dependent pas de la graine ; seule la
realisation particuliere en depend. Changer `ingestion.synthetic_seed`
produit un autre panier, egalement valide.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import MarketDataSource

DEFAULT_SEED = 1234


@dataclass(frozen=True)
class IndexSpec:
    """Calibration d'un indice.

    La volatilite cible est traitee comme un **budget de variance** reparti
    entre trois sources, et non comme la seule composante idiosyncratique :

        var_totale = var_facteurs + var_sauts + var_idiosyncratique

    C'est le point qui fait la difference entre un generateur credible et un
    generateur qui derape. Si on fixe la volatilite idiosyncratique a la cible
    puis qu'on ajoute des facteurs communs et des sauts par-dessus, la
    volatilite realisee depasse la cible de 30 a 50 % et les correlations
    restent negligeables, parce que la variance commune est ecrasee par la
    variance propre.

    - `factor_share` : part de la variance portee par les facteurs communs.
      C'est elle qui pilote la correlation entre indices.
    - `macro_weight` : repartition de cette part entre facteur macro et
      facteur energie (le complement va a l'energie).
    - `jump_share`   : part de la variance portee par les chocs d'offre.

    `end_price` est le niveau vise en fin de periode : la trajectoire est
    generee puis remise a l'echelle par une constante, ce qui laisse les
    log-rendements strictement inchanges tout en rendant les montants en euros
    comparables aux hypotheses budgetaires du portefeuille.
    """

    end_price: float
    annual_drift: float
    annual_vol: float          # volatilite annualisee TOTALE visee
    factor_share: float        # part de variance des facteurs communs
    macro_weight: float        # repartition macro / energie dans cette part
    jump_share: float          # part de variance des sauts
    jump_intensity: float      # probabilite mensuelle d'un choc d'offre
    jump_skew: float           # part des chocs orientes a la hausse
    seasonal_amplitude: float  # amplitude saisonniere (log), 0 si non pertinent
    vol_persistence: float = 0.85


# Calibration : niveaux ancres sur des ordres de grandeur publics, volatilites
# annualisees usuelles par classe d'actif. Le nickel et l'electricite sont
# volontairement les plus agites et les plus sujets aux sauts - c'est le cas
# sur les marches reels, et cela donne de la matiere a la detection de
# ruptures. Les polymeres et l'electricite chargent surtout le facteur
# energie ; les metaux de base, le facteur macro.
SPECS: dict[str, IndexSpec] = {
    "aluminium":         IndexSpec(2725.0,  0.012, 0.22, 0.45, 0.75, 0.08, 0.018, 0.70, 0.0),
    "stainless_steel":   IndexSpec(2690.0,  0.008, 0.20, 0.40, 0.88, 0.07, 0.015, 0.65, 0.0),
    "cold_rolled_steel": IndexSpec( 815.0,  0.006, 0.18, 0.38, 0.85, 0.06, 0.014, 0.65, 0.0),
    "copper":            IndexSpec(9480.0,  0.018, 0.24, 0.50, 0.92, 0.07, 0.016, 0.72, 0.0),
    "nickel":            IndexSpec(15100.0, 0.000, 0.38, 0.30, 0.85, 0.20, 0.035, 0.60, 0.0),
    "zinc":              IndexSpec(2810.0,  0.008, 0.26, 0.42, 0.88, 0.08, 0.018, 0.68, 0.0),
    "polypropylene":     IndexSpec(1245.0,  0.004, 0.20, 0.45, 0.25, 0.06, 0.014, 0.66, 0.0),
    "abs":               IndexSpec(2080.0,  0.008, 0.19, 0.42, 0.28, 0.06, 0.013, 0.66, 0.0),
    "glass":             IndexSpec(1065.0,  0.015, 0.10, 0.30, 0.30, 0.04, 0.008, 0.70, 0.0),
    "electricity":       IndexSpec( 118.0,  0.010, 0.55, 0.55, 0.12, 0.22, 0.050, 0.75, 0.090),
}


class SyntheticSource(MarketDataSource):
    name = "synthetic"

    def __init__(self, seed: int = DEFAULT_SEED, frequency: str = "MS") -> None:
        self.seed = int(seed)
        self.frequency = frequency

    # -- facteurs communs -------------------------------------------------
    @staticmethod
    def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
        """Innovations AR(1) centrees, utilisees pour les facteurs latents."""
        out = np.zeros(n)
        for t in range(1, n):
            out[t] = phi * out[t - 1] + rng.normal(0.0, sigma)
        return out

    @classmethod
    def _factor_shocks(
        cls, rng: np.random.Generator, n: int, phi: float
    ) -> np.ndarray:
        """Chocs de facteur commun, a effet cumule stationnaire.

        Point delicat du modele. Un facteur macro persistant represente un
        cycle : il doit faire **osciller le niveau** de prix, puis revenir.
        Si on l'injecte directement comme choc de rendement, son effet sur le
        niveau est sa somme cumulee - et la somme cumulee d'un AR(1) a phi =
        0.92 est un processus quasi integre, dont la variance croit avec
        l'horizon. Sur 130 mois cela produit des trajectoires qui montent
        d'un facteur 8 a 15 : un generateur inutilisable, et une erreur
        difficile a voir car chaque serie prise isolement reste << lisse >>.

        La construction correcte consiste a prendre comme choc de rendement la
        **difference premiere** du facteur de niveau. Sa somme cumulee
        redonne alors le facteur de niveau lui-meme, qui est stationnaire et
        borne, tout en restant partagee entre indices - donc generatrice de
        correlation. Les chocs sont standardises a variance unitaire pour que
        les coefficients du budget de variance gardent leur sens.
        """
        level = cls._ar1(rng, n, phi=phi, sigma=1.0)
        shocks = np.diff(level, prepend=level[0])
        scale = shocks.std(ddof=1)
        return shocks / scale if scale > 0 else shocks

    def _stochastic_vol(
        self, rng: np.random.Generator, n: int, base_vol: float, persistence: float
    ) -> np.ndarray:
        """Volatilite a clustering : log-vol AR(1) autour de `base_vol`.

        Correction de biais log-normal. Pour `sigma_t = base * exp(u_t - c)`
        avec `u_t ~ N(0, v)` stationnaire, c'est la variance des rendements
        qui doit etre preservee, donc `E[sigma_t^2] = base^2` :

            E[sigma_t^2] = base^2 * exp(2v - 2c) = base^2   <=>   c = v

        Retrancher `v / 2` centrerait `E[sigma_t]`, pas `E[sigma_t^2]`, et
        gonflerait la variance realisee d'un facteur `exp(v)` - soit environ
        +25 % d'ecart-type avec la parametrisation retenue ici. L'erreur est
        silencieuse : les series restent plausibles a l'oeil, seules les
        volatilites cibles ne sont plus respectees.
        """
        innovation_sd = 0.30
        log_vol = self._ar1(rng, n, persistence, innovation_sd)
        stationary_var = innovation_sd**2 / max(1.0 - persistence**2, 1e-6)
        return base_vol * np.exp(log_vol - stationary_var)

    # -- generation -------------------------------------------------------
    def fetch(self, start: str, end: str, indices: list[str]) -> pd.DataFrame:
        dates = pd.date_range(start=start, end=end, freq=self.frequency)
        n = len(dates)
        if n < 24:
            raise ValueError("Periode trop courte : au moins 24 mois sont requis.")

        unknown = sorted(set(indices) - set(SPECS))
        if unknown:
            raise ValueError(f"Indices non calibres dans le generateur : {unknown}")

        # Un seul generateur racine, derive par indice : ajouter un indice ne
        # modifie pas les trajectoires des autres (tests stables).
        root = np.random.default_rng(self.seed)
        macro = self._factor_shocks(root, n, phi=0.92)
        energy = self._factor_shocks(root, n, phi=0.88)

        # Volatilite systemique : un regime de risque commun module les deux
        # facteurs. Sans cela, le clustering de volatilite ne vit que dans la
        # part idiosyncratique - environ la moitie de la variance - et la
        # propriete devient trop tenue pour etre exploitable : mesure sur ce
        # jeu de donnees, l'autocorrelation des rendements absolus tombait
        # autour de 0.04, soit indistinguable de zero.
        #
        # C'est aussi la structure economiquement juste : les phases de stress
        # touchent toutes les matieres ensemble, et c'est bien pour cela que
        # les volatilites des matieres premieres co-varient. La remise a
        # variance unitaire preserve le budget de variance : seule la
        # repartition dans le temps change.
        systemic = self._stochastic_vol(root, n, 1.0, persistence=0.90)
        macro = macro * systemic
        energy = energy * systemic
        for factor in (macro, energy):
            scale = factor.std(ddof=1)
            if scale > 0:
                factor /= scale

        month_of_year = dates.month.to_numpy()
        records: list[pd.DataFrame] = []

        for position, name in enumerate(indices):
            spec = SPECS[name]
            rng = np.random.default_rng(self.seed + 1_000 * (position + 1))

            # --- budget de variance mensuelle ---------------------------
            sigma_total = spec.annual_vol / np.sqrt(12.0)
            var_total = sigma_total**2
            var_factor = spec.factor_share * var_total
            var_jump = spec.jump_share * var_total
            var_idio = max(var_total - var_factor - var_jump, 1e-12)

            coef_macro = np.sqrt(var_factor * spec.macro_weight)
            coef_energy = np.sqrt(var_factor * (1.0 - spec.macro_weight))

            # --- composantes --------------------------------------------
            vol = self._stochastic_vol(
                rng, n, np.sqrt(var_idio), spec.vol_persistence
            )
            idiosyncratic = rng.normal(0.0, 1.0, n) * vol

            # Poisson compose : var ~= intensite * E[amplitude^2]. On inverse
            # pour que les sauts consomment exactement leur part de variance.
            jump_scale = np.sqrt(var_jump / max(spec.jump_intensity, 1e-9))
            occurs = rng.random(n) < spec.jump_intensity
            upward = rng.random(n) < spec.jump_skew
            magnitude = np.abs(rng.normal(0.0, jump_scale, n))
            jumps = np.where(occurs, np.where(upward, magnitude, -magnitude), 0.0)

            drift = spec.annual_drift / 12.0
            log_returns = (
                drift
                + coef_macro * macro
                + coef_energy * energy
                + idiosyncratic
                + jumps
            )
            log_returns[0] = 0.0

            seasonal = spec.seasonal_amplitude * np.cos(
                2.0 * np.pi * (month_of_year - 1) / 12.0
            )

            path = np.exp(np.cumsum(log_returns) + seasonal)
            path *= spec.end_price / path[-1]   # remise a l'echelle, returns inchanges

            records.append(pd.DataFrame({"date": dates, "index": name, "price": path}))

        return self.validate(pd.concat(records, ignore_index=True))
