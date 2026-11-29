"""Extraction, formatage et rapprochement des nombres.

Module partage par `facts.py` (qui construit la liste blanche des valeurs
citables) et `llm.py` (qui verifie le texte produit). Isole ici pour eviter un
cycle d'imports entre les deux.

Trois pieges regles dans ce module, tous decouverts en observant des
violations qui n'auraient pas du exister sur une note generee par gabarit a
partir des faits eux-memes :

1. **Alternation de motif.** Une branche << virgule decimale >> placee avant
   une branche << point decimal >> capture le prefixe entier de << 35.8 >> et
   laisse << 8 >> comme nombre distinct. Un seul motif, sans alternation.
2. **Dates ISO.** << 2026-10 >> produit un faux nombre -10. Les dates sont
   masquees avant extraction.
3. **Chiffres dans les mots.** Le << 2 >> de << ktCO2e >> ou de << CO2 >>, le
   << 1 >> de << Nickel classe 1 >>, le << 10 >> de << P10 >> ne sont pas des
   grandeurs. Un chiffre colle a des lettres est ignore ; les chiffres
   presents dans les libelles des faits sont ajoutes a la liste blanche.

Sans ces trois corrections, la verification remontait 62 violations sur 78
nombres - un controle qui crie en permanence est un controle que personne ne
lit, donc un controle inutile.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Tolerance de rapprochement, par echelle. Une tolerance unique ne fonctionne
# pas : trop serree, elle signale a tort un arrondi a la decimale ; trop
# large, elle laisse passer << 2030 >> pour << 2027 >>, alors qu'une annee de
# montee en charge CBAM fausse change la conclusion.
RELATIVE_TOLERANCE = 0.005
SMALL_VALUE_TOLERANCE = 5e-4      # sous 1 : skills, ratios
INTEGER_TOLERANCE = 0.01          # entiers (annees, pourcentages) : quasi exact
MINIMUM_TOLERANCE = 0.051         # absorbe un arrondi a la premiere decimale
INTEGER_EXACT_BELOW = 10_000

# Un seul motif. La garde arriere `(?<![A-Za-z\d])` et la garde avant
# `(?![A-Za-z])` ecartent les chiffres soudes a des lettres. La garde arriere
# inclut les chiffres, sinon << P10 >> perd son 1 (precede d'une lettre) mais
# livre un 0 (precede d'un chiffre) - un faux nombre de plus.
# Les milliers sont groupes par trois, separes par une espace ordinaire,
# insecable ou fine insecable.
_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z\d])[-+]?\d+(?:[   ]\d{3})*(?:[.,]\d+)?(?![A-Za-z])"
)
_DATE_PATTERN = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?\b")
_THOUSANDS = re.compile(r"[   ]")


def format_fr(value: float, decimals: int = 1) -> str:
    """Formate un nombre a la francaise : virgule decimale, milliers espaces.

    Utilise par le gabarit de redaction, qui sert ainsi de test permanent de
    l'extracteur : si formatage et extraction divergent, la note produite par
    gabarit remonte des violations alors qu'elle est batie sur les faits.
    """
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", " ").replace(".", ",")


def extract_numbers(text: str) -> list[float]:
    """Extrait les grandeurs numeriques d'un texte en notation francaise."""
    masked = _DATE_PATTERN.sub(" ", text)
    values: list[float] = []
    for match in _NUMBER_PATTERN.finditer(masked):
        cleaned = _THOUSANDS.sub("", match.group(0)).replace(",", ".").rstrip(".")
        if not cleaned or cleaned in {"-", "+"}:
            continue
        try:
            values.append(float(cleaned))
        except ValueError:
            continue
    return values


def tolerance(allowed: float) -> float:
    """Tolerance de rapprochement adaptee a l'echelle de la valeur attendue."""
    magnitude = abs(allowed)
    if magnitude < 1.0:
        return SMALL_VALUE_TOLERANCE
    if float(allowed).is_integer() and magnitude < INTEGER_EXACT_BELOW:
        return INTEGER_TOLERANCE
    return max(MINIMUM_TOLERANCE, RELATIVE_TOLERANCE * magnitude)


def collect_numbers(node: Any) -> set[float]:
    """Toutes les valeurs citables d'une structure imbriquee.

    Parcourt les nombres, mais aussi les **chaines** : un libelle comme
    << Acier inoxydable 304 >> ou << Nickel classe 1 >> contient des chiffres
    que le redacteur reproduit legitimement.
    """
    collected: set[float] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                walk(item)
        elif isinstance(value, bool):
            return
        elif isinstance(value, (int, float)):
            numeric = float(value)
            if numeric == numeric:   # ecarte NaN sans dependre de pandas
                collected.add(numeric)
        elif isinstance(value, str):
            collected.update(extract_numbers(value))

    walk(node)
    return collected


@dataclass
class VerificationReport:
    checked: int
    violations: list[float] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations


def verify_numbers(text: str, whitelist: set[float]) -> VerificationReport:
    """Verifie que tout nombre du texte correspond a un fait du pack."""
    candidates = extract_numbers(text)
    violations = [
        value
        for value in candidates
        if not any(abs(value - allowed) <= tolerance(allowed) for allowed in whitelist)
    ]
    return VerificationReport(checked=len(candidates), violations=violations)
