"""Mise en forme de la note : Markdown et HTML autonome.

Deux sorties a partir des memes faits. Le Markdown sert au suivi en depot et
au copier-coller dans un courriel ; le HTML est autonome (aucune ressource
externe) pour pouvoir etre envoye en piece jointe ou archive tel quel.

Les tableaux sont rendus a partir des faits deja arrondis, jamais recalcules
a l'affichage : un chiffre qui differerait entre la note et le tableau
detruirait la confiance dans l'ensemble du document.
"""

from __future__ import annotations

from datetime import datetime, timezone

from jinja2 import Template

from .facts import FactPack
from .llm import Brief

MARKDOWN_TEMPLATE = Template(
    """# Note de synthese - Achats matieres premieres

**Arrete au** {{ pack.as_of }} | **Horizon** {{ pack.horizon_months }} mois | \
**Redaction** {{ brief.provider }}{% if brief.fell_back %} (repli gabarit){% endif %}

{{ brief.text }}

---

## Alertes

{% if pack.alerts %}| Matiere | Severite | Ecart (M EUR) | Ecart prix vs budget | Couverture | Declencheurs | Action |
|---|---|---:|---:|---:|---|---|
{% for a in pack.alerts %}| {{ a.label }} | {{ a.severity }} | {{ a.budget_impact_meur }} | \
{{ a.price_gap_pct }} % | {{ a.hedge_ratio_pct }} % | {{ a.triggers }} | {{ a.recommendation }} |
{% endfor %}{% else %}Aucune alerte declenchee sur la periode.
{% endif %}

## Scenarios

| Scenario | Ecart net (M EUR) |
|---|---:|
{% for s in pack.scenarios %}| {{ s.label }} | {{ s.net_variance_meur }} |
{% endfor %}

## Distribution de l'ecart a l'horizon

| Quantile | Ecart net (M EUR) |
|---|---:|
| Decile bas (P10) | {{ pack.risk.p10_meur }} |
| Mediane (P50) | {{ pack.risk.p50_meur }} |
| Decile haut (P90) | {{ pack.risk.p90_meur }} |

Elargissement de la fourchette du a la correlation entre matieres : \
{{ pack.risk.correlation_uplift_pct }} %.

## Carbone et CBAM

| Indicateur | Valeur |
|---|---:|
| Empreinte incorporee | {{ pack.carbon.footprint_ktco2e }} ktCO2e |
| Cout CBAM {{ pack.carbon.cbam_year }} | {{ pack.carbon.cbam_cost_year_meur }} M EUR |
| Cout CBAM a pleine montee en charge | {{ pack.carbon.cbam_cost_full_meur }} M EUR |
{% if pack.carbon.best_abatement_cost_eur_per_tco2 is not none %}\
| Abattement le moins couteux (aluminium) | \
{{ pack.carbon.best_abatement_cost_eur_per_tco2 }} EUR/tCO2e \
({{ pack.carbon.best_abatement_route }}) |
{% endif %}

## Fiabilite des modeles

| Indicateur | Valeur | Lecture |
|---|---:|---|
| Skill prevision de prix vs marche aleatoire | \
{{ pack.model_quality.price_skill_vs_random_walk }} | \
Un skill nul ou negatif signifie que le niveau de prix n'est pas previsible a cet \
horizon. Les scenarios sont des hypotheses, pas des anticipations. |
| Skill prevision de volatilite vs modele naif | \
{{ pack.model_quality.volatility_skill_vs_naive }} | \
Positif : le risque est partiellement previsible. C'est la grandeur sur laquelle \
ce systeme apporte de l'information. |

## Controle de la redaction

Nombres verifies : {{ brief.verification.checked }}. \
Nombres sans correspondance dans les faits calcules : \
{{ brief.verification.violations | length }}.
{% if brief.verification.violations %}\
Valeurs signalees : {{ brief.verification.violations | join(', ') }}.
{% endif %}

---

*Donnees de demonstration - voir `docs/DATA.md`. Genere le \
{{ generated_at }}.*
"""
)

HTML_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Note de synthese - Achats matieres premieres - {{ pack.as_of }}</title>
<style>
  :root { --ink:#17202a; --muted:#5b6b7c; --line:#dfe6ec; --accent:#0f4c75;
          --warn:#a8420a; --good:#1b6b3a; --bg:#f7f9fb; }
  * { box-sizing:border-box; }
  body { margin:0; padding:2.5rem 1.25rem; background:var(--bg); color:var(--ink);
         font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
  main { max-width:62rem; margin:0 auto; background:#fff; padding:2.5rem 3rem;
         border:1px solid var(--line); border-radius:4px; }
  h1 { font-size:1.6rem; margin:0 0 .25rem; letter-spacing:-.01em; }
  h2 { font-size:1.1rem; margin:2.25rem 0 .75rem; padding-bottom:.35rem;
       border-bottom:2px solid var(--accent); color:var(--accent); }
  .meta { color:var(--muted); font-size:.875rem; margin-bottom:2rem; }
  .meta strong { color:var(--ink); }
  .brief p { margin:0 0 1rem; }
  table { width:100%; border-collapse:collapse; font-size:.9rem; margin:.5rem 0 1rem; }
  th,td { padding:.55rem .7rem; border-bottom:1px solid var(--line); text-align:left;
          vertical-align:top; }
  th { background:#f0f4f8; font-weight:600; font-size:.8rem; text-transform:uppercase;
       letter-spacing:.03em; color:var(--muted); }
  td.num,th.num { text-align:right; font-variant-numeric:tabular-nums; }
  .sev-critique { color:#fff; background:var(--warn); }
  .sev-elevee { color:var(--warn); font-weight:600; }
  .sev-moderee { color:var(--muted); }
  .pill { display:inline-block; padding:.1rem .5rem; border-radius:999px; font-size:.75rem; }
  .neg { color:var(--good); }
  .pos { color:var(--warn); }
  .note { background:#f0f4f8; border-left:3px solid var(--accent); padding:.85rem 1.1rem;
          font-size:.875rem; margin:1rem 0; }
  .ok { color:var(--good); font-weight:600; }
  .bad { color:var(--warn); font-weight:600; }
  footer { color:var(--muted); font-size:.8rem; margin-top:2.5rem; padding-top:1rem;
           border-top:1px solid var(--line); }
</style>
</head>
<body>
<main>
  <h1>Note de synthese &mdash; Achats matieres premieres</h1>
  <p class="meta">
    Arrete au <strong>{{ pack.as_of }}</strong> &middot;
    Horizon <strong>{{ pack.horizon_months }} mois</strong> &middot;
    Redaction <strong>{{ brief.provider }}</strong>{% if brief.fell_back %}
    (repli gabarit){% endif %}
  </p>

  <div class="brief">
    {% for paragraph in brief_paragraphs %}<p>{{ paragraph }}</p>{% endfor %}
  </div>

  <h2>Alertes</h2>
  {% if pack.alerts %}
  <table>
    <thead><tr>
      <th>Matiere</th><th>Severite</th><th class="num">Ecart (M EUR)</th>
      <th class="num">Prix vs budget</th><th class="num">Couverture</th>
      <th>Declencheurs</th><th>Action</th>
    </tr></thead>
    <tbody>
    {% for a in pack.alerts %}
      <tr>
        <td>{{ a.label }}</td>
        <td><span class="pill sev-{{ a.severity }}">{{ a.severity }}</span></td>
        <td class="num {% if a.budget_impact_meur > 0 %}pos{% else %}neg{% endif %}">
          {{ a.budget_impact_meur }}</td>
        <td class="num">{{ a.price_gap_pct }} %</td>
        <td class="num">{{ a.hedge_ratio_pct }} %</td>
        <td>{{ a.triggers }}</td>
        <td>{{ a.recommendation }}</td>
      </tr>
    {% endfor %}
    </tbody>
  </table>
  {% else %}<p>Aucune alerte declenchee sur la periode.</p>{% endif %}

  <h2>Scenarios &laquo; What if ? &raquo;</h2>
  <table>
    <thead><tr><th>Scenario</th><th class="num">Ecart net (M EUR)</th></tr></thead>
    <tbody>
    {% for s in pack.scenarios %}
      <tr><td>{{ s.label }}</td>
      <td class="num {% if s.net_variance_meur > 0 %}pos{% else %}neg{% endif %}">
        {{ s.net_variance_meur }}</td></tr>
    {% endfor %}
    </tbody>
  </table>

  <h2>Distribution de l'ecart a l'horizon</h2>
  <table>
    <thead><tr><th>Quantile</th><th class="num">Ecart net (M EUR)</th></tr></thead>
    <tbody>
      <tr><td>Decile bas (P10)</td><td class="num">{{ pack.risk.p10_meur }}</td></tr>
      <tr><td>Mediane (P50)</td><td class="num">{{ pack.risk.p50_meur }}</td></tr>
      <tr><td>Decile haut (P90)</td><td class="num">{{ pack.risk.p90_meur }}</td></tr>
    </tbody>
  </table>
  <div class="note">
    La prise en compte de la correlation entre matieres elargit la fourchette
    P10&ndash;P90 de <strong>{{ pack.risk.correlation_uplift_pct }} %</strong> par
    rapport a une hypothese d'independance. Ignorer cette correlation conduirait
    a sous-provisionner le risque du panier.
  </div>

  <h2>Carbone et CBAM</h2>
  <table>
    <thead><tr><th>Indicateur</th><th class="num">Valeur</th></tr></thead>
    <tbody>
      <tr><td>Empreinte incorporee du panier</td>
          <td class="num">{{ pack.carbon.footprint_ktco2e }} ktCO2e</td></tr>
      <tr><td>Premier poste d'empreinte</td>
          <td class="num">{{ pack.carbon.largest_footprint_material }}
          ({{ pack.carbon.largest_footprint_share_pct }} %)</td></tr>
      <tr><td>Cout CBAM {{ pack.carbon.cbam_year }}</td>
          <td class="num">{{ pack.carbon.cbam_cost_year_meur }} M EUR</td></tr>
      <tr><td>Cout CBAM a pleine montee en charge</td>
          <td class="num">{{ pack.carbon.cbam_cost_full_meur }} M EUR</td></tr>
    {% if pack.carbon.best_abatement_cost_eur_per_tco2 is not none %}
      <tr><td>Abattement le moins couteux (aluminium)</td>
          <td class="num">{{ pack.carbon.best_abatement_cost_eur_per_tco2 }} EUR/tCO2e
          &mdash; {{ pack.carbon.best_abatement_route }}</td></tr>
    {% endif %}
    </tbody>
  </table>

  <h2>Fiabilite des modeles</h2>
  <table>
    <thead><tr><th>Indicateur</th><th class="num">Valeur</th><th>Lecture</th></tr></thead>
    <tbody>
      <tr>
        <td>Skill prevision de prix vs marche aleatoire</td>
        <td class="num">{{ pack.model_quality.price_skill_vs_random_walk }}</td>
        <td>Nul ou negatif : le niveau de prix n'est pas previsible a cet horizon.
            Les scenarios sont des hypotheses, pas des anticipations.</td>
      </tr>
      <tr>
        <td>Skill prevision de volatilite vs modele naif</td>
        <td class="num">{{ pack.model_quality.volatility_skill_vs_naive }}</td>
        <td>Positif : le risque est partiellement previsible. C'est la grandeur
            sur laquelle ce systeme apporte de l'information.</td>
      </tr>
    </tbody>
  </table>

  <h2>Controle de la redaction</h2>
  <p>
    {{ brief.verification.checked }} nombres verifies dans le texte.
    {% if brief.verification.violations %}
      <span class="bad">{{ brief.verification.violations | length }} sans
      correspondance</span> dans les faits calcules :
      {{ brief.verification.violations | join(', ') }}.
    {% else %}
      <span class="ok">Aucun nombre sans correspondance</span> dans les faits calcules.
    {% endif %}
  </p>
  <div class="note">
    Chaque nombre du texte est rapproche par programme des faits produits par le
    pipeline. Un nombre introuvable est signale, et la redaction bascule sur le
    gabarit deterministe. Interdire a un modele d'inventer un chiffre n'est pas
    une garantie ; verifier qu'il ne l'a pas fait en est une.
  </div>

  <footer>
    Donnees de demonstration &mdash; voir <code>docs/DATA.md</code>.
    Genere le {{ generated_at }}.
  </footer>
</main>
</body>
</html>
"""
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def render_markdown(pack: FactPack, brief: Brief) -> str:
    return MARKDOWN_TEMPLATE.render(
        pack=pack.as_dict(), brief=brief, generated_at=_timestamp()
    )


def render_html(pack: FactPack, brief: Brief) -> str:
    paragraphs = [block.strip() for block in brief.text.split("\n\n") if block.strip()]
    return HTML_TEMPLATE.render(
        pack=pack.as_dict(),
        brief=brief,
        brief_paragraphs=paragraphs,
        generated_at=_timestamp(),
    )
