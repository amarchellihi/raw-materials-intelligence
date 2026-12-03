# Données : provenance, nature, limites

Ce document dit exactement d'où vient chaque chiffre du dépôt, ce qui est
réel, ce qui est illustratif, et comment remplacer l'un par l'autre.

**En résumé : les séries de prix sont synthétiques, les volumes et taux de
couverture sont illustratifs, les facteurs d'émission sont des ordres de
grandeur publics, et le calendrier CBAM suit le règlement européen.** Rien
dans ce dépôt ne décrit une entreprise réelle.

---

## 1. Pourquoi des données synthétiques

Les indices de prix de matières premières sont pour la plupart sous licence
commerciale : LME pour les métaux non ferreux, Argus, Platts et Fastmarkets
pour les aciers spéciaux, les polymères et les ferroalliages. Les
redistribuer dans un dépôt public n'est pas possible.

Trois options s'offraient :

| Option | Problème |
|---|---|
| Figer un CSV de données réelles dans le dépôt | redistribution non autorisée |
| Exiger un abonnement pour exécuter le projet | personne ne peut lancer le code |
| Embarquer un générateur reproductible | les données ne sont pas réelles — **retenu**, avec cette documentation |

Le générateur est écrit pour reproduire les propriétés **qui comptent pour
les traitements en aval**, pas pour imiter une trajectoire historique. Un
backtest sur des données qui n'ont pas la bonne structure statistique ne dit
rien d'utile ; un backtest sur des données qui l'ont dit quelque chose, même
si les niveaux sont inventés.

---

## 2. Propriétés reproduites par le générateur

| Propriété | Pourquoi elle compte | Vérifiée par |
|---|---|---|
| Non-stationnarité en niveau (marche aléatoire en log-prix) | c'est ce qui rend les modèles naïfs difficiles à battre et justifie la validation walk-forward | `test_generator_paths_stay_in_plausible_range` |
| Facteurs communs macro et énergie | sans eux, la diversification du portefeuille serait parfaite par construction et le Monte Carlo faux | `test_generator_produces_cross_correlation` |
| Clustering de volatilité, idiosyncratique **et** systémique | c'est la propriété que la détection de régime et la prévision de volatilité exploitent | `test_generator_shows_volatility_clustering`, `test_ewma_beats_naive_on_volatility` |
| Chocs d'offre poissonniens, asymétriques à la hausse | cible de la détection de ruptures | `test_changepoint_detection_finds_a_variance_shift` |
| Saisonnalité, sur l'énergie uniquement | là où elle existe réellement | — |
| Budget de variance respecté | une volatilité réalisée qui dérape de 50 % invalide tout calibrage de seuil | `test_generator_respects_target_volatility` |

### Calibrage mesuré

Volatilités annualisées réalisées sur le jeu par défaut, contre cibles :

| Matière | Cible | Réalisée |
|---|---:|---:|
| Verre technique | 10 % | 10,8 % |
| ABS | 19 % | 16,8 % |
| Acier laminé à froid | 18 % | 19,7 % |
| Polypropylène | 20 % | 21,2 % |
| Acier inoxydable | 20 % | 22,2 % |
| Aluminium | 22 % | 20,4 % |
| Cuivre | 24 % | 25,3 % |
| Zinc | 26 % | 21,3 % |
| Nickel | 38 % | 41,5 % |
| Électricité | 55 % | 62,0 % |

Les écarts sont des fluctuations d'échantillon sur 130 observations
mensuelles, amplifiées par les sauts. Le test tolère ±40 % : il attrape une
erreur de calibration d'un facteur deux, pas une fluctuation légitime.

Corrélations obtenues : aluminium / cuivre ≈ 0,59, polypropylène /
électricité ≈ 0,55, acier inoxydable / acier laminé ≈ 0,26. Ces ordres de
grandeur sont cohérents avec ce qu'on observe sur les marchés réels, où les
métaux de base sont nettement corrélés entre eux et les polymères suivent
l'énergie.

Amplitudes sur dix ans : 1,6× à 4,3× pour les métaux et polymères, 12,1× pour
l'électricité. Ce dernier chiffre peut surprendre mais il correspond à la
réalité européenne : le prix de gros a réellement fait un facteur d'environ 13
entre le creux de 2016 et le pic d'août 2022. Le test applique donc des bornes
différenciées par catégorie — une borne unique serait soit trop laxiste pour
les métaux, soit fausse pour l'énergie.

### Choix de la graine

`DEFAULT_SEED = 1234` a été retenue parmi quelques candidates parce que sa
trajectoire donne un panier **équilibré** : cinq positions en hausse sur douze
mois, cinq en baisse, et des niveaux répartis dans l'historique plutôt que
tous au plus haut.

C'est un choix d'illustration, assumé comme tel. Une démonstration où les dix
matières montent ensemble ne permet pas de juger l'analyse d'écart budgétaire,
qui doit traiter les deux sens. Les propriétés statistiques — volatilités,
corrélations, sauts — sont celles de la calibration et ne dépendent pas de la
graine ; seule la réalisation particulière en dépend. Changer
`ingestion.synthetic_seed` produit un autre panier, également valide.

---

## 3. Source publique réellement implémentée

**Pink Sheet de la Banque mondiale** (`CMO-Historical-Data-Monthly.xlsx`) :
public, mensuel, profond depuis 1960, sans licence restrictive.

| Aspect | État |
|---|---|
| Parsing du fichier | implémenté et **testé unitairement** sur une fixture reproduisant la mise en page amont |
| Téléchargement | implémenté ; demande un accès réseau, donc non exercé en intégration continue |
| Couverture | métaux de base et énergie uniquement |

Le Pink Sheet **ne couvre pas** les aciers inoxydables ni les polymères
techniques, qui relèvent de fournisseurs commerciaux. La méthode
`coverage_gap` expose explicitement les indices manquants plutôt que de
laisser des trous silencieux. Pour ceux-là, la source `TabularSource` lit un
CSV ou un Excel fourni, avec une table de correspondance de colonnes déclarée
en configuration.

Deux correspondances du Pink Sheet sont des **approximations amont**,
signalées dans le code : le minerai de fer sert de proxy à l'acier laminé à
froid, et le gaz naturel européen à l'électricité industrielle. Pour un usage
réel il faut les remplacer par les indices adéquats — c'est une ligne de
configuration.

---

## 4. Volumes, prix budget et taux de couverture

**Illustratifs.** Les volumes sont à l'échelle d'un industriel du petit
équipement domestique (ordre de grandeur : 1,25 million de tonnes et 915 GWh
par an, pour 835 M€ de dépense matières). Les prix budget sont cohérents avec
les niveaux de marché du générateur, avec des écarts volontairement variés
pour que l'analyse d'écart ait de la matière dans les deux sens.

Les taux de couverture (10 % à 70 % selon la matière) reflètent une politique
plausible : plus de couverture sur les matières volatiles et sur l'énergie,
moins sur les polymères. Les révisions de volume (`volume_outlook`)
représentent une révision S&OP et alimentent les effets volume et mix de la
décomposition.

**Pour passer en réel** : remplacer `config/portfolio.yaml` par un extrait de
l'ERP. Le code ne change pas. La validation au chargement vérifie que les
affectations par famille de produits somment à 1 et que les taux de couverture
sont dans [0, 1].

---

## 5. Facteurs d'émission

**Ordres de grandeur issus de la littérature publique**, non audités.
Références générales du domaine, sans reprise de valeur chiffrée précise :
International Aluminium Institute pour l'aluminium, worldsteel pour les
aciers, PlasticsEurope pour les polymères, la Base Empreinte de l'ADEME et la
base ecoinvent pour les facteurs génériques.

Périmètre déclaré : cradle-to-gate (A1–A3), indicatif.

| Matière | Vierge (kgCO2e/kg) | Recyclé | Mix acheté |
|---|---:|---:|---:|
| Aluminium primaire | 16,5 | 0,6 | 13,0 |
| Nickel classe 1 | 13,0 | 2,1 | 12,1 |
| Acier inoxydable 304 | 6,15 | 1,9 | 3,60 |
| Cuivre cathode | 4,0 | 0,9 | 3,47 |
| Zinc SHG | 3,5 | 0,8 | 2,74 |
| ABS | 3,30 | 1,25 | 3,16 |
| Acier laminé à froid | 2,45 | 0,70 | 1,91 |
| Polypropylène | 1,95 | 0,75 | 1,81 |
| Verre technique | 1,20 | 0,55 | 0,97 |
| Électricité (UE) | 0,233 par kWh | — | — |

La colonne « mix acheté » est le facteur **mélangé** vierge + recyclé, et
c'est elle qui sert aux calculs. Utiliser le facteur primaire surestimerait
l'empreinte de l'inox de 70 %.

**Ces valeurs sont paramétrées en configuration précisément pour être
remplacées** par les facteurs validés d'une entreprise — ceux issus de son
ACV, de ses déclarations fournisseurs ou de sa base interne. C'est un
changement de fichier YAML, sans modification de code.

L'électricité est exprimée en kgCO2e/kWh, numériquement équivalent à
tCO2e/MWh, ce qui permet de la traiter dans la même structure que les
matières au prix d'une convention d'unité documentée.

---

## 6. Paramètres CBAM

| Paramètre | Valeur retenue | Nature |
|---|---|---|
| Prix du quota européen | 78 €/tCO2e | ordre de grandeur, paramétrable |
| Périmètre couvert | aluminium, fer et acier, électricité | suit le périmètre du règlement |
| Origines exemptées | États membres de l'UE, plus Norvège, Islande, Liechtenstein | participation au SEQE-UE |
| Facteurs de montée en charge | 2026 : 2,5 % · 2027 : 5 % · 2028 : 10 % · 2029 : 22,5 % · 2030 : 48,5 % · 2031 : 61 % · 2032 : 73,5 % · 2033 : 86 % · 2034 : 100 % | correspond à la sortie progressive des quotas gratuits |

Le cuivre, le zinc, le nickel, les polymères et le verre ne sont pas dans le
périmètre retenu ; c'est ce qui crée la différenciation utile de la base de
données.

**Avertissement.** Le règlement CBAM a été amendé à plusieurs reprises depuis
son adoption, et le calendrier comme le périmètre peuvent avoir évolué. Ces
valeurs sont celles que j'ai retenues au moment de l'écriture et elles doivent
être revérifiées contre le texte en vigueur avant tout usage opérationnel.
Elles vivent dans `config/settings.yaml` et `config/materials.yaml`
exactement pour cette raison : une mise à jour réglementaire est une
modification de configuration, pas de code.

---

## 7. Ce qui est réel, et ce qui est circulaire

Distinction essentielle, et il faut la faire honnêtement.

### Intégré dans le générateur — donc pas une découverte

| Conclusion | Pourquoi elle est circulaire |
|---|---|
| Le niveau de prix n'est pas prévisible | Le générateur produit une marche aléatoire en log-prix par construction |
| La volatilité est partiellement prévisible | J'ai explicitement intégré du clustering de volatilité |
| La corrélation élargit le risque de 70 % | L'ampleur dépend entièrement de la matrice calibrée |

Ces propriétés sont calibrées sur ce que la littérature décrit des marchés
réels. Mais le dépôt les **suppose**, il ne les démontre pas. Les présenter
comme des résultats serait malhonnête.

### De vrais résultats, indépendants des données

- **Le pipeline détecte le signal quand il existe.** Un contrôle négatif seul
  ne prouve rien — un outil aveugle le passerait. Le contrôle positif
  (`tests/test_validation_controls.py`) injecte des rendements AR(1) à
  phi = 0,7 : à horizon un mois, SARIMAX ressort à +0,29.
- **Le skill atteignable décroît fortement avec l'horizon.** À phi = 0,7, il
  passe de ~0,13 à un mois à ~0,05 à six mois. Conséquence directe :
  l'absence de skill à six mois est **en partie un effet d'horizon**, pas
  seulement une propriété des données.
- **L'échec du gradient boosting est structurel.** Il reste négatif même sur
  un signal linéaire simple que SARIMAX trouve. C'est du surapprentissage à
  cette taille d'échantillon, pas une particularité du jeu de données.
- **La réconciliation exacte de la décomposition** est de l'arithmétique,
  vérifiée à la précision machine.
- **Que la corrélation augmente le risque du panier** est un théorème ; seule
  son ampleur dépend du calibrage.
- **Le garde-fou de vérification numérique** fonctionne sur n'importe quel jeu
  de faits.

### Sans valeur

Les **montants en euros**. Ils rendent les sorties lisibles par un acheteur,
ils ne décrivent aucune entreprise.

### Ce qui lèverait la circularité

Exécuter le pipeline sur les données publiques de la Banque mondiale. C'est
le seul test qui transformerait « méthode validée sur données synthétiques »
en « méthode validée sur données réelles » — et il ne demande que trois lignes
de configuration (cf. section 8).

---

## 8. Remplacer les données de démonstration

```yaml
# config/settings.yaml
ingestion:
  source: csv                     # au lieu de synthetic
  csv_path: data/raw/indices.csv
  column_map:
    "LME Aluminium Cash":     aluminium
    "Stainless 304 CR Europe": stainless_steel
```

Puis `config/materials.yaml` pour les facteurs d'émission validés et les
origines réelles, et `config/portfolio.yaml` pour les volumes et couvertures
de l'ERP.

Aucun module Python n'est à modifier. La validation au chargement signale
immédiatement une incohérence, et le pipeline s'exécute à l'identique.
