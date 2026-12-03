# Intelligence marché matières premières

MVP d'aide à la décision pour des achats stratégiques de matières premières :
collecte automatisée d'indices, détection de ruptures de régime, quantification
du risque budgétaire, exposition CBAM, et note de synthèse rédigée
automatiquement pour un comité de direction.

Le périmètre fonctionnel couvre un panier représentatif du petit équipement
domestique et des articles culinaires : aluminium, acier inoxydable, acier
laminé à froid, cuivre, nickel, zinc, polypropylène, ABS, verre technique et
électricité industrielle.

---

## Le résultat qui structure tout le projet

J'ai commencé par la question évidente : **peut-on prévoir le prix d'une
matière première à six mois ?** La réponse mesurée, sur une validation
walk-forward avec sélection de modèle sur fenêtre antérieure, est non.

| Grandeur prévue | Référence à battre | Skill obtenu | Verdict |
|---|---|---:|---|
| **Niveau de prix** à 6 mois | marche aléatoire (« le prix de demain est celui d'aujourd'hui ») | **−0,054** | aucun gain ; 1 matière sur 10 seulement |
| **Volatilité** à 6 mois | volatilité réalisée des 6 derniers mois | **+0,117** | gain réel ; 7 matières sur 10 |

Quatre modèles ont été testés sur le prix — marche aléatoire, dérive,
SARIMAX, gradient boosting. Aucun ne bat durablement la référence. Ce n'est
pas un défaut d'implémentation : c'est une propriété connue des marchés de
matières premières, et la bonne réaction n'est pas de sophistiquer le modèle
jusqu'à ce qu'un backtest devienne flatteur.

La bonne réaction est de changer de grandeur cible. Les rendements sont quasi
imprévisibles, mais leur **dispersion** ne l'est pas : la volatilité se
regroupe dans le temps, donc elle est partiellement prévisible. Et c'est
précisément la grandeur dont un acheteur a besoin, parce que la décision qu'il
prend n'est pas « le prix va-t-il monter ? » mais « dois-je couvrir, et sur
quelle part du volume ? ». Cette décision dépend du risque, pas d'une
espérance de prix.

D'où l'architecture : **la prévision de prix sert de scénario central neutre,
la prévision de volatilité alimente les intervalles, le Monte Carlo d'impact
et les seuils d'alerte.**

Résultat secondaire, et contre-intuitif : sur la volatilité, **l'EWMA bat le
gradient boosting** (+0,117 contre −0,004). Avec 130 observations mensuelles
et une vingtaine de variables, le modèle appris surapprend. Le modèle simple
est le bon choix ici, et le mesurer valait mieux que le supposer.

### Ce que ce résultat est, et ce qu'il n'est pas

Précision indispensable : **les données sont synthétiques, et le générateur
produit une marche aléatoire en log-prix par construction.** « Aucun modèle ne
bat la marche aléatoire » n'est donc pas une découverte sur les marchés réels
— c'est un **contrôle négatif**, qui vérifie que le pipeline ne fabrique pas
de signal là où il n'y en a pas. Le calibrage s'appuie sur une propriété connue
des marchés de matières premières, mais le dépôt la suppose, il ne la démontre
pas.

Un contrôle négatif seul ne vaut rien : un outil aveugle le passerait aussi.
Le dépôt embarque donc un **contrôle positif**
([`tests/test_validation_controls.py`](tests/test_validation_controls.py)) qui
injecte un signal réellement prévisible et vérifie que les modèles le
trouvent. Sur des rendements AR(1) à phi = 0,7 et horizon un mois, SARIMAX
ressort à **+0,29**. Le pipeline voit donc le signal quand il existe.

Ce contrôle a produit une conclusion que je n'avais pas anticipée : à horizon
six mois, même avec phi = 0,7, le skill maximal atteignable tombe autour de
0,05, parce que le bruit accumulé noie le signal. **L'absence de skill à six
mois est donc en partie un effet d'horizon**, pas seulement une propriété des
données. Et l'échec du gradient boosting se révèle **structurel** : il reste
négatif même sur ce signal linéaire simple que SARIMAX trouve.

Le détail de ce qui est circulaire et de ce qui ne l'est pas est dans
[`docs/DATA.md`](docs/DATA.md). Le seul test qui lèverait la circularité est
d'exécuter le pipeline sur les données publiques de la Banque mondiale :
l'adaptateur est écrit, son parsing testé, il ne demande qu'un accès réseau.

---

## Ce que le système produit

Sur le jeu de démonstration (130 mois, 10 indices, arrêté à octobre 2026) :

| Sortie | Valeur |
|---|---:|
| Dépense matières budgétée | 835 M€ |
| Exposition marché (volumes non couverts) | 542 M€, soit 65 % |
| Écart budgétaire net | **+35,8 M€** (+4,3 %) |
| dont effet prix brut | +53,0 M€ |
| dont neutralisé par les couvertures | −33,3 M€ |
| Distribution de l'écart à 6 mois (P10 / P50 / P90) | −28,8 / +43,8 / **+131,4 M€** |
| Élargissement du P10–P90 dû à la corrélation | **+70 %** |
| Empreinte carbone incorporée | 2 048 ktCO2e |
| Obligation CBAM 2027 → pleine montée en charge | 3,25 M€ → **65,06 M€** |
| Événements de marché détectés | 86 |
| Alertes actives | 6 |

Trois constats que l'analyse fait apparaître et qu'un classement par volume
d'achat ne montre pas :

1. **La corrélation élargit la fourchette de risque de 70 %.** Simuler chaque
   matière indépendamment reviendrait à supposer que les hausses des unes
   compensent les baisses des autres. Les métaux de base partagent un facteur
   macroéconomique, les polymères un facteur énergie : ignorer cette structure
   sous-provisionne sévèrement le risque du panier.

2. **Le nickel est le 3ᵉ contributeur au risque alors qu'il est 8ᵉ en
   dépense.** 42 M€ de budget seulement, mais couvert à 20 % et deux fois plus
   volatil que l'acier — quatre fois plus que le verre. Un classement par
   dépense ne le fait jamais ressortir.

3. **L'électricité est couverte par le CBAM mais son exposition est nulle**,
   parce qu'elle est sourcée à 100 % dans l'UE. Les origines déjà soumises au
   SEQE européen sont exemptées : appliquer le mécanisme à tout le volume d'une
   matière couverte surestime l'exposition à proportion du sourcing européen —
   près de la moitié du volume d'aluminium de ce portefeuille.

Et un arbitrage chiffré sur l'aluminium bas carbone : à pleine montée en
charge du CBAM, le recyclé post-consommation et le primaire hydroélectrique
affichent un **coût d'abattement négatif**, c'est-à-dire qu'ils se financent
d'eux-mêmes une fois le CBAM évité pris en compte. La contrainte devient la
disponibilité, pas le prix.

---

## Démarrage

```bash
pip install -e ".[dev,dashboard]"

rmi run                 # pipeline complet (~55 s) : note + exports BI
rmi run --quick         # backtest réduit, pour itérer
rmi brief               # affiche la note sans écrire de fichier
rmi diagnostics         # diagnostics JSON
rmi ingest              # collecte seule et profondeur du cache

streamlit run src/rmi/dashboard/app.py
```

Aucune clé d'API n'est nécessaire : le dépôt tourne hors ligne, avec un
générateur de données reproductible et une rédaction par gabarit
déterministe.

### Sorties

```
outputs/
├── note_synthese.md        note de synthèse (Markdown)
├── note_synthese.html      même note, HTML autonome
├── faits.json              pack de faits ayant servi à la rédaction
├── diagnostics.json        métriques d'exécution et de qualité des modèles
└── powerbi/                modèle en étoile, 14 tables prêtes à importer
    ├── dim_matiere.csv  dim_date.csv  dim_matiere_origine.csv
    └── fait_prix.csv  fait_ecart.csv  fait_exposition.csv  fait_cbam.csv …
```

---

## Architecture

```
ingestion/   collecte des indices        sources interchangeables, cache Parquet incrémental
analytics/   tendance, volatilité,       ruptures (PELT à noyau), prévision prix et volatilité,
             détection, prévision        backtests walk-forward
impact/      traduction en euros         exposition, décomposition d'écart, scénarios, Monte Carlo
carbon/      empreinte et CBAM           base matière × origine, coût CBAM, abattement aluminium
briefing/    alertes et rédaction        moteur de règles, pack de faits, rédaction vérifiée
dashboard/   exploration                 Streamlit ; Power BI via les exports
pipeline.py  orchestration
```

Chaque étape ne consomme que des sorties des étapes précédentes. Toute la
paramétrisation métier vit dans `config/*.yaml` — matières, facteurs
d'émission, volumes, couvertures, seuils, scénarios, calendrier CBAM. Aucune
constante métier n'est codée en dur, et la configuration est validée au
chargement : des parts d'origine qui ne somment pas à 1 font échouer le
démarrage, pas un calcul silencieusement faux trois modules plus loin.

### Le garde-fou sur la rédaction

La note peut être rédigée par un modèle de langage (`anthropic` ou `openai`)
ou par un gabarit déterministe. Dans les deux cas, le rédacteur ne reçoit
**que le pack de faits** : des grandeurs déjà calculées, déjà arrondies, déjà
libellées. Il n'a accès ni aux données brutes ni aux modèles.

Puis chaque nombre du texte produit est rapproché par programme des faits
calculés. Tout nombre introuvable est signalé, et la rédaction bascule
automatiquement sur le gabarit.

C'est le point que je défendrais le plus volontiers dans ce projet :
interdire à un modèle d'inventer un chiffre n'est pas une garantie, vérifier
qu'il ne l'a pas fait en est une. Un modèle auquel on donne un tableau et la
consigne « résume » produit des phrases justes et des nombres faux — et le
problème n'est pas qu'il se trompe souvent, c'est qu'il se trompe de manière
indétectable dans un texte parfaitement crédible.

---

## Qualité

```
146 tests · 85 % de couverture · ruff sans avertissement
```

La moitié des tests portent sur la **causalité** : ils vérifient qu'aucune
grandeur disponible à la date `t` ne change quand on ajoute des données
postérieures à `t`. C'est le risque principal de ce type de projet — une
variable ou une étiquette qui fuite du futur produit des scores excellents et
un système inutile, sans aucun message d'erreur.

S'y ajoutent les **contrôles négatif et positif** décrits plus haut, qui
vérifient que le pipeline ne trouve rien dans du bruit blanc et trouve bien un
signal planté. Sans eux, le résultat négatif du projet serait indistinguable
d'un outil aveugle.

Les autres tests notables sont des **régressions sur des bugs réellement
rencontrés** pendant le développement, documentés dans
[`docs/DESIGN.md`](docs/DESIGN.md) : une fuite d'étiquettes qui portait le
skill de volatilité de 0,15 à 0,985, un facteur commun persistant qui faisait
exploser les trajectoires d'un facteur 15, une correction de biais
log-normal fausse qui gonflait la volatilité de 25 %, un cache vide en dtype
`object` qui cassait le pipeline trois modules plus loin, et un motif
d'extraction numérique qui produisait 62 fausses alertes sur 78 nombres.

Le tableau de bord Streamlit n'est pas couvert par les tests unitaires (c'est
une couche d'affichage) ; il est validé par exécution du script en mode
« bare » dans l'intégration continue.

---

## Documentation

| Document | Contenu |
|---|---|
| [`docs/DESIGN.md`](docs/DESIGN.md) | chaque décision technique, sa justification, les alternatives écartées, et les bugs rencontrés |
| [`docs/DATA.md`](docs/DATA.md) | provenance des données, nature du générateur, sources des facteurs d'émission, ce qui est illustratif |
| [`docs/FAQ.md`](docs/FAQ.md) | questions fréquentes, réponses directes, et limites assumées du projet |
| [`docs/exemple/`](docs/exemple/) | sorties réelles du pipeline, pour juger le résultat sans exécuter le code |

---

## Nature des données

**Les données de ce dépôt sont synthétiques.** Les indices de prix de
matières premières sont pour la plupart sous licence commerciale (LME, Argus,
Platts, Fastmarkets) et ne peuvent pas être redistribués. Le dépôt embarque
donc un générateur reproductible dont les propriétés statistiques sont celles
qui comptent pour les traitements aval : non-stationnarité en niveau,
facteurs communs générant de la corrélation, clustering de volatilité, chocs
d'offre asymétriques, saisonnalité sur l'énergie.

Les volumes, taux de couverture et facteurs d'émission sont des **ordres de
grandeur publics**, paramétrés en configuration précisément pour être
remplacés par les données réelles d'une entreprise sans toucher au code. Les
montants en euros sont lisibles par un acheteur ; ils ne décrivent aucune
entreprise réelle.

Une source publique réelle est implémentée — le Pink Sheet de la Banque
mondiale, qui couvre les métaux de base et l'énergie. Son parsing est testé
unitairement sur une fixture reproduisant la mise en page du fichier amont ;
le téléchargement, lui, demande un accès réseau. Les aciers spéciaux et les
polymères techniques relèvent de fournisseurs commerciaux et passent par la
source fichier. Le détail est dans [`docs/DATA.md`](docs/DATA.md).

---

## Licence

MIT.
