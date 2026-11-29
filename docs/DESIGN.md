# Décisions techniques

Ce document explique **pourquoi** le code est tel qu'il est. Chaque section
donne la décision, sa justification, et les alternatives écartées. La
dernière partie recense les bugs rencontrés pendant le développement : ce
sont eux qui ont dicté une bonne partie des choix, et ils sont couverts par
des tests de régression.

---

## 1. Grandeur cible : volatilité plutôt que prix

### Décision
Le système ne prétend pas prévoir le niveau de prix. Il prévoit la
volatilité, et s'en sert pour quantifier le risque budgétaire.

### Justification
Un backtest walk-forward sur quatre modèles (marche aléatoire, dérive,
SARIMAX, gradient boosting) donne un skill de **−0,054** sur le niveau de
prix à six mois : aucun modèle ne bat la référence « le prix de demain est
celui d'aujourd'hui ». Le même protocole sur la volatilité réalisée donne
**+0,117** pour l'EWMA, qui bat le modèle naïf sur 7 matières sur 10.

Ce n'est pas une surprise. Un prix de matière première est très proche d'une
marche aléatoire ; sa dispersion, elle, se regroupe dans le temps. La
littérature sur les marchés de commodités est constante sur ce point, et le
mesurer soi-même valait mieux que le citer.

La conséquence est architecturale, pas cosmétique : la prévision de prix sert
de scénario central neutre, et la prévision de volatilité alimente les
intervalles de prévision, le Monte Carlo d'impact et les seuils d'alerte.

### Alternative écartée
Continuer à sophistiquer le modèle de prix — plus de variables, réseaux
récurrents, données alternatives — jusqu'à ce qu'un backtest devienne
flatteur. C'est faisable, et le résultat n'aurait pas tenu en production.
Publier un skill négatif est plus utile qu'un skill fabriqué.

### Métrique retenue
Le **skill relatif**, et non le MAPE :

```
skill = 1 − MAE(modèle) / MAE(référence)
```

Un MAPE de 8 % à six mois ne signifie rien en soi : il dépend entièrement de
la volatilité de la matière. Le skill dit si le modèle apporte de
l'information. Il est publié systématiquement, y compris quand il est
défavorable aux modèles appris.

---

## 2. Protocole de validation

### Décision
Validation walk-forward à fenêtre expansive, et **sélection de modèle sur une
fenêtre antérieure à la fenêtre de mesure**.

### Justification
Choisir, pour chaque matière, le modèle de MAE minimale sur le backtest puis
publier cette MAE est un biais de sélection classique. Avec quatre modèles et
quelques dizaines d'origines, le gagnant est en partie le plus chanceux, et
la performance annoncée n'est pas reproductible.

Le protocole sépare donc les deux usages : les premières origines servent
**uniquement** à choisir le modèle par matière, les suivantes **uniquement** à
mesurer ce que ce choix donne. La métrique publiée est celle de la seconde
fenêtre, et elle est plus basse que la métrique in-sample. Sur ce jeu de
données, la sélection in-sample et la sélection hors échantillon ne retiennent
d'ailleurs pas les mêmes modèles pour la moitié des matières — ce qui est
exactement le symptôme que ce découpage sert à éviter.

### Alternatives écartées
- **Validation croisée aléatoire** : mélangerait passé et futur. Disqualifiée
  d'emblée sur des séries temporelles.
- **Découpage unique entraînement / test** : ne donnerait qu'une observation
  de l'erreur, avec un intervalle de confiance inexploitable.

### Intervalles de prévision
Construits sur l'**écart-type des résidus de backtest**, pas sur l'intervalle
théorique du modèle. Un intervalle théorique reflète la confiance que le
modèle accorde à lui-même ; un intervalle empirique intègre aussi la mauvaise
spécification. Le second est le seul qui tienne devant un contrôleur de
gestion.

---

## 3. Détection de ruptures : coût à noyau

### Décision
Segmentation PELT avec coût à noyau (`rbf`), pénalité 1,2, segments de six
mois minimum, sur les log-rendements standardisés.

### Justification
Le coût L2 usuel ne détecte que des ruptures de **moyenne**. Appliqué aux
log-rendements d'une matière première, il ne trouve à peu près rien : le
rendement moyen mensuel est proche de zéro et stable, alors que ce qui change
réellement de régime, c'est la **dispersion**. Mesuré sur ce jeu de données,
L2 ne renvoyait aucune rupture pour toute pénalité supérieure à 5 — soit une
fonctionnalité morte, et morte silencieusement.

Le coût à noyau compare les distributions de part et d'autre d'une date
candidate, et capte donc aussi bien un changement de moyenne qu'un changement
de volatilité. C'est ce qui correspond à la question de l'acheteur : « le
marché a-t-il changé de nature ? », pas seulement « la tendance a-t-elle
changé de signe ? ».

La standardisation préalable permet qu'une **pénalité unique** soit comparable
entre matières : le coût est homogène à la variance du signal, donc une
pénalité réglée sur l'aluminium ne détecterait rien sur le verre et
découperait le nickel en vingt segments.

La pénalité 1,2 avec `min_size = 6` donne 2 à 6 ruptures par série sur 130
mois, soit environ un changement de régime tous les deux ans — un ordre de
grandeur économiquement sensé et exploitable par un acheteur.

### Trois mécanismes complémentaires
PELT est accompagné de CUSUM et d'une détection d'anomalies, parce qu'ils ne
détectent pas la même chose et qu'un acheteur n'y réagit pas de la même
manière :

| Mécanisme | Détecte | Usage |
|---|---|---|
| PELT | changement durable de régime | rétrospectif ; dater un changement de marché, renégocier une référence |
| CUSUM | dérive lente mais systématique | glissements qu'aucun mois isolé ne rend visible — ce qui érode une marge sans alerte |
| z-score | mouvement ponctuel hors norme | temps réel ; déclenche l'alerte immédiate |

PELT est un algorithme **hors ligne** : il revoit tout l'historique à chaque
exécution et peut redater une rupture passée. Il sert donc au diagnostic, et
n'est jamais utilisé comme variable de prévision — ce serait une fuite
d'information directe.

---

## 4. Seuils relatifs au risque, pas absolus

### Décision
Les alertes de mouvement de prix se déclenchent sur un **z-score**, pas sur
une variation en pourcentage.

### Justification
Un seuil absolu de 5 % est atteint tous les deux mois par le nickel
(volatilité annualisée ~42 %) et presque jamais par le verre (~11 %). Il
produirait un flux d'alertes inexploitable sur l'un et serait aveugle sur
l'autre. Le z-score rend le seuil comparable entre matières.

### Précision importante
Le z-score est calculé en **fenêtre fermée avant le point évalué** : le
rendement testé n'entre pas dans le calcul de sa propre moyenne et de son
propre écart-type. Sinon la statistique est mécaniquement atténuée, et
d'autant plus que le mouvement est extrême — exactement les cas qu'on veut
détecter.

### Classification de régime sans look-ahead
Les seuils de régime de volatilité sont des **quantiles glissants expansifs** :
à la date `t`, la volatilité n'est comparée qu'à l'historique disponible
jusqu'à `t`. Prendre les quantiles de l'échantillon complet serait plus
lisible mais introduirait un biais de look-ahead : un pic de 2026
redéfinirait rétroactivement ce qui comptait comme « volatilité haute » en
2018, et les alertes historiques deviendraient incomparables aux alertes du
jour.

---

## 5. Décomposition d'écart exacte

### Décision
Décomposition prix / volume / mix / croisé, avec **réconciliation vérifiée**
et exception si elle échoue.

### Justification
Un acheteur à qui l'on annonce « +35,8 M€ d'écart sur les matières » ne peut
rien en faire. Ce qu'il doit savoir, c'est combien vient du marché (hors de
son contrôle), combien de l'évolution des volumes (S&OP), combien de la
recomposition du panier (mix produits), et combien a été évité par la
couverture déjà en place. Quatre réponses, quatre actions, quatre
interlocuteurs.

La formulation retenue, avec `b` pour budget, `a` pour attendu :

```
effet prix    = Σᵢ  V_b,i · (P_a,i − P_b,i)
effet volume  = (ΣV_a − ΣV_b) · P̄_b
effet mix     = ΣV_a · Σᵢ (w_a,i − w_b,i) · P_b,i
effet croisé  = Σᵢ (V_a,i − V_b,i) · (P_a,i − P_b,i)
```

dont la somme vaut identiquement `Σᵢ V_a,i P_a,i − Σᵢ V_b,i P_b,i`.

La fonction **vérifie** cette identité et lève une exception si elle n'est pas
satisfaite à la précision machine. Ce n'est pas cosmétique : une décomposition
approximative laisse un résidu inexpliqué dans lequel se logent les erreurs
de calcul, et personne ne s'en aperçoit.

La couverture est présentée séparément, comme un **abattement sur l'effet
prix** : elle ne modifie pas l'identité, elle indique quelle part de l'effet
prix ne se matérialisera pas cette année. Sur le jeu de démonstration, l'effet
prix brut de +53,0 M€ devient +19,8 M€ net après un abattement de couverture
de −33,3 M€ — un chiffre qui mérite d'être affiché, parce qu'il documente ce
que la politique de couverture a rapporté.

---

## 6. Monte Carlo avec corrélation

### Décision
Simulation multivariée des prix à l'horizon, avec la matrice de corrélation
empirique des log-rendements mensuels, et publication de l'écart avec
l'hypothèse d'indépendance.

### Justification
C'est le point qui change le résultat du simple au double. Les matières
premières ne bougent pas indépendamment : les métaux de base partagent un
facteur macroéconomique, les polymères un facteur énergie. Simuler chaque
matière séparément revient à supposer que les hausses des unes compensent les
baisses des autres, ce qui **sous-estime sévèrement** la queue de distribution
du portefeuille.

Sur ce portefeuille, la prise en compte de la corrélation **élargit la
fourchette P10–P90 de 70 %**. Le module publie cet écart précisément pour que
la sous-estimation soit chiffrée et non supposée.

### Forme linéaire
L'écart net est affine en prix, ce qui rend la simulation exacte et
vectorisable sans boucle :

```
écart_net(P) = const + Σᵢ coefᵢ · (Pᵢ − P_budget,i)
coefᵢ        = (1 − hᵢ) · V_budget,i + (V_attendu,i − V_budget,i)
const        = effets volume + mix (déterministes)
```

`coefᵢ` se lit directement : la part non couverte du volume budgété, plus la
révision de volume. Un test de régression vérifie que cette forme linéaire
coïncide avec la décomposition exacte — sinon les quantiles simulés seraient
faux sans qu'aucun test de la simulation ne le montre.

### Convention d'horizon, à lire avant d'interpréter les montants
Les volumes du portefeuille sont **annuels**, la dispersion de prix est celle
de l'**horizon de prévision** (six mois). Les montants simulés répondent donc
à : « si le prix s'établit au niveau de l'horizon et s'y maintient sur le
reste de l'exercice, quel est l'écart budgétaire annuel ? ». C'est la
convention d'un pilotage budgétaire, volontairement conservatrice.

Deux conséquences. Allonger l'horizon élargit la distribution, ce qui est
attendu. Et les montants ne sont pas une perte réalisée : la part couverte est
déjà figée, et le reste s'achète au fil de l'année à des prix moyens, donc
moins dispersés que le prix ponctuel à l'horizon.

---

## 7. CBAM : trois détails qui changent le chiffre

### Décision
Modèle de coût explicite, avec exemption des origines sous SEQE, déduction du
prix du carbone payé à l'origine, et montée en charge paramétrée.

```
coût = volume × émissions_incorporées_par_unité
       × max(prix_SEQE − prix_carbone_origine, 0)
       × facteur_de_montée_en_charge(année)
```

### Les trois points souvent simplifiés à tort

**L'exemption des origines sous SEQE.** Un approvisionnement européen — ou
norvégien, islandais, liechtensteinois — supporte déjà le prix du carbone
européen : le CBAM ne s'y applique pas. Appliquer le mécanisme à tout le
volume d'une matière couverte surestime l'exposition à proportion du sourcing
européen, soit près de la moitié du volume d'aluminium de ce portefeuille.
C'est aussi ce qui explique que l'électricité, pourtant couverte par le CBAM,
affiche une exposition nulle : elle est sourcée à 100 % dans l'UE.

**La déduction du prix du carbone payé à l'origine.** Prévue par le règlement,
elle change l'ordre des fournisseurs : une origine chère en carbone local peut
devenir moins exposée qu'une origine bon marché. La déduction est plafonnée à
zéro — elle ne peut pas rendre l'obligation négative.

**La montée en charge.** L'obligation ne porte d'abord que sur une fraction
des émissions incorporées, croissante jusqu'à 100 %. Raisonner directement à
100 % donne un chiffre juste pour la fin de la décennie et faux pour le budget
de l'année prochaine. Les deux ont leur usage : le module fournit l'année de
référence (3,25 M€ en 2027) **et** le terme (65,06 M€), plus la trajectoire
année par année.

### Facteur d'émission du mix réellement acheté
L'empreinte est calculée sur le facteur **mélangé** vierge + recyclé, pas sur
le facteur primaire. Un inox à 60 % de recyclé n'émet pas 6,15 kgCO2e/kg mais
3,60. Utiliser le facteur primaire surestimerait l'empreinte de 70 % sur cette
matière.

---

## 8. Benchmark aluminium : coût d'abattement

### Décision
Comparer les voies d'approvisionnement par leur **coût d'abattement** :

```
coût d'abattement (€/tCO2e) = surcoût net (€/t) / émissions évitées (tCO2e/t)
```

### Justification
Ni le prix ni l'empreinte ne permettent de trancher seuls. Leur rapport, si :
il rend les options comparables entre elles **et** comparables au prix du
quota européen. Une voie dont le coût d'abattement est inférieur au prix du
CBAM évité se paie d'elle-même, et l'arbitrage cesse d'être un choix entre
économie et climat. Une voie à 200 €/tCO2e pour un quota à 78 € est un choix
d'engagement, qu'il faut assumer comme tel et budgéter.

Le surcoût est **net du CBAM évité**, qui dépend de l'origine présumée de la
voie. À pleine montée en charge, le CBAM évité sur le primaire mix mondial
atteint environ 1 290 €/t — à comparer à un prix de marché de 2 725 €/t. C'est
ce qui rend le coût d'abattement négatif pour le recyclé et l'hydroélectrique :
ces voies se financent d'elles-mêmes, et la contrainte devient la
disponibilité.

### Périmètre : analyse marginale
Ce benchmark raisonne **à la tonne marginale** et charge chaque voie du CBAM
de son origine typique. Il ne faut pas le confondre avec l'exposition CBAM du
portefeuille, qui pondère les origines réellement utilisées et exclut la part
européenne. Les deux chiffres sont justes et répondent à deux questions
différentes : l'un oriente une décision de sourcing, l'autre budgète une
obligation.

---

## 9. Rédaction : séparer calcul, rédaction et vérification

### Décision
Trois responsabilités strictement séparées :

1. le **calcul** produit un pack de faits — grandeurs déjà calculées, déjà
   arrondies, déjà libellées ;
2. la **rédaction** les met en phrases, sans en créer. Elle ne reçoit que le
   pack, jamais les données brutes ni les modèles ;
3. la **vérification** contrôle que le texte ne contient aucun nombre absent
   du pack.

### Justification
Un modèle de langage auquel on donne un tableau de chiffres et la consigne
« résume » produit des phrases justes et des nombres faux : il interpole, il
arrondit à sa façon, il recalcule des pourcentages de tête. Le problème n'est
pas qu'il se trompe souvent, c'est qu'il se trompe de manière **indétectable**
dans un texte par ailleurs parfaitement crédible — et qu'une note destinée à
un comité de direction est exactement le document où cela ne doit pas arriver.

La consigne de ne rien inventer ne suffit pas. **Interdire à un modèle
d'inventer un chiffre n'est pas une mesure de sécurité ; vérifier qu'il ne
l'a pas fait en est une.** Chaque nombre du texte est donc rapproché du pack,
et toute violation fait basculer sur le gabarit déterministe.

### Chemin par défaut sans clé d'API
`llm_provider: none` produit la note par gabarit : aucune clé, aucun appel
réseau, sortie strictement reproductible. Un dépôt doit tourner pour
quelqu'un qui n'a pas de clé. Le gabarit sert aussi de **test permanent de
l'extracteur numérique** : comme il est construit à partir des faits, toute
violation qu'il remonte signale un défaut de l'extraction, pas de la
rédaction.

### Les alertes ne passent pas par le modèle
Elles sont produites par des règles déterministes sur des grandeurs calculées.
Une alerte doit être reproductible, auditable et explicable à un acheteur qui
demande pourquoi elle s'est déclenchée — trois propriétés qu'un texte généré
ne garantit pas.

---

## 10. Configuration et validation au chargement

### Décision
Toute la paramétrisation métier dans `config/*.yaml`, validée au chargement.

### Justification
Les parts d'origine qui ne somment pas à 1, une affectation produit
incohérente, une position sans matière de référence : ces erreurs ne lèvent
aucune exception plus loin. Une part d'origine à 0,95 au lieu de 1,0 produit
juste un coût CBAM sous-estimé de 5 % que personne ne remarque.

La validation échoue donc au démarrage, avec un message qui nomme la matière
et la valeur fautive. Huit tests couvrent ces cas.

Conséquence pratique : remplacer les données de démonstration par les données
réelles d'une entreprise ne demande de toucher qu'aux fichiers de
configuration — facteurs d'émission validés, volumes de l'ERP, taux de
couverture réels, calendrier CBAM à jour. Aucune constante métier n'est codée
en dur.

---

## 11. Sources de données interchangeables

### Décision
Une interface `MarketDataSource` avec un format pivot imposé
(`[date, index, price]`), trois implémentations, et un cache Parquet
incrémental.

### Justification
Passer d'un jeu synthétique à un flux réel se fait en ajoutant une classe et
en changeant une ligne de configuration — aucun module aval n'est touché. La
validation du format pivot est appelée par chaque source avant de rendre la
main : une source tierce qui change son schéma doit échouer bruyamment, et pas
trois modules plus loin dans une jointure silencieusement vide.

Le cache est incrémental et la fusion garde la valeur la plus récente, ce qui
gère les **révisions** d'indices publiés avec retard. Il permet aussi au
pipeline de rester exécutable hors ligne.

### Séparation téléchargement / parsing
Dans la source Banque mondiale, `_download` est le seul point qui touche le
réseau et `parse` est une fonction pure sur des octets. Conséquence : la
logique de parsing est couverte par les tests unitaires **sans accès réseau**,
sur une fixture reproduisant la mise en page du fichier amont. Un changement
de mise en page échoue sur une erreur explicite au lieu de produire une table
vide.

### Couverture réelle de la source publique
Le Pink Sheet couvre les métaux de base et l'énergie, pas les aciers
inoxydables ni les polymères techniques, qui relèvent de fournisseurs
commerciaux. C'est une contrainte du monde réel, pas une limite de
l'implémentation : la méthode `coverage_gap` l'expose explicitement plutôt que
de laisser des trous silencieux.

---

## 12. Tableau de bord : lire les sorties, pas les recalculer

### Décision
Le tableau de bord Streamlit lit les exports du pipeline. Il ne recalcule
rien.

### Justification
Deux raisons. L'affichage reste instantané quand le pipeline met une minute.
Et surtout, un tableau de bord qui recalcule ses propres chiffres finit par
afficher autre chose que la note de synthèse — ce qui ruine la confiance dans
les deux. Une seule exécution du pipeline, une seule vérité.

L'offre mentionne Power BI : le pipeline exporte pour cela un **modèle en
étoile** de 14 tables prêtes à importer, avec une table de dimension par axe
d'analyse et des tables de faits à la maille de leur grain. L'application
Streamlit sert à l'exploration immédiate et à la démonstration, sans dépendre
d'un poste équipé.

---

## Bugs rencontrés, et ce qu'ils ont appris

Chacun est couvert par un test de régression nommé explicitement.

### Fuite d'étiquettes dans le backtest de volatilité
**Symptôme** : skill de 0,985 et corrélation de 0,9998. Un résultat trop beau
est un aveu, pas une réussite.

**Cause** : la cible était calculée sur la série complète puis tranchée à
l'origine. La cible de la ligne `j` étant la volatilité réalisée de `j+1` à
`j+horizon`, elle n'est connue qu'en `j + horizon` : l'entraînement incorporait
`horizon` étiquettes encore inconnues à la date de prévision.

**Correctif** : l'entraînement s'arrête à `origine − horizon`. Le skill est
retombé à 0,117, ce qui est la vraie valeur.

**Leçon** : tronquer la série *avant* de calculer la cible, ou vérifier
explicitement la date à laquelle chaque étiquette devient connue. Le test
`test_volatility_backtest_has_no_label_leakage` échoue si un skill dépasse
0,8.

### Facteur commun persistant injecté dans les rendements
**Symptôme** : trajectoires multipliées par 8 à 15 sur la période, un indice
à +1 600 % sur douze mois, tous les indices au 100ᵉ percentile de leur
historique.

**Cause** : un facteur AR(1) à persistance 0,92 utilisé directement comme choc
de rendement. Sa somme cumulée — c'est-à-dire son effet sur le niveau — est un
processus quasi intégré, dont la variance croît avec l'horizon.

**Correctif** : injecter la **différence première** du facteur de niveau. Sa
somme cumulée redonne alors le facteur lui-même, stationnaire et borné, tout
en restant partagée entre indices donc générateur de corrélation.

**Leçon** : un facteur de cycle doit faire osciller le niveau, pas pousser le
prix indéfiniment. Chaque série prise isolément restait « lisse », ce qui
rendait l'erreur difficile à voir.

### Correction de biais log-normal fausse
**Symptôme** : volatilité réalisée 25 % au-dessus de la cible, de façon
systématique.

**Cause** : pour `σ_t = base · exp(u_t − c)` avec `u_t ~ N(0, v)`, je
retranchais `v/2`. Cela centre `E[σ_t]`, alors que c'est `E[σ_t²]` qui pilote
la variance des rendements. La bonne correction est `c = v`.

**Correctif** : retrancher la variance stationnaire complète.

**Leçon** : vérifier numériquement la propriété qu'on croit avoir imposée. Le
test `test_stochastic_volatility_preserves_target_variance` mesure
`E[σ²]` sur 200 000 tirages.

### Clustering de volatilité trop faible pour être exploitable
**Symptôme** : autocorrélation des rendements absolus autour de 0,04, soit
indistinguable de zéro, alors que le module annonçait le clustering comme une
propriété reproduite.

**Cause** : le clustering ne vivait que dans la composante idiosyncratique,
environ la moitié de la variance. Les facteurs communs avaient une volatilité
constante.

**Correctif** : une volatilité systémique partagée module les deux facteurs.
C'est aussi la structure économiquement juste — les phases de stress touchent
toutes les matières ensemble, et c'est bien pour cela que les volatilités des
matières premières co-varient.

**Leçon** : une propriété annoncée dans une docstring doit être mesurée. Le
seuil de test est volontairement bas (0,03 sur la statistique agrégée) parce
qu'en données **mensuelles** l'autocorrélation réelle se situe entre 0,05 et
0,25 ; le clustering marqué des séries financières s'observe en données
journalières.

### Cache vide en dtype `object`
**Symptôme** : `TypeError: loop of ufunc does not support argument 0 of type
float which has no callable log method`, levé dans la construction des
variables, trois modules après la cause.

**Cause** : `pd.DataFrame(columns=[...])` crée des colonnes de dtype `object`.
Concaténée aux données réelles, cette table vide faisait basculer le type de
la colonne `price`. Les séries restaient lisibles et s'affichaient
normalement.

**Correctif** : table vide explicitement typée, concaténation des seules
tables non vides, et `astype(float)` défensif à la lecture du cache.

**Leçon** : typer les structures vides. Le test
`test_store_empty_read_is_typed` vérifie le dtype du cache vide.

### Motif d'extraction numérique : 62 fausses violations sur 78 nombres
**Symptôme** : la vérification signalait 62 nombres « inventés » dans une note
pourtant produite par gabarit à partir des faits eux-mêmes.

**Causes**, trois cumulées :
1. **Alternation de motif.** Une branche « virgule décimale » placée avant une
   branche « point décimal » capture le préfixe entier de `35.8` et laisse `8`
   comme nombre distinct.
2. **Dates ISO.** `2026-10` produisait un faux nombre `-10`.
3. **Chiffres dans les mots.** Le `2` de `ktCO2e` et de `CO2`, le `1` de
   `Nickel classe 1`, le `0` de `P10` — ce dernier parce que la garde
   n'excluait que les lettres, pas les chiffres.

**Correctifs** : un seul motif sans alternation, masquage des dates avant
extraction, gardes avant et arrière excluant lettres et chiffres, et ajout à la
liste blanche des chiffres présents dans les libellés du pack de faits.

**Leçon** : un contrôle qui crie en permanence est un contrôle que personne ne
lit, donc un contrôle inutile. Huit tests couvrent ces cas dans
`test_briefing.py`.

### Ordre des règles d'alerte
**Symptôme** : l'électricité affichait +16,4 M€ d'écart budgétaire et
ressortait en « surveiller, aucune action immédiate ».

**Cause** : l'ordre des règles donnait la priorité au z-score. Une dérive
lente mais large ne déclenche aucun z-score — et c'est précisément le cas le
plus coûteux, celui que les seuils sur mouvements ponctuels ne voient pas.

**Correctif** : un écart budgétaire défavorable significatif produit toujours
une action.

**Leçon** : dans un moteur de règles, l'ordre est une décision métier, pas un
détail d'implémentation.

### `t-stat` à `NaN` sur un ajustement parfait
**Symptôme** : une série parfaitement tendancielle renvoyait un `t-stat` non
mesurable.

**Cause** : `if result.stderr else np.nan` confondait un écart-type **nul**
(ajustement exact) avec une **absence** de donnée. Une série constante donne
d'ailleurs un écart-type `NaN`, pas nul : deux cas dégénérés distincts.

**Correctif** : traiter les deux explicitement — `±inf` selon le signe de la
pente, `0` pour une pente nulle.

**Leçon** : ne pas tester un flottant en booléen quand `0` est une valeur
légitime. Rare sur des prix réels, fréquent sur des séries de test — donc
exactement là où ça masque les erreurs qu'on cherche.
