# Questions fréquentes et limites assumées

Les questions que ce projet soulève naturellement, avec des réponses
directes — y compris quand la réponse est « le projet ne fait pas ça ».

---

## Sur le résultat central

### Vous dites que le prix n'est pas prévisible. Alors à quoi sert le projet ?

À quantifier le risque, pas à prédire le prix. La question d'un acheteur n'est
pas « le prix va-t-il monter ? » mais « dois-je couvrir, et sur quelle part du
volume ? ». Cette seconde question dépend de la dispersion des prix possibles,
pas de leur espérance.

Le système répond à quatre questions qui ne demandent aucune prévision de
niveau : combien de mon budget est encore exposé au marché, combien l'écart
actuel coûte et d'où il vient, quelle est la distribution de l'écart à six
mois, et quelles matières méritent une décision maintenant. La prévision de
prix sert uniquement de scénario central neutre.

### Un skill négatif, ce n'est pas un échec ?

Non, c'est le résultat. L'échec aurait été de ne pas le mesurer, ou de le
masquer. Quatre modèles ont été testés avec un protocole propre : la
conclusion est robuste et conforme à ce qu'on sait des marchés de commodités.

Ce qui serait un signal d'alarme, c'est l'inverse. Un skill de 0,6 sur du
niveau de prix de matière première signalerait une fuite temporelle quelque
part dans la chaîne. Un test d'intégration échoue d'ailleurs si le skill
dépasse 0,5 — c'est une alarme, pas une exigence de performance.

### Pourquoi l'EWMA bat-elle le gradient boosting ?

Taille d'échantillon. Environ 130 observations mensuelles, dont à peine 60 à
80 utilisables en entraînement après la fenêtre minimale et le décalage de
l'horizon, pour une vingtaine de variables. Le gradient boosting surapprend
dans ces conditions.

L'EWMA, elle, encode directement la bonne hypothèse : la volatilité récente
prédit la volatilité future, avec une pondération décroissante. Un seul
paramètre, pas d'estimation à faire.

C'est un résultat utile au-delà de ce projet : la question « ai-je assez de
données pour ce modèle ? » se pose avant le choix de l'algorithme. Avec des
données journalières — environ 2 800 observations sur la même période — la
conclusion pourrait s'inverser, et ce serait à remesurer.

---

## Sur la méthode

### Comment êtes-vous sûr qu'il n'y a pas de fuite temporelle ?

Je ne me repose pas sur une relecture. Le protocole est structurel et les
tests sont explicites.

Structurellement, chaque modèle de prévision est une fonction **sans état**
qui ne reçoit que l'historique tronqué à l'origine : une fuite par
construction est impossible. Toutes les variables glissantes sont calculées en
fenêtre fermée puis décalées d'un pas.

Côté tests, le principe est de reconstruire les variables sur un historique
tronqué puis sur l'historique complet, et de comparer les lignes communes :
toute différence signale une fuite. Le même test existe pour la classification
de régime de volatilité.

Et j'en ai trouvé une, de cette façon. Dans le backtest de volatilité, la
cible était calculée sur la série complète puis tranchée à l'origine, ce qui
incorporait six étiquettes encore inconnues. Le skill affichait 0,985 avec une
corrélation de 0,9998. Un résultat trop beau est un aveu : après correction,
0,117. Le test de régression échoue si un skill dépasse 0,8.

### Pourquoi sélectionner le modèle sur une fenêtre, et mesurer sur une autre ?

Parce que choisir le meilleur modèle sur le backtest puis publier sa
performance sur ce même backtest est un biais de sélection. Avec quatre
modèles et quelques dizaines d'origines, le gagnant est en partie le plus
chanceux.

Le point n'est pas théorique : sur ce jeu de données, la sélection
in-sample et la sélection hors échantillon ne retiennent pas les mêmes modèles
pour la moitié des matières. Si je publiais la métrique in-sample, j'annoncerais
une performance que la période suivante ne reproduit pas.

### Pourquoi un coût à noyau pour la détection de ruptures ?

Parce que le coût L2 ne trouvait rien. Il ne détecte que des ruptures de
moyenne, et le rendement moyen mensuel d'une matière première est proche de
zéro et stable. Ce qui change réellement de régime, c'est la dispersion. Au-delà
d'une pénalité de 5, L2 renvoyait zéro rupture sur toutes les séries : une
fonctionnalité morte, et morte silencieusement.

Le coût à noyau compare les distributions de part et d'autre d'une date
candidate, donc il capte un changement de volatilité autant qu'un changement de
tendance. C'est la bonne question métier : « le marché a-t-il changé de
nature ? ».

### Pourquoi les seuils d'alerte sont-ils en z-score ?

Parce qu'un seuil absolu de 5 % est franchi tous les deux mois par le nickel
et presque jamais par le verre. Il noierait l'utilisateur sur l'un et serait
aveugle sur l'autre.

---

## Sur la logique métier

### Comment lire les 35,8 M€ d'écart ?

C'est l'écart annuel entre la dépense attendue et le budget, aux prix de
marché actuels, soit +4,3 % du budget matières. Il se décompose en quatre
effets dont la somme reconstitue exactement le total :

| Effet | Montant | Interlocuteur |
|---|---:|---|
| Prix brut | +53,0 M€ | marché, hors contrôle |
| Abattement de couverture | −33,3 M€ | politique de couverture déjà en place |
| Volume | +12,1 M€ | S&OP |
| Mix | +3,5 M€ | marketing / gamme |

L'intérêt de la décomposition est là : chaque effet appelle une action et un
interlocuteur différents. Et l'abattement de couverture de −33,3 M€ mérite
d'être affiché, parce qu'il documente ce que la politique de couverture a
rapporté.

### Pourquoi la corrélation compte-t-elle autant ?

Elle élargit la fourchette P10–P90 de 70 %. Les métaux de base partagent un
facteur macroéconomique, les polymères un facteur énergie. Simuler chaque
matière indépendamment suppose que les hausses des unes compensent les baisses
des autres — ce qui sous-provisionne sévèrement le risque.

Le module publie délibérément les deux versions, avec et sans corrélation,
pour que l'écart soit chiffré et non supposé.

### Pourquoi le nickel ressort-il en 3ᵉ position du risque ?

Parce que le risque n'est pas la dépense. Le nickel représente 42 M€ de
budget, soit la 8ᵉ ligne, mais il est couvert à 20 % seulement et sa
volatilité annualisée dépasse 40 %. Sa contribution au risque atteint 14,8 M€.

C'est exactement le genre de constat qu'un classement par volume d'achat ne
produit jamais, et c'est ce qui justifie de calculer l'exposition plutôt que
de regarder la dépense.

### Les montants du Monte Carlo sont-ils des pertes ?

Non, et c'est important. Les volumes sont annuels, la dispersion est celle de
l'horizon à six mois. Le P90 de +131 M€ répond à : « si le prix s'établit au
niveau de l'horizon et s'y maintient sur le reste de l'exercice, quel serait
l'écart budgétaire annuel ? ».

C'est une convention de pilotage budgétaire, volontairement conservatrice :
en pratique la part couverte est déjà figée, et le reste s'achète au fil de
l'année à des prix moyens, donc moins dispersés que le prix ponctuel à
l'horizon. La convention est documentée dans le module, parce qu'elle change
la lecture des montants.

---

## Sur le carbone et le CBAM

### Pourquoi l'électricité est-elle couverte par le CBAM mais à exposition nulle ?

Parce qu'elle est sourcée à 100 % dans l'UE. Les origines qui participent
déjà au SEQE européen — États membres, plus Norvège, Islande, Liechtenstein —
supportent déjà le prix du carbone européen, donc le mécanisme d'ajustement ne
s'y applique pas.

C'est le détail que j'ai le plus souvent vu omis, et il n'est pas marginal :
appliquer le CBAM à tout le volume d'une matière couverte surestime
l'exposition à proportion du sourcing européen, soit près de la moitié du
volume d'aluminium de ce portefeuille.

### Pourquoi deux chiffres CBAM, 3,25 M€ et 65,06 M€ ?

Montée en charge. L'obligation ne porte d'abord que sur une fraction des
émissions incorporées : environ 5 % en 2027, 100 % en 2034. Le premier chiffre
sert à budgéter l'année prochaine, le second à décider d'un changement de
sourcing. Raisonner seulement à 100 % donne un chiffre faux pour le budget ;
raisonner seulement sur l'année en cours fait manquer la décision
structurelle.

### Un coût d'abattement négatif, ce n'est pas suspect ?

C'est le résultat du calcul, et il est explicable. À pleine montée en charge,
le CBAM évité sur le primaire mix mondial atteint environ 1 290 €/t, à
comparer à une prime de 230 €/t pour l'hydroélectrique. L'économie de CBAM
dépasse la prime, donc la voie bas carbone est moins chère tout compris.

Deux réserves que je mets toujours avec ce chiffre. Il dépend du prix du quota
et du facteur de montée en charge, qui doivent être affichés avec le résultat.
Et la contrainte devient la **disponibilité** : les contrats d'aluminium
hydroélectrique sont pluriannuels et le volume adressable est limité. Aucun
coût d'abattement ne résout une contrainte de volume.

---

## Sur la couche IA générative

### Que fait exactement le modèle de langage ?

Il rédige, et rien d'autre. Il ne reçoit que le pack de faits — des grandeurs
déjà calculées, déjà arrondies, déjà libellées — jamais les données brutes ni
les modèles. Les alertes, elles, sont produites par un moteur de règles
déterministe, parce qu'une alerte doit être reproductible et explicable à qui
demande pourquoi elle s'est déclenchée.

### Et s'il invente un chiffre ?

C'est la question à poser, et la consigne ne suffit pas à y répondre. Chaque
nombre du texte produit est donc rapproché par programme des faits calculés,
avec une tolérance adaptée à l'échelle. Tout nombre introuvable est signalé,
et la rédaction bascule automatiquement sur un gabarit déterministe.

La formule que je retiens : interdire à un modèle d'inventer un chiffre n'est
pas une mesure de sécurité, vérifier qu'il ne l'a pas fait en est une.

### La vérification numérique marche-t-elle vraiment ?

Elle a demandé trois correctifs avant d'être utilisable. Au départ elle
signalait 62 violations sur 78 nombres dans une note pourtant produite par
gabarit à partir des faits eux-mêmes : une alternation de motif qui coupait
les décimales écrites avec un point, les dates ISO qui produisaient de faux
nombres négatifs, et les chiffres contenus dans les mots — le « 2 » de
« ktCO2e », le « 1 » de « Nickel classe 1 », le « 0 » de « P10 ».

Un contrôle qui crie en permanence est un contrôle que personne ne lit, donc
un contrôle inutile. Huit tests couvrent ces cas, et la note par gabarit sert
de sentinelle permanente : comme elle est construite à partir des faits, toute
violation qu'elle remonte signale un défaut de l'extraction.

### Le projet tourne-t-il sans clé d'API ?

Oui, c'est le mode par défaut. Rédaction par gabarit déterministe, données par
générateur reproductible, aucun appel réseau. Le mode LLM est une option.

---

## Sur les données

### Vos données sont synthétiques. Qu'est-ce que ça vaut ?

C'est la bonne objection, et il faut être précis parce qu'une partie du
résultat principal est circulaire.

**Ce qui est intégré dans le générateur, donc pas une découverte.** Le
générateur produit des log-rendements quasi blancs — facteurs en différences
premières, bruit iid, sauts poissonniens — donc une marche aléatoire en
log-prix **par construction**. « Aucun modèle ne bat la marche aléatoire »
n'est donc pas un résultat sur les marchés réels : c'est la vérification que
le pipeline ne fabrique pas de signal là où je n'en ai pas mis. Même chose
pour la prévisibilité de la volatilité, que j'ai explicitement intégrée, et
pour les 70 % d'élargissement du risque, dont l'ampleur dépend entièrement de
la matrice de corrélation que j'ai calibrée.

Le choix de calibration s'appuie sur une propriété connue des marchés de
matières premières, documentée dans la littérature. Mais le projet la
**suppose**, il ne la démontre pas.

**Ce qui est un vrai résultat.** Un contrôle négatif seul ne prouve rien : un
pipeline aveugle le passerait aussi. J'ai donc ajouté un contrôle positif qui
injecte un signal réellement prévisible et vérifie que les modèles le
trouvent (`tests/test_validation_controls.py`). Sur des rendements AR(1) à
phi = 0,7 et horizon un mois, SARIMAX ressort à **+0,29**. Le pipeline voit
donc le signal quand il existe.

Ce contrôle a aussi produit une conclusion que je n'avais pas anticipée : à
horizon six mois, même avec phi = 0,7, le skill maximal atteignable tombe
autour de 0,05, parce que le bruit accumulé noie le signal. **L'absence de
skill à six mois est donc en partie un effet d'horizon, pas seulement une
propriété des données.** Un skill nul à six mois est compatible avec une
vraie prévisibilité à un mois.

Autres résultats qui ne dépendent pas des données : l'échec du gradient
boosting est **structurel** — il reste négatif même sur un signal linéaire
simple que SARIMAX trouve, c'est du surapprentissage à cette taille
d'échantillon ; la réconciliation exacte de la décomposition est de
l'arithmétique vérifiée ; le fait que la corrélation **augmente** le risque du
panier est un théorème, seule son ampleur dépend du calibrage ; et le
garde-fou de vérification numérique fonctionne sur n'importe quel jeu de
faits.

**Ce qui ne vaut rien** : les montants en euros. Ils rendent les sorties
lisibles, ils ne décrivent aucune entreprise.

**Le vrai test reste à faire** : exécuter le pipeline sur les données
publiques de la Banque mondiale. L'adaptateur est écrit et son parsing est
testé, il demande juste un accès réseau. C'est le premier chantier de la
suite, et c'est lui qui transformerait une méthode validée sur données
synthétiques en méthode validée sur données réelles.

La raison du choix est simple : les indices de prix de matières premières sont
sous licence commerciale et ne peuvent pas être redistribués. Les trois
options étaient figer des données non redistribuables, exiger un abonnement
pour exécuter le code, ou embarquer un générateur documenté. J'ai retenu la
troisième et je l'ai documentée plutôt que de la laisser deviner.

### Combien de travail pour brancher des données réelles ?

Trois fichiers YAML et aucune ligne de Python : la source et la
correspondance de colonnes dans `settings.yaml`, les facteurs d'émission et
origines réelles dans `materials.yaml`, les volumes et couvertures de l'ERP
dans `portfolio.yaml`. La validation au chargement signale immédiatement une
incohérence.

C'est précisément pourquoi aucune constante métier n'est codée en dur.

---

## Limites assumées

Ce que le projet **ne fait pas**, et qu'il serait malhonnête de laisser
supposer.

| Limite | Détail |
|---|---|
| **Pas de recommandation de couverture chiffrée** | Le système propose d'instruire une décision, il ne la prend pas. Dimensionner une couverture exige les positions réelles, les mandats, la liquidité des instruments et le coût de portage — rien de tout cela n'est dans le périmètre. |
| **Pas de modélisation de la liquidité ni des contraintes contractuelles** | Les scénarios supposent qu'on peut arbitrer librement. En réalité un contrat pluriannuel ou un fournisseur qualifié unique contraint fortement les options. |
| **Volatilité supposée log-normale dans le Monte Carlo** | Les queues réelles sont plus épaisses. Le P90 est donc probablement optimiste. Une copule de Student ou un bootstrap historique corrigeraient ce point. |
| **Corrélation supposée constante** | Elle augmente en période de stress — précisément quand le risque compte le plus. La fourchette est donc probablement sous-estimée dans les scénarios extrêmes. |
| **Pas d'optimisation de sourcing** | Le benchmark aluminium compare des voies, il ne résout pas un problème d'allocation sous contraintes de disponibilité, de qualité d'alliage et de capacité fournisseur. |
| **Facteurs d'émission non audités** | Ordres de grandeur publics. Un usage réel demande les facteurs validés de l'entreprise. |
| **Paramètres CBAM à revérifier** | Le règlement a été amendé plusieurs fois ; calendrier et périmètre doivent être confrontés au texte en vigueur. |
| **Horizon unique de six mois** | Pas de structure par terme. Un acheteur raisonne aussi à 12 et 18 mois pour les engagements. |
| **Tableau de bord non couvert par les tests unitaires** | C'est une couche d'affichage ; elle est validée par exécution du script en intégration continue. |

---

## Ce que je ferais ensuite

Par ordre de valeur ajoutée décroissante :

1. **Brancher des données réelles** sur les métaux de base via le Pink Sheet,
   et vérifier si les conclusions tiennent. C'est le test qui compte.
2. **Passer en données journalières** pour la volatilité. Environ 2 800
   observations au lieu de 130 : le gradient boosting pourrait alors battre
   l'EWMA, et il faudrait le remesurer plutôt que le supposer.
3. **Queues épaisses et corrélation conditionnelle** dans le Monte Carlo,
   pour arrêter de sous-estimer les scénarios extrêmes.
4. **Structure par terme** sur plusieurs horizons, pour coller aux échéances
   réelles d'engagement.
5. **Backtest des alertes** : combien auraient été utiles, combien étaient du
   bruit. Un moteur d'alertes qu'on ne mesure pas finit ignoré, et je n'ai pas
   de données réelles pour faire cette mesure aujourd'hui.
