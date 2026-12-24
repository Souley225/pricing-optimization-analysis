# Optimisation des prix d'un rayon

Quand un supermarché baisse le prix d'un jus d'orange, une partie des ventes gagnées vient des autres jus du même rayon. Ce projet mesure ces reports à partir de ventes réelles, puis choisit les prix des 11 produits **ensemble**.

**[Tester la démo](https://huggingface.co/spaces/sallsou/pricing-optimization)** (le premier chargement peut prendre une minute si le Space est en veille)

## Résultats

Données : 121 semaines de ventes, prix, promotions et marges, pour 11 produits dans 83 supermarchés de Chicago.

| Stratégie (prix moyen du rayon inchangé) | Profit estimé | Magasins perdants |
| --- | --- | --- |
| Produit par produit, sans voir les reports | +0,8 % | 26 sur 83 |
| **Les 11 produits ensemble** | **+4,6 %** | 0 |
| Les mêmes prix, si les clients réagissent 35 % moins que prévu | +2,8 % | 0 |

Ces gains sont calculés par le modèle. Seul un test en magasin pourrait les confirmer.

En revanche, les prévisions du modèle ont été vérifiées sur 25 semaines qu'il n'a pas vues. Sur 5 264 variations de prix de plus de 10 %, il prévoit le bon sens d'évolution des ventes dans 91 % des cas, à promotions connues.

![Matrice des élasticités](reports/elasticities.png)

*Exemple de lecture : si le Tropicana Premium 64 oz augmente de 1 %, ses ventes baissent de 2,5 % et celles du Florida's Natural montent de 0,9 %.*

## L'interface

| Page | Question |
| --- | --- |
| Décider | Quels prix changer sur les 83 magasins, et par lesquels commencer ? |
| Un magasin | Quelles étiquettes poser, et quel produit apporte le gain ? On peut aussi saisir ses propres prix. |
| Le rayon | Que rapporte chaque produit, et que changent les promotions sur 121 semaines ? |
| Reports | Si un prix monte, vers quels jus vont les clients ? |
| Le projet | Les prévisions tiennent-elles sur des semaines non vues, comment marche le modèle et comment est-il mis en ligne ? |

« Décider » et « Un magasin » lancent leurs calculs à la demande. Les plans se téléchargent en CSV.

## Méthode

1. **Demande.** Pour chaque produit, une régression log-log relie les ventes aux 11 prix du rayon, aux prix des deux semaines précédentes (les clients stockent pendant les promotions), aux promotions et à la saison, avec un effet fixe par magasin.
2. **Incertitude.** Les coefficients sont combinés à un a priori bayésien. Les semaines voisines sont regroupées dans le calcul de la variance, car leurs erreurs se ressemblent.
3. **Magasins.** Chaque magasin a sa propre sensibilité au prix, ramenée vers la moyenne quand ses données sont peu précises.
4. **Optimisation.** SLSQP maximise le profit du rayon sur 500 tirages du modèle, avec une pénalité sur le risque. Les prix restent dans la plage déjà pratiquée par le magasin, et le prix moyen du rayon n'augmente pas.

### L'élasticité est-elle causale ?

| Méthode | Élasticité moyenne |
| --- | --- |
| Régression simple | −2,79 |
| Effets fixes magasin | −2,94 |
| Modèle complet | −2,93 |
| Double machine learning (LightGBM) | −2,89 |
| Effets fixes magasin et semaine | −1,92 |
| Placebo : prix de la semaine suivante | −0,22 |

La méthode la plus stricte donne un effet plus faible, et le placebo n'est pas tout à fait nul. Une partie de l'effet mesuré n'est donc sans doute pas causale. C'est la raison du test avec des clients 35 % moins sensibles.

### Limites

- Les données ne montrent pas les clients qui partent chez un concurrent. Autoriser une hausse du prix moyen donne donc des gains trop optimistes.
- Les prix datent du début des années 1990.

## Lancer le projet

Python 3.11 ou plus.

```bash
pip install -r requirements-dev.txt

dvc repro    # données, modèle, évaluation (environ 30 secondes)
pytest

uvicorn pricing.api:app            # API, documentation sur http://localhost:8000/docs
streamlit run pricing/app.py       # interface, dans un second terminal
```

Exemple d'appel :

```bash
curl -X POST localhost:8000/optimize -H "Content-Type: application/json" \
  -d '{"store": 2, "max_change": 0.10, "max_index_change": 0}'
```

| Fichier | Rôle |
| --- | --- |
| `pricing/data.py` | prépare le panel magasin, produit, semaine |
| `pricing/demand.py` | modèle de demande |
| `pricing/robustness.py` | comparaison des méthodes d'estimation, placebo |
| `pricing/optimize.py` | optimisation des prix du rayon |
| `pricing/evaluate.py` | test sur les semaines futures, comparaison des stratégies |
| `pricing/analytics.py` | indicateurs du rayon : marges, promotions, calendrier des remises |
| `pricing/api.py`, `pricing/app.py` | API FastAPI et interface Streamlit |

Chaque push sur `master` lance les tests, puis met à jour la démo.

## Données et licence

Les données viennent de la chaîne Dominick's Finer Foods : A. Montgomery (1997), *Creating Micro-Marketing Pricing Strategies Using Supermarket Scanner Data*, Marketing Science 16(4). Elles sont diffusées avec le paquet R [bayesm](https://cran.r-project.org/package=bayesm) (GPL ≥ 2) et ont été converties en Parquet et CSV.

Le code est sous licence [MIT](LICENSE).
