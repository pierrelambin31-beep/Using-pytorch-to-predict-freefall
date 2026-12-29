# Prédire une chute libre avec PyTorch

> **Ceci est un exercice d'apprentissage**, pas un projet abouti. Le code peut être amélioré : voir [Limites et améliorations](#limites-et-améliorations).

Le but est de comparer deux réseaux de neurones qui apprennent la hauteur `y(t)` d'un objet lancé vers le haut, à partir de 30 mesures bruitées prises entre 0 et 1,5 s :

- un **réseau sans physique** (MLP), entraîné uniquement sur les mesures ;
- un **PINN** (*physics-informed neural network*), qui doit aussi respecter l'équation du mouvement `d²y/dt² = −g`.

Les mesures sont simulées avec `y(t) = h₀ + v₀t − ½gt²`, où `h₀ = 1,5 m`, `v₀ = 8 m/s` et `g = 9,81 m/s²`, plus un bruit gaussien d'écart-type 0,05 m.

## Résultats

| | Réseau sans physique | PINN |
|---|---|---|
| Erreur RMS sur la hauteur | 6,5 m (de 0 à 3 s) | 0,056 m (de 0 à 4 s) |
| Écart maximal à −g, de 0 à 3 s | 16,2 m/s² | 0,23 m/s² |

Les deux réseaux suivent bien les mesures. Au-delà de 1,5 s, le réseau sans physique s'écarte de la solution exacte, alors que le PINN en reste proche.

| Réseau sans physique | PINN |
|---|---|
| ![Hauteur prédite par le réseau sans physique](mlp_freefall.png) | ![Hauteur prédite par le PINN](pinn_freefall.png) |
| ![Accélération prédite par le réseau sans physique](mlp_freefall_acceleration.png) | ![Accélération prédite par le PINN](pinn_freefall_acceleration.png) |

## Lancer les notebooks

Il faut Python 3.15 ou plus récent et [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Ouvrez ensuite `simpleMLP.ipynb` ou `simplePINN.ipynb` avec le noyau de l'environnement `.venv`, par exemple dans VS Code.

## Limites et améliorations

- **La comparaison n'est pas équitable.** Le MLP est entraîné par descente de gradient simple pendant 1 000 itérations, le PINN avec Adam pendant 10 000. Il faudrait le même optimiseur et le même nombre d'itérations.
- **Le PINN n'extrapole pas librement.** L'équation lui est imposée jusqu'à 4 s, donc sur tout l'intervalle où il est évalué.
- **Les erreurs RMS portent sur des durées différentes** (3 s et 4 s). Il faudrait aussi séparer la zone avec mesures de la zone sans mesures.
- **Une seule graine aléatoire est testée.** Plusieurs essais donneraient une idée de la variabilité.
- **Le poids du terme physique** (`lam = 0,15`) n'a pas fait l'objet d'une étude.
- **Du code est répété** entre les notebooks : données, réseau et calcul des dérivées.
