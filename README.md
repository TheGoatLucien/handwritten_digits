# Handwritten Digits

Du perceptron au CNN : reconnaissance de chiffres manuscrits (MNIST).

## 1. Présentation du projet

## 2. Structure du dépôt

## 3. Comment lancer le projet
### Installation
### Notebooks
### Application Flask
Depuis la racine du dépôt, avec l'environnement virtuel activé :

```
flask --app app/app run
```

Puis ouvrir http://127.0.0.1:5000 et envoyer une image au format MNIST (28 × 28 pixels, chiffre blanc sur fond noir), par exemple `tests/images/7_0.png`. La page affiche le chiffre prédit et la probabilité de chacun des 10 chiffres. Le modèle `models/best.keras` est chargé une seule fois, au démarrage.

La route `POST /predict` (champ de fichier `file`) répond aussi en JSON :
`{"prediction": 7, "confiance": 0.9999, "probabilites": [10 nombres]}`, ou `{"erreur": "..."}` avec le code 400 si l'image manque, n'est pas lisible ou ne fait pas 28 × 28 pixels.

On peut aussi dessiner un chiffre à la souris dans la page (bonus). La case « prétraitement corrigé » recadre et centre le dessin comme une image MNIST ; la case « enregistrer ce dessin » le garde dans `data/dessins/`. Le notebook `notebooks/04_bonus_dessins.ipynb` mesure ensuite la précision sur ces dessins, avant et après correction.

### Tests
Depuis la racine du dépôt, avec l'environnement virtuel activé :

```
pytest -v
```

Les tests vérifient que les images connues sont bien classées, que les entrées invalides sont refusées (code 400), que les 10 probabilités somment à 1, et que le dessin est bien préparé.

## 4. Protocole
Découpage entraînement / validation / test, graines, versions.

## 5. Palier 1 · Données et baseline

## 6. Palier 2 · MLP
### Tableau des essais
### Réponses aux questions d'explication

## 7. Palier 3 · CNN
### Tableau des essais
### Ablation et augmentation
### Ce que voient les filtres
### Analyse des 20 pires erreurs
### Pourquoi le CNN bat le MLP (ou pas)

## 8. Résultats finaux

| Modèle | Erreur validation (%) | Erreur test (%) |
|---|---|---|
| Baseline |  |  |
| Meilleur MLP |  |  |
| Meilleur CNN |  |  |

## 9. Palier 4 · Application

## 10. Bonus · Mes chiffres dessinés

## 11. Limites et conclusion

## 12. Sources
