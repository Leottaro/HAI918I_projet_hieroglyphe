# Projet hiéroglyphes

Projet du cours HAI918I consacré à la reconnaissance de caractères hiéroglyphiques à partir d'images.

## Installation

Créez et activez l’environnement Conda adapté à votre système. [Instructions d’installation](README_Conda.md)

## Utilisation

```bash
python src/dataset_process_app.py
```

Ouvrez une image ou un dossier, puis cliquez sur **Find Ka crops**. Vous pouvez sélectionner et déplacer les cadres, ou tracer un cadre manuellement avec Maj et le bouton gauche. **Update preview** affiche la découpe sélectionnée. **Save candidate crops** exporte les cadres affichés en PNG RGB à la taille indiquée, par défaut 160 × 160. Le fichier `metadata.jsonl` conserve les coordonnées sur l’image source.

## Filtre optionnel des découpes

Pour entraîner le filtre, enregistrez des découpes de plusieurs images dans `data/crop_filter` avec les étiquettes `character` et `background`. Lancez ensuite `python src/crop_filter.py`. Au prochain démarrage de l’interface, **Filter characters on export** utilise ce modèle pour filtrer l’export à 160 × 160. L’entraînement et l’inférence utilisent le même redimensionnement avec marges.
