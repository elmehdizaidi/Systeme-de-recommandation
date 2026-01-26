🛍️ Ecommerce Recommendation System

Projet de recommandation e-commerce – base solide et évolutive

## 1. Objectif du projet

L'objectif de ce projet est de concevoir un système de recommandation e-commerce modulaire, capable de proposer des produits pertinents selon plusieurs points de vue :

- le comportement utilisateur
- le contenu visuel des produits
- à terme, la combinaison intelligente de plusieurs signaux

Le projet est pensé dès le départ comme évolutif, afin d'explorer progressivement différentes approches de recommandation utilisées en industrie.

## 2. État actuel du projet (base fonctionnelle)

À ce stade, le projet repose sur une architecture stable et fonctionnelle, permettant déjà de tester et comparer plusieurs moteurs de recommandation.

### 2.1 Recommandation basée sur les utilisateurs (Collaborative Filtering)

**Données :** historique d'achats (Instacart-like)

**Approche :**
- item–item similarity
- prise en compte du reorder rate
- fallback par popularité (cold start)

**Objectif :**
- recommander des produits cohérents avec l'historique d'un utilisateur

**Évaluation :**
- Precision@K
- Recall@K

### 2.2 Recommandation basée sur les images (Content-Based)

**Données :** catalogue e-commerce avec images produits

**Modèle :**
- CLIP (CNN + Transformer, pré-entraîné)

**Méthode :**
- extraction d'embeddings visuels
- similarité cosinus
- filtrage optionnel par catégorie (ex : vêtements)

**Objectif :**
- recommander des produits visuellement similaires
- cas d'usage typique : "produits similaires à celui-ci"

### 2.3 API de recommandation

Une API backend expose les différents moteurs :

- recommandation image
- recommandation utilisateur
- service d'images local (robuste, sans dépendance externe)

Cette API permet :

- la séparation claire entre modèles et interfaces
- l'ajout futur de nouveaux moteurs sans casser l'existant

### 2.4 Interface de visualisation

Un front simple permet :

- de tester les recommandations
- de visualiser les produits et images
- de comparer les moteurs

➡️ Le front est volontairement simple à ce stade, l'accent étant mis sur la qualité des moteurs.

## 3. Résultats finaux des modèles de recommandation

### 🔹 1. Modèle User-based / Collaborative Filtering

**(Item–Item + reorder boost + fallback popularité)**

**Configuration finale :**
- Item–Item similarity
- Boost des produits déjà rachetés (reordered)
- Fallback popularité pour stabilité
- Évaluation sur 5 000 utilisateurs

**Métriques finales :**
- Precision@10 ≈ 0.11
- Recall@10 ≈ 0.11

**Interprétation :**
- En moyenne, 1 produit pertinent sur 9–10 recommandés
- Très bon résultat pour :
  - données implicites
  - grand catalogue (~50k produits)
  - Comportement réaliste d'un moteur e-commerce orienté re-achat

### 🔹 2. Modèle Image-based / Content-Based (CLIP)

**Configuration finale :**
- Modèle : CLIP ViT-B/32
- Embeddings image (512D)
- Similarité cosinus
- Filtrage par catégorie (articleType)
- Évaluation sur 5 000 produits, 1 000 requêtes

**Métriques finales :**
- Precision@10 ≈ 0.96
- HitRate@10 ≈ 0.99 (après filtrage par catégorie)

**Interprétation :**
- Les produits recommandés sont quasi toujours du même type
- Très forte cohérence visuelle
- Parfait pour :
  - "Produits similaires"
  - Navigation catalogue
  - Cold-start (nouveaux produits)

## 4. Vision globale du projet

Le projet ne s'arrête pas à un seul algorithme.
Il est conçu comme un cadre expérimental pour explorer plusieurs axes de recommandation.

L'idée centrale est la suivante :

**Un bon moteur de recommandation n'est jamais unique, il est composé de plusieurs signaux combinés.**

## 5. Prochaines étapes prévues (roadmap)

### 🔹 Étape 1 — Hybridation des moteurs (priorité)

**Objectif :**
- combiner recommandation image et recommandation utilisateur

**Exemples :**
- utilisateur connu → poids fort sur l'historique
- utilisateur inconnu → poids fort sur le contenu
- score final = combinaison pondérée des moteurs

➡️ Cas réel utilisé par la majorité des plateformes e-commerce.

### 🔹 Étape 2 — Diversité et qualité des recommandations

**Objectif :**
- éviter des recommandations trop similaires
- améliorer l'expérience utilisateur

**Pistes :**
- diversification (MMR)
- pénalisation des doublons visuels
- exploration vs exploitation

### 🔹 Étape 3 — Ajout de nouveaux modules de recommandation

**Possibilités envisagées :**
- recommandation basée sur le texte (nom, description)
- recommandation par catégories / taxonomie
- popularité contextuelle (temps, saisonnalité)

### 🔹 Étape 4 — Autres datasets et cas d'usage

Le projet est conçu pour être agnostique aux données.

**Cas futurs possibles :**
- autre domaine que la mode (électronique, meubles)
- datasets publics différents
- simulation de données réelles e-commerce

### 🔹 Étape 5 — Scalabilité et performance

**Objectif :**
- se rapprocher d'un système industriel

**Axes possibles :**
- FAISS pour la recherche de voisins à grande échelle
- optimisation mémoire / latence
- cache des recommandations fréquentes

### 🔹 Étape 6 — Amélioration de l'interface

**Objectif :**
- rendre le système plus proche d'un vrai site e-commerce

**Idées :**
- recherche par nom de produit
- clic sur un produit → nouvelle recommandation
- comparaison entre moteurs
- affichage des scores
