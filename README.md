# Origines & Étymologie

Une application web intelligente permettant de rechercher un nom de famille et un prénom pour en obtenir l'étymologie, l'histoire et l'origine géographique. 

Ce projet repose sur un pipeline séquentiel où la donnée brute (scrappée) est affinée par des algorithmes NLP classiques et des modèles de langage avancés (IA Générative et RAG). L'application finale offre une interface interactive basée sur des **Agents LLMs (Agentic RAG)**.

## 🚀 Fonctionnalités Principales

1. **Collecte de données (Scraping)** : Récupération massive des noms et prénoms (plusieurs dizaines de milliers d'entrées) à partir de sites généalogiques et étymologiques (Jeantosti, BehindTheName, OrigineNom).
2. **Détection des variantes (Moteur NLP Hybride)** : Fusion des doublons et des variantes (ex: *Lefebvre* / *Lefèvre*) grâce à :
   - Algorithmes d'Union-Find
   - Normalisation graphique (Unicode)
   - Analyse phonétique (Double Metaphone) et Distance de Levenshtein
   - Jugement LLM pour les cas ambigus
3. **Synthèse et Traduction (IA)** : Utilisation de l'API OpenAI (`gpt-4o-mini`) et d'un modèle de traduction embarqué (`Helsinki-NLP/opus-mt-en-fr`) pour fusionner et traduire les textes en français.
4. **Indexation Vectorielle (RAG)** : Indexation sémantique sur **ChromaDB** via `paraphrase-multilingual-MiniLM-L12-v2`.
5. **Recherche « Agentic RAG »** : Le backend vérifie d'abord les correspondances exactes, puis consulte les voisins vectoriels, avec le modèle OpenAI `gpt-4o-mini` agissant comme juge pertinent ou comme fallback (si le nom n'existe pas en base).
6. **Anonymisation (NER)** : Module indépendant basé sur CamemBERT pour détecter et masquer les prénoms/noms dans les textes.

## 📋 Prérequis et Installation

Le projet utilise **`uv`** comme gestionnaire de dépendances et nécessite Python 3.13 ou supérieur.

```bash
# 1. Cloner le projet (si ce n'est pas déjà fait)
# git clone <votre_repo>
cd NLP

# 2. Installer les dépendances (l'environnement virtuel .venv sera créé ou mis à jour)
uv sync

# 3. Configurer les variables d'environnement
# Créer un fichier .env à la racine et y ajouter vos clés API
# OPENAI_API_KEY="..."
```

## 🛠️ Utilisation et Exécution

L'application expose une interface web avec un frontend HTML statique et un backend API (FastAPI).

```bash
uv run uvicorn src.api:app --reload --port 8000
```
*(Vous pourrez interagir avec la documentation interactive API via Swagger sur [http://localhost:8000/docs](http://localhost:8000/docs))*
*(L'interface web HTML sera servie directement sur [http://localhost:8000/](http://localhost:8000/))*

### Exécuter les scripts du Pipeline NLP (Prétraitement)
Si vous souhaitez exécuter ou relancer les étapes de regroupement de variantes et la génération de résumés OpenAI :

```bash
uv run python src/pretraitement/etape1_variants.py
uv run python src/pretraitement/etape2_resume.py
```
*Note : ces scripts intègrent un système de sauvegarde (checkpoint) pour reprendre automatiquement là où le processus s'est arrêté.*

## 📂 Structure du Projet

```
.
├── src/                          # Code source logiciel du projet
│   ├── api.py                    # Backend FastAPI (Orchestration RAG, LMM)
│   ├── app.py                    # Script de test Streamlit (Déprécié, UI sur FastAPI)
│   ├── name_dectector.py         # Modèle NER CamemBERT pour anonymisation PII
│   ├── pretraitement/            # Scripts de pipeline (Variants NLP, OpenAI synthèses)
│   ├── rag/                      # Logique pour interagir avec ChromaDB
│   └── frontend/                 # Dossier pour fichiers web statiques
├── data/                         # Dossier hébergeant les données (JSON / Index ChromaDB)
├── PIPELINE.md                   # Explications du pipeline pour des slides / architecure détaillée
├── pyproject.toml / uv.lock      # Fichiers de configuration des dépendances (uv)
└── .env                          # Configuration (clés API : OpenAI)
```

## 🧠 Technologies

* **NLP & ML** : SpaCy, Transformers, Gensim, NLTK, Sentence-Transformers, ChromaDB.
* **LLM** : Langchain, Langgraph, OpenAI (API), Ollama.
* **Backend Dev** : FastAPI, Pydantic, Uvicorn.
* **Data manipulation** : Pandas, Numpy, Faiss.
* **Frontend** : HTML, Vanilla CSS/JS.
