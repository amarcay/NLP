"""
Indexation ChromaDB des noms de famille et prénoms

Crée deux collections persistantes :
  - "noms_famille" : à partir de data/processed/etape2_textes_reformules.json
  - "prenoms"      : à partir de data/processed/etape3_textes_reformules.json

Stratégie :
  - Un document par variante (pas par groupe) → une recherche sur n'importe
    quelle variante du groupe retourne le bon résultat.
  - Vecteur  = embedding du nom seul (paraphrase-multilingual-MiniLM-L12-v2)
  - Metadata = texte_final, variants, source, group_id, nb_variants

Usage :
  python src/indexer.py [--reset]
    --reset : supprime et recrée les collections existantes

Après indexation, les retrievers sont accessibles via :
  client = chromadb.PersistentClient("data/indexes")
  col    = client.get_collection("noms_famille", embedding_function=emb_fn)
  res    = col.query(query_texts=["martin"], n_results=3)
"""

import argparse
import json
import os
import time
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Racine du projet : src/rag/ → src/ → NLP/
_ROOT = Path(__file__).parent.parent.parent

INDEX_DIR  = str(_ROOT / "data" / "indexes")
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

COLLECTIONS = {
    "noms_famille":   str(_ROOT / "data" / "processed" / "etape2_textes_reformules.json"),
    "noms_originenom": str(_ROOT / "data" / "processed" / "etape4_textes_reformules.json"),
    "prenoms":        str(_ROOT / "data" / "processed" / "etape3_textes_reformules.json"),
}

BATCH_SIZE = 256   # documents par batch d'insertion


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_groups(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_documents(groups: list[dict]) -> tuple[list[str], list[str], list[dict]]:
    """
    Pour chaque variante de chaque groupe, produit :
      ids        : la variante elle-même (unique dans la collection)
      documents  : idem (c'est ce qui sera vectorisé)
      metadatas  : dict avec les informations du groupe

    Un document = le nom de la variante.
    Les métadonnées contiennent la signification et les autres variantes.
    """
    ids:       list[str]  = []
    documents: list[str]  = []
    metadatas: list[dict] = []

    seen_ids: set[str] = set()

    for group in groups:
        variants:    list[str] = group.get("variants", [])
        texte_final: str       = group.get("texte_final", "")
        source:      str       = group.get("source", "")
        origin_ids:  list[str] = group.get("origin_ids", [])

        # Représentant du groupe = première variante triée
        group_id = variants[0] if variants else ""

        meta = {
            "group_id":    group_id,
            "variants":    ", ".join(variants),       # str car ChromaDB exige str/int/float/bool
            "nb_variants": len(variants),
            "texte_final": texte_final,
            "source":      source,
            "nb_origins":  len(origin_ids),
        }

        for variant in variants:
            # Déduplication : un même nom peut apparaître dans plusieurs groupes
            if variant in seen_ids:
                continue
            seen_ids.add(variant)

            ids.append(variant)
            documents.append(variant)   # le nom seul est vectorisé
            metadatas.append(meta)

    return ids, documents, metadatas


def index_collection(
    client: chromadb.ClientAPI,
    emb_fn: SentenceTransformerEmbeddingFunction,
    collection_name: str,
    data_path: str,
    reset: bool,
) -> None:
    print(f"\n{'='*60}")
    print(f"Collection : {collection_name}")
    print(f"Source     : {data_path}")

    if not os.path.exists(data_path):
        print(f"  ⚠  Fichier introuvable, collection ignorée.")
        return

    # --- Suppression si reset ---
    if reset:
        try:
            client.delete_collection(collection_name)
            print(f"  Collection '{collection_name}' supprimée.")
        except Exception:
            pass

    # --- Création ou récupération ---
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"},
    )

    existing_count = collection.count()
    if existing_count > 0 and not reset:
        print(f"  Collection déjà peuplée ({existing_count} docs). Utilisez --reset pour recréer.")
        return

    # --- Chargement et préparation ---
    groups = load_groups(data_path)
    print(f"  Groupes chargés  : {len(groups)}")

    ids, documents, metadatas = build_documents(groups)
    print(f"  Documents à indexer : {len(ids)}")
    print(f"  (une entrée par variante, données du groupe en metadata)")

    # --- Insertion par batch ---
    t0 = time.time()
    for i in range(0, len(ids), BATCH_SIZE):
        batch_ids  = ids[i:i + BATCH_SIZE]
        batch_docs = documents[i:i + BATCH_SIZE]
        batch_meta = metadatas[i:i + BATCH_SIZE]

        collection.add(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_meta,
        )

        done = min(i + BATCH_SIZE, len(ids))
        elapsed = time.time() - t0
        speed = done / elapsed if elapsed > 0 else 0
        print(f"  [{done:>6}/{len(ids)}]  {elapsed:.1f}s  ({speed:.0f} docs/s)")

    total_elapsed = time.time() - t0
    print(f"  Indexation terminée en {total_elapsed:.1f}s")
    print(f"  Documents dans la collection : {collection.count()}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Indexation ChromaDB noms/prénoms")
    parser.add_argument("--reset", action="store_true", help="Supprime et recrée les collections")
    args = parser.parse_args()

    Path(INDEX_DIR).mkdir(parents=True, exist_ok=True)

    print(f"Modèle d'embedding : {MODEL_NAME}")
    print("Chargement du modèle...")
    emb_fn = SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
    print("Modèle chargé.")

    client = chromadb.PersistentClient(path=INDEX_DIR)

    for collection_name, data_path in COLLECTIONS.items():
        index_collection(client, emb_fn, collection_name, data_path, reset=args.reset)

    print("\n=== Bilan ===")
    for col in client.list_collections():
        print(f"  {col.name:20} : {col.count()} documents")
    print(f"\nIndex persisté dans : {INDEX_DIR}/")


if __name__ == "__main__":
    main()
