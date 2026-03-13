"""
Retrievers ChromaDB pour les noms de famille et les prénoms.

Utilisation dans une RAG chain :

    from src.rag.retriever import NomRetriever, PrenomRetriever

    nom    = NomRetriever()
    prenom = PrenomRetriever()

    # Recherche par similarité du nom
    res_nom    = nom.query("martin", n_results=1)
    res_prenom = prenom.query("marie", n_results=1)

    # Accès à la signification pour la prompt chain
    signification_nom    = res_nom[0]["texte_final"]
    signification_prenom = res_prenom[0]["texte_final"]

Chaque résultat est un dict :
    {
        "name":        str,   # variante trouvée dans l'index
        "group_id":    str,   # représentant du groupe
        "variants":    str,   # toutes les variantes (séparées par ", ")
        "texte_final": str,   # signification / étymologie
        "source":      str,   # "original", "fusionne" ou "concatene_erreur"
        "distance":    float, # distance cosine (0 = identique)
    }
"""

from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# Racine du projet : src/rag/ → src/ → NLP/
_ROOT      = Path(__file__).parent.parent.parent
INDEX_DIR  = str(_ROOT / "data" / "indexes")
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


class _BaseRetriever:
    """Retriever générique sur une collection ChromaDB."""

    collection_name: str = ""

    def __init__(self):
        self._emb_fn = SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
        self._client = chromadb.PersistentClient(path=INDEX_DIR)
        self._col = self._client.get_collection(
            name=self.collection_name,
            embedding_function=self._emb_fn,
        )

    def query(self, name: str, n_results: int = 3) -> list[dict]:
        """
        Cherche les `n_results` entrées les plus proches du nom donné.

        Args:
            name:      le nom ou prénom à rechercher
            n_results: nombre de résultats retournés

        Returns:
            Liste de dicts avec name, group_id, variants, texte_final, source, distance.
        """
        res = self._col.query(
            query_texts=[name],
            n_results=min(n_results, self._col.count()),
            include=["metadatas", "distances", "documents"],
        )

        results = []
        for doc, meta, dist in zip(
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
        ):
            results.append({
                "name":        doc,
                "group_id":    meta.get("group_id", ""),
                "variants":    meta.get("variants", ""),
                "texte_final": meta.get("texte_final", ""),
                "source":      meta.get("source", ""),
                "distance":    round(dist, 4),
            })

        return results

    def get_exact(self, name: str) -> dict | None:
        """
        Recherche exacte par nom (insensible à la casse).
        Retourne None si le nom n'est pas dans l'index.
        """
        try:
            res = self._col.get(ids=[name.lower()], include=["metadatas"])
            if res["ids"]:
                meta = res["metadatas"][0]
                return {
                    "name":        name.lower(),
                    "group_id":    meta.get("group_id", ""),
                    "variants":    meta.get("variants", ""),
                    "texte_final": meta.get("texte_final", ""),
                    "source":      meta.get("source", ""),
                    "distance":    0.0,
                }
        except Exception:
            pass
        return None

    def count(self) -> int:
        return self._col.count()


class NomRetriever:
    """
    Retriever pour les noms de famille avec fallback en deux collections :
      1. noms_originenom (originenom.com — ~3 800 noms, textes courts et précis)
      2. noms_famille    (nomdefamille.com — ~21 700 noms, couverture complète)

    Stratégie :
      - get_exact : cherche dans originenom d'abord, puis noms_famille.
      - query     : cherche dans originenom, garde les résultats avec distance ≤ FALLBACK_DIST,
                    complète si besoin avec noms_famille. Les doublons sont dédupliqués.
    """

    FALLBACK_DIST = 0.15  # au-delà : considéré comme absent de originenom → chercher dans noms_famille

    def __init__(self):
        self._emb_fn = SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
        self._client = chromadb.PersistentClient(path=INDEX_DIR)
        self._col_orig   = self._client.get_collection("noms_originenom", embedding_function=self._emb_fn)
        self._col_family = self._client.get_collection("noms_famille",    embedding_function=self._emb_fn)

    def get_exact(self, name: str) -> dict | None:
        """Recherche exacte dans originenom puis noms_famille."""
        for col in (self._col_orig, self._col_family):
            try:
                res = col.get(ids=[name.lower()], include=["metadatas"])
                if res["ids"]:
                    meta = res["metadatas"][0]
                    return {
                        "name":        name.lower(),
                        "group_id":    meta.get("group_id", ""),
                        "variants":    meta.get("variants", ""),
                        "texte_final": meta.get("texte_final", ""),
                        "source":      meta.get("source", ""),
                        "distance":    0.0,
                    }
            except Exception:
                continue
        return None

    def query(self, name: str, n_results: int = 3) -> list[dict]:
        """
        Cherche dans originenom d'abord.
        Si le meilleur résultat dépasse FALLBACK_DIST, complète avec noms_famille.
        """
        def _query_col(col, n):
            res = col.query(
                query_texts=[name],
                n_results=min(n, col.count()),
                include=["metadatas", "distances", "documents"],
            )
            return [
                {
                    "name":        doc,
                    "group_id":    meta.get("group_id", ""),
                    "variants":    meta.get("variants", ""),
                    "texte_final": meta.get("texte_final", ""),
                    "source":      meta.get("source", ""),
                    "distance":    round(dist, 4),
                }
                for doc, meta, dist in zip(
                    res["documents"][0], res["metadatas"][0], res["distances"][0]
                )
            ]

        results_orig = _query_col(self._col_orig, n_results)

        # Si originenom n'a rien de proche, chercher dans noms_famille
        if not results_orig or results_orig[0]["distance"] > self.FALLBACK_DIST:
            results_family = _query_col(self._col_family, n_results)
            # Fusionner en évitant les doublons (par name), originenom en priorité
            seen = {r["name"] for r in results_orig}
            merged = results_orig + [r for r in results_family if r["name"] not in seen]
            return sorted(merged, key=lambda r: r["distance"])[:n_results]

        return results_orig

    def count(self) -> int:
        return self._col_orig.count() + self._col_family.count()


class PrenomRetriever(_BaseRetriever):
    """Retriever pour les prénoms (étape 3)."""
    collection_name = "prenoms"
