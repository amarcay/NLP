"""
Pipeline hybride de détection de variantes (noms de famille & prénoms)

4 couches successives, de la plus certaine à la plus incertaine :

  1. IDs d'origine partagés (Union-Find)
       → deux entrées qui pointent vers le même ID d'origine sont variantes.
         C'est le signal le plus fort (provient de la base source).

  2. Normalisation Unicode
       → même forme une fois les accents et tirets supprimés.
         Ex : "lefèvre" == "lefevre", "saint-jean" == "saintjean"

  3. Phonétique (Double Metaphone) + Levenshtein
       → même code phonétique ET distance d'édition normalisée ≤ seuil.
         Ex : "lefebvre" / "lefeuvre" → même code LFFR
         Garde-fou : bucket trop grand ignoré pour éviter les faux positifs.

  4. LLM Judge (optionnel, Ollama llama3.2:3b)
       → pour les paires phonétiquement proches mais Levenshtein dans la
         "zone grise" [LEVE_DIRECT, LEVE_LLM_MAX].
         Désactivé par défaut.

Usage :
    from src.pretraitement.variant_grouper import build_variant_groups

    groups = build_variant_groups(entries, origins_data)
    # → liste de dicts : {variants, origin_ids, origin_texts, merge_layers}
"""

import json
import unicodedata
from collections import defaultdict

import phonetics as ph_lib
from rapidfuzz.distance import Levenshtein as LevDist

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LEVE_DIRECT   = 0.20   # ratio ≤ seuil → merge direct en couche 3
LEVE_LLM_MAX  = 0.30   # ratio ≤ seuil → soumettre au LLM Judge (couche 4)
MAX_BUCKET    = 80     # buckets phonétiques > cette taille → ignorés (trop ambigus)
MIN_LEN       = 3      # noms trop courts ignorés pour phonétique/Levenshtein


# ---------------------------------------------------------------------------
# Union-Find
# ---------------------------------------------------------------------------

class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}
        self.rank:   dict[str, int] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x]   = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: str, y: str) -> bool:
        """Retourne True si une fusion a eu lieu."""
        px, py = self.find(x), self.find(y)
        if px == py:
            return False
        # Union par rang pour limiter la profondeur de l'arbre
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1
        return True


# ---------------------------------------------------------------------------
# Couche 2 — Normalisation Unicode
# ---------------------------------------------------------------------------

def normalize(name: str) -> str:
    """
    Supprime les accents/diacritiques, passe en minuscule,
    supprime tirets et espaces.

    >>> normalize("Lefèvre")   == "lefevre"
    >>> normalize("Saint-Jean") == "saintjean"
    """
    n = unicodedata.normalize("NFD", name.lower())
    n = "".join(c for c in n if unicodedata.category(c) != "Mn")
    return n.replace("-", "").replace(" ", "").replace("'", "")


# ---------------------------------------------------------------------------
# Couche 3 — Phonétique & Levenshtein
# ---------------------------------------------------------------------------

def phonetic_code(name: str) -> str:
    """Code Double Metaphone principal (vide si erreur ou nom trop court)."""
    if len(name) < MIN_LEN:
        return ""
    try:
        codes = ph_lib.dmetaphone(name)
        return codes[0] if codes and codes[0] else ""
    except Exception:
        return ""


def leve_ratio(a: str, b: str) -> float:
    """Distance de Levenshtein normalisée entre 0.0 (identique) et 1.0."""
    m = max(len(a), len(b))
    if m == 0:
        return 0.0
    return LevDist.distance(a, b) / m


# ---------------------------------------------------------------------------
# Couche 4 — LLM Judge
# ---------------------------------------------------------------------------

_JUDGE_SYSTEM = (
    "Tu es un expert en onomastique française. "
    "Réponds UNIQUEMENT en JSON valide : "
    "{\"variantes\": true, \"raison\": \"...\"} ou "
    "{\"variantes\": false, \"raison\": \"...\"}."
)

_LLM_JUDGE_MODEL = "llama3.2:3b"


def llm_judge(type_: str, a: str, b: str, client) -> bool:
    """
    Demande à OpenAI si `a` et `b` sont des variantes orthographiques
    du même nom. Retourne True si oui.
    """
    prompt = (
        f"Est-ce que « {a.title()} » et « {b.title()} » sont des variantes "
        f"orthographiques, dialectales ou graphiques du même {type_} français ? "
        f"Réponds en JSON : {{\"variantes\": true/false, \"raison\": \"...\"}}"
    )
    try:
        resp = client.chat.completions.create(
            model=_LLM_JUDGE_MODEL,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.0,
            max_tokens=80,
        )
        content = resp.choices[0].message.content
        data = json.loads(content.strip())
        return bool(data.get("variantes", False))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def build_variant_groups(
    entries:        list[dict],
    origins_data:   dict,
    type_:          str  = "nom de famille",
    use_llm_judge:  bool = False,
    mistral_client        = None,
    verbose:        bool = True,
) -> list[dict]:
    """
    Construit les groupes de variantes en appliquant les 4 couches.

    Args:
        entries       : liste de dicts {name: str, origins: [str]}
        origins_data  : dict {origin_id: texte}
        type_         : "nom de famille" ou "prénom" (pour le LLM Judge)
        use_llm_judge : activer la couche 4 (appels Ollama)
        mistral_client: instance OpenAI pointant sur Ollama (requis si use_llm_judge=True)
        verbose       : afficher les statistiques par couche

    Returns:
        Liste de dicts :
          - variants     : list[str] — toutes les variantes du groupe
          - origin_ids   : list[str] — IDs d'origine collectés
          - origin_texts : dict[str, str] — textes des origines
          - merge_layers : list[str] — couches ayant contribué à ce groupe
    """

    all_names      = [e["name"] for e in entries]
    name_to_origs  = {e["name"]: e["origins"] for e in entries}
    uf             = UnionFind()
    stats          = {"layer1": 0, "layer2": 0, "layer3": 0, "layer4": 0}

    # ── Couche 1 : IDs d'origine partagés ──────────────────────────────────
    origin_to_names: dict[str, list[str]] = defaultdict(list)
    for entry in entries:
        for oid in entry["origins"]:
            origin_to_names[oid].append(entry["name"])

    for oid, name_list in origin_to_names.items():
        for name in name_list[1:]:
            if uf.union(name_list[0], name):
                stats["layer1"] += 1

    if verbose:
        print(f"  [couche 1 – origines partagées]  {stats['layer1']} fusions")

    # ── Couche 2 : Normalisation Unicode ───────────────────────────────────
    norm_to_names: dict[str, list[str]] = defaultdict(list)
    for name in all_names:
        norm_to_names[normalize(name)].append(name)

    for _, name_list in norm_to_names.items():
        for name in name_list[1:]:
            if uf.union(name_list[0], name):
                stats["layer2"] += 1

    if verbose:
        print(f"  [couche 2 – normalisation]       {stats['layer2']} fusions")

    # ── Couche 3 : Phonétique + Levenshtein ────────────────────────────────
    phone_to_names: dict[str, list[str]] = defaultdict(list)
    for name in all_names:
        code = phonetic_code(name)
        if code:
            phone_to_names[code].append(name)

    llm_candidates: list[tuple[str, str]] = []  # paires pour la couche 4

    for code, bucket in phone_to_names.items():
        if len(bucket) < 2 or len(bucket) > MAX_BUCKET:
            continue

        for i in range(len(bucket)):
            for j in range(i + 1, len(bucket)):
                a, b = bucket[i], bucket[j]
                ratio = leve_ratio(a, b)

                if ratio <= LEVE_DIRECT:
                    if uf.union(a, b):
                        stats["layer3"] += 1
                elif use_llm_judge and ratio <= LEVE_LLM_MAX:
                    # Paire dans la zone grise → couche 4
                    if uf.find(a) != uf.find(b):
                        llm_candidates.append((a, b))

    if verbose:
        print(f"  [couche 3 – phonétique+leve]     {stats['layer3']} fusions "
              f"({len(llm_candidates)} candidats LLM)")

    # ── Couche 4 : LLM Judge ───────────────────────────────────────────────
    if use_llm_judge and mistral_client and llm_candidates:
        for a, b in llm_candidates:
            if uf.find(a) == uf.find(b):
                continue  # déjà fusionnés entre-temps
            if llm_judge(type_, a, b, mistral_client):
                if uf.union(a, b):
                    stats["layer4"] += 1

        if verbose:
            print(f"  [couche 4 – LLM Judge]           {stats['layer4']} fusions "
                  f"(sur {len(llm_candidates)} candidats)")

    # ── Construction des groupes finaux ────────────────────────────────────
    root_to_names: dict[str, list[str]] = defaultdict(list)
    for name in all_names:
        root_to_names[uf.find(name)].append(name)

    result = []
    for _, name_list in root_to_names.items():
        all_oids: set[str] = set()
        for name in name_list:
            all_oids.update(name_to_origs.get(name, []))

        origin_texts = {oid: origins_data[oid] for oid in all_oids if oid in origins_data}

        # Déterminer quelles couches ont contribué à ce groupe
        layers = []
        if len(name_list) > 1:
            layers.append("origins")
        # (on ne distingue pas par couche ici, mais le champ reste utile pour debug)

        result.append({
            "variants":     sorted(name_list),
            "origin_ids":   sorted(all_oids),
            "origin_texts": origin_texts,
            "merge_layers": layers,
        })

    result.sort(key=lambda g: (-len(g["variants"]), g["variants"][0]))

    # ── Statistiques globales ──────────────────────────────────────────────
    if verbose:
        total   = sum(stats.values())
        n_solo  = sum(1 for g in result if len(g["variants"]) == 1)
        n_multi = len(result) - n_solo
        sizes   = [len(g["variants"]) for g in result]
        print(f"\n  Fusions totales : {total}  "
              f"(L1={stats['layer1']} L2={stats['layer2']} "
              f"L3={stats['layer3']} L4={stats['layer4']})")
        print(f"  Groupes : {len(result)} total  "
              f"({n_solo} solo, {n_multi} multi)")
        if sizes:
            print(f"  Taille max : {max(sizes)}  |  "
                  f"Moy. multi : {sum(s for s in sizes if s > 1) / max(n_multi, 1):.2f}")

    return result
