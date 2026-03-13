"""
Étape 3b : Identification et regroupement des variantes de prénoms

Pipeline hybride en 4 couches (voir variant_grouper.py) :
  1. IDs d'origine partagés
  2. Normalisation Unicode
  3. Phonétique (Double Metaphone) + Levenshtein
  4. LLM Judge (optionnel)

Input  : data/raw/prenoms.json + data/raw/origins_prenoms.json
Output : data/processed/etape3_groupes_variantes.json
"""

import json
from pathlib import Path

from variant_grouper import build_variant_groups

_ROOT = Path(__file__).parent.parent.parent

# --- Chargement ---

with open(_ROOT / "data/raw/prenoms.json", encoding="utf-8") as f:
    prenoms_data = json.load(f)

with open(_ROOT / "data/raw/origins_prenoms.json", encoding="utf-8") as f:
    origins_data = json.load(f)

print(f"Prénoms chargés  : {len(prenoms_data)}")
print(f"Origines chargées: {len(origins_data)}")

# --- Pipeline hybride ---

print("\n=== Pipeline de détection de variantes ===")
result = build_variant_groups(
    entries       = prenoms_data,
    origins_data  = origins_data,
    type_         = "prénom",
    use_llm_judge = False,   # passer True + fournir mistral_client pour activer la couche 4
)

# --- Top 10 groupes ---

print("\n=== Top 10 groupes les plus grands ===")
for g in result[:10]:
    print(f"\nVariantes ({len(g['variants'])}): {', '.join(g['variants'])}")
    print(f"  IDs origine : {', '.join(g['origin_ids'][:5])}"
          f"{'...' if len(g['origin_ids']) > 5 else ''}")
    for oid, text in list(g["origin_texts"].items())[:1]:
        snippet = text[:200].replace("\n", " ")
        print(f"  Texte [{oid}]: {snippet}...")

# --- Sauvegarde ---

OUTPUT_PATH = _ROOT / "data/processed/etape3_groupes_variantes.json"
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(f"\nRésultat sauvegardé dans : {OUTPUT_PATH}")
