"""
Étape 1 : Identification et regroupement des variantes de noms de famille

Pipeline hybride en 4 couches (voir variant_grouper.py) :
  1. IDs d'origine partagés
  2. Normalisation Unicode
  3. Phonétique (Double Metaphone) + Levenshtein
  4. LLM Judge (optionnel)

Input  : data/raw/names.json + data/raw/origins.json
Output : data/processed/etape1_groupes_variantes.json
"""

import json
from pathlib import Path

from variant_grouper import build_variant_groups

_ROOT = Path(__file__).parent.parent.parent

# --- Chargement ---

with open(_ROOT / "data/raw/names.json", encoding="utf-8") as f:
    names_data = json.load(f)

with open(_ROOT / "data/raw/origins.json", encoding="utf-8") as f:
    origins_data = json.load(f)

print(f"Noms chargés     : {len(names_data)}")
print(f"Origines chargées: {len(origins_data)}")

# --- Pipeline hybride ---

print("\n=== Pipeline de détection de variantes ===")
result = build_variant_groups(
    entries       = names_data,
    origins_data  = origins_data,
    type_         = "nom de famille",
    use_llm_judge = True,
)

# --- Top 10 groupes ---

print("\n=== Top 10 groupes les plus grands ===")
for g in result[:10]:
    print(f"\nVariantes ({len(g['variants'])}): {', '.join(g['variants'])}")
    print(f"  IDs origine : {', '.join(g['origin_ids'][:5])}"
          f"{'...' if len(g['origin_ids']) > 5 else ''}")
    for oid, text in list(g["origin_texts"].items())[:1]:
        print(f"  Texte [{oid}]: {text[:200]}...")

# --- Exemple ---

print("\n=== Exemple : durand ===")
for g in result:
    if "durand" in g["variants"]:
        print(f"Variantes : {g['variants']}")
        print(f"IDs       : {g['origin_ids']}")
        for oid, text in g["origin_texts"].items():
            print(f"  [{oid}]: {text[:300]}")
        break

# --- Sauvegarde ---

output_path = _ROOT / "data/processed/etape1_groupes_variantes.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(f"\nRésultat sauvegardé dans : {output_path}")
