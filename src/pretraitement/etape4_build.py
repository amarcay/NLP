"""
Étape 4b – Conversion des données originenom.com vers le format processed

Transforme :
  data/raw/noms_originenom.json          → format [{name, origins}]
  data/raw/origins_noms_originenom.json  → format {id: texte}

En :
  data/processed/etape4_textes_reformules.json
  → [{variants, origin_ids, texte_final, source}]

Même format que etape2_textes_reformules.json pour compatibilité avec l'indexeur.
Chaque nom est un groupe solo (un seul texte par nom, déjà en français).
"""

import json
from pathlib import Path

_ROOT = Path(__file__).parent.parent.parent

INPUT_NOMS    = _ROOT / "data/raw/noms_originenom.json"
INPUT_ORIGINS = _ROOT / "data/raw/origins_noms_originenom.json"
OUTPUT_PATH   = _ROOT / "data/processed/etape4_textes_reformules.json"

# --- Chargement ---
with open(INPUT_NOMS, encoding="utf-8") as f:
    noms_data = json.load(f)

with open(INPUT_ORIGINS, encoding="utf-8") as f:
    origins_data = json.load(f)

print(f"Noms chargés    : {len(noms_data)}")
print(f"Origines chargés: {len(origins_data)}")

# --- Conversion ---
results = []
empty = 0

for entry in noms_data:
    name       = entry["name"]
    origin_ids = entry["origins"]
    texte      = origins_data.get(origin_ids[0], "") if origin_ids else ""

    if not texte.strip():
        empty += 1

    results.append({
        "variants":    [name],
        "origin_ids":  origin_ids,
        "texte_final": texte,
        "source":      "originenom",
    })

# --- Sauvegarde ---
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n=== Bilan ===")
print(f"Entrées total   : {len(results)}")
print(f"Textes vides    : {empty}")
print(f"Sauvegardé dans : {OUTPUT_PATH}")

# Exemple
print("\n=== Exemple : martin ===")
for r in results:
    if "martin" in r["variants"]:
        print(f"Texte : {r['texte_final'][:400]}")
        break
