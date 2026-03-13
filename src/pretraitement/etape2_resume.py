"""
Étape 2 : Résumé et reformulation des textes de noms de famille

- Groupes avec 1 seul texte → conservé tel quel (source = "original")
- Groupes avec N textes     → fusion via OpenAI async (source = "fusionne")

Comportement :
  - Sans fichier de sortie existant → traitement complet.
  - Avec fichier existant → reprise : retraite "concatene_erreur" et "pending".
  - Pour forcer un re-traitement complet : supprimer le fichier de sortie.
"""

import asyncio
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

_ROOT = Path(__file__).parent.parent.parent

# --- Config ---

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL   = "gpt-4o-mini"

INPUT_PATH  = _ROOT / "data/processed/etape1_groupes_variantes.json"
OUTPUT_PATH = _ROOT / "data/processed/etape2_textes_reformules.json"

MAX_RETRIES = 5
RETRY_DELAY = 3    # secondes × numéro de tentative
SAVE_EVERY  = 50
CONCURRENT  = 15   # appels OpenAI simultanés

RETRYABLE = {"concatene_erreur", "pending"}

SYSTEM_PROMPT = (
    "Tu es un expert en étymologie et onomastique. "
    "On te donne plusieurs textes explicatifs associés à des variantes d'un même nom de famille. "
    "Tu dois les fusionner en un seul texte cohérent et fluide, "
    "en ne perdant aucune information importante (origine, étymologie, géographie, sens). "
    "Réponds uniquement avec le texte fusionné, sans introduction ni commentaire. "
    "N'ajoute jamais de phrase invitant à fournir des informations supplémentaires, "
    "ne formule aucune suggestion de recherche complémentaire, "
    "et ne termine pas le texte par une question ou une invitation au dialogue. "
    "Le texte doit être autonome et conclusif."
)


def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def format_eta(elapsed_sec: float, done: int, total: int) -> str:
    if done == 0:
        return "ETA: calcul..."
    rate = done / elapsed_sec
    remaining = (total - done) / rate
    mins, secs = divmod(int(remaining), 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"ETA: {hrs}h{mins:02d}m"
    return f"ETA: {mins}m{secs:02d}s"


async def fusionner_textes_async(
    client: AsyncOpenAI, variants: list[str], textes: dict[str, str]
) -> str:
    variantes_str = ", ".join(variants)
    textes_str = "\n\n".join(
        f"[Texte {i+1}]\n{t}" for i, t in enumerate(textes.values())
    )
    user_msg = (
        f"Variantes du nom : {variantes_str}\n\n"
        f"Textes à fusionner :\n{textes_str}"
    )
    response = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ],
        temperature=0.2,
        max_tokens=512,
    )
    return response.choices[0].message.content.strip()


async def appeler_openai_avec_retry_async(
    client: AsyncOpenAI, variants: list[str], textes: dict[str, str]
) -> tuple[str, str]:
    """Retourne (texte_final, source) avec source = 'fusionne' ou 'concatene_erreur'."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log(f"    → API OpenAI (tentative {attempt}/{MAX_RETRIES}) '{variants[0]}'...")
            t0 = time.time()
            texte = await fusionner_textes_async(client, variants, textes)
            elapsed = time.time() - t0
            log(f"    ✓ '{variants[0]}' en {elapsed:.1f}s ({len(texte)} chars)")
            return texte, "fusionne"
        except Exception as e:
            wait = RETRY_DELAY * attempt
            log(f"    ✗ Erreur tentative {attempt}/{MAX_RETRIES} '{variants[0]}': {e}")
            if attempt < MAX_RETRIES:
                await asyncio.sleep(wait)
    log(f"    ✗✗ Échec définitif '{variants[0]}', concaténation de secours.")
    return " | ".join(textes.values()), "concatene_erreur"


async def process_group(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    group: dict,
) -> dict:
    """Traite un groupe : texte unique conservé, multi-textes fusionnés via OpenAI."""
    variants     = group["variants"]
    origin_texts = group["origin_texts"]

    async with semaphore:
        if len(origin_texts) <= 1:
            texte_final = next(iter(origin_texts.values())) if origin_texts else ""
            source      = "original"
        else:
            texte_final, source = await appeler_openai_avec_retry_async(
                client, variants, origin_texts
            )

    return {
        "variants":    variants,
        "origin_ids":  group["origin_ids"],
        "texte_final": texte_final,
        "source":      source,
    }


async def main():
    client    = AsyncOpenAI(api_key=API_KEY)
    semaphore = asyncio.Semaphore(CONCURRENT)
    save_lock = asyncio.Lock()

    log(f"Chargement de {INPUT_PATH}...")
    with open(INPUT_PATH, encoding="utf-8") as f:
        groups_etape1 = json.load(f)
    log(f"  {len(groups_etape1)} groupes chargés.")

    etape1_index = {tuple(g["variants"]): g for g in groups_etape1}

    # ------------------------------------------------------------------ #
    # Mode reprise                                                         #
    # ------------------------------------------------------------------ #
    if os.path.exists(OUTPUT_PATH):
        log(f"Fichier de sortie existant détecté : {OUTPUT_PATH}")
        with open(OUTPUT_PATH, encoding="utf-8") as f:
            results: list[dict] = json.load(f)

        to_retry = [(i, r) for i, r in enumerate(results) if r["source"] in RETRYABLE]
        log(f"Mode reprise : {len(to_retry)} groupes à retraiter sur {len(results)} total.")

        if not to_retry:
            log("Rien à retraiter. Sortie.")
            return

        done_count = 0
        t_start    = time.time()
        total      = len(to_retry)

        async def retry_one(idx: int, entry: dict):
            nonlocal done_count
            key = tuple(entry["variants"])
            g1  = etape1_index.get(key)
            if g1 is None:
                log(f"  ⚠ Introuvable dans etape1 : {entry['variants'][0]}")
                return
            result = await process_group(client, semaphore, g1)
            async with save_lock:
                results[idx] = result
                done_count  += 1
                elapsed = time.time() - t_start
                eta = format_eta(elapsed, done_count, total)
                pct = done_count / total * 100
                log(f"[{done_count}/{total} — {pct:.1f}%] "
                    f"'{result['variants'][0]}' → {result['source']} | {eta}")
                if done_count % SAVE_EVERY == 0:
                    log(f"  Sauvegarde intermédiaire...")
                    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                        json.dump(results, f, ensure_ascii=False, indent=2)

        await asyncio.gather(*[retry_one(i, r) for i, r in to_retry])

    # ------------------------------------------------------------------ #
    # Mode traitement complet                                              #
    # ------------------------------------------------------------------ #
    else:
        multi  = sum(1 for g in groups_etape1 if len(g["origin_texts"]) > 1)
        single = len(groups_etape1) - multi
        log(f"Mode traitement complet.")
        log(f"  Groupes total        : {len(groups_etape1)}")
        log(f"  Groupes mono-texte   : {single} (→ copie directe)")
        log(f"  Groupes multi-textes : {multi}  (→ fusion OpenAI, {CONCURRENT} en parallèle)")

        results: list[dict] = [
            {
                "variants":    g["variants"],
                "origin_ids":  g["origin_ids"],
                "texte_final": "",
                "source":      "pending",
            }
            for g in groups_etape1
        ]

        done_count = 0
        t_start    = time.time()
        total      = len(groups_etape1)

        async def process_one(i: int, group: dict):
            nonlocal done_count
            result = await process_group(client, semaphore, group)
            async with save_lock:
                results[i] = result
                done_count += 1
                elapsed = time.time() - t_start
                eta = format_eta(elapsed, done_count, total)
                pct = done_count / total * 100
                log(f"[{done_count}/{total} — {pct:.1f}%] "
                    f"'{result['variants'][0]}' → {result['source']} | {eta}")
                if done_count % SAVE_EVERY == 0:
                    log(f"  Sauvegarde intermédiaire ({done_count}/{total})...")
                    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                        json.dump(results, f, ensure_ascii=False, indent=2)

        await asyncio.gather(*[process_one(i, g) for i, g in enumerate(groups_etape1)])

    # ------------------------------------------------------------------ #
    # Sauvegarde finale                                                    #
    # ------------------------------------------------------------------ #
    log(f"Sauvegarde finale dans {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    log(f"\n=== Bilan final ===")
    log(f"Total              : {len(results)}")
    log(f"  - original       : {sum(1 for r in results if r['source'] == 'original')}")
    log(f"  - fusionne       : {sum(1 for r in results if r['source'] == 'fusionne')}")
    log(f"  - concatene_erreur: {sum(1 for r in results if r['source'] == 'concatene_erreur')}")
    log(f"  - pending        : {sum(1 for r in results if r['source'] == 'pending')}")
    log(f"Fichier            : {OUTPUT_PATH}")

    log("\n=== Exemple : durand ===")
    for r in results:
        if "durand" in r["variants"]:
            log(f"Variantes : {r['variants']}")
            log(f"Source    : {r['source']}")
            log(f"Texte     : {r['texte_final'][:400]}")
            break


if __name__ == "__main__":
    asyncio.run(main())
