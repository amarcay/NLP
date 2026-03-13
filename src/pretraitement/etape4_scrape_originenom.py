"""
Étape 4 – Scraping des noms de famille depuis originenom.com

Source : originenom.com/liste-des-noms/ (30 pages, ~4500 noms)
Pour chaque nom :
  - texte d'origine (section « L'origine »)
  - texte de sens (section « Le sens »)  →  fusionné en un seul texte étymologique

Sortie :
  data/raw/noms_originenom.json          → [{"name": str, "origins": ["ON_<slug>"]}, ...]
  data/raw/origins_noms_originenom.json  → {"ON_<slug>": "texte...", ...}

Format identique à names.json / origins.json pour compatibilité avec le pipeline existant.

Comportement de reprise automatique :
  Si CHECKPOINT_PATH existe → seuls les slugs non encore traités sont récupérés.
"""

import json
import os
import time
from pathlib import Path

_ROOT = Path(__file__).parent.parent.parent  # src/pretraitement/ → src/ → NLP/

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_URL   = "https://originenom.com"
INDEX_URL  = BASE_URL + "/liste-des-noms/"
N_PAGES    = 30

DELAY      = 0.8        # secondes entre deux requêtes
SAVE_EVERY = 50         # sauvegarde intermédiaire du checkpoint

CHECKPOINT_PATH  = _ROOT / "data/raw/noms_originenom_checkpoint.json"
NOMS_OUT         = _ROOT / "data/raw/noms_originenom.json"
ORIGINS_NOMS_OUT = _ROOT / "data/raw/origins_noms_originenom.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "fr-FR,fr;q=0.9",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_soup(url: str, retries: int = 3) -> BeautifulSoup | None:
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            if r.status_code == 200:
                return BeautifulSoup(r.text, "html.parser")
            print(f"  HTTP {r.status_code} pour {url}")
            return None
        except Exception as e:
            print(f"  Erreur tentative {attempt}/{retries} – {url} : {e}")
            if attempt < retries:
                time.sleep(2 * attempt)
    return None


def collect_slugs() -> list[str]:
    """Récupère tous les slugs depuis les 30 pages de l'index."""
    slugs: list[str] = []
    seen: set[str] = set()

    for page in range(1, N_PAGES + 1):
        url = INDEX_URL if page == 1 else f"{INDEX_URL}page/{page}/"
        print(f"Index page {page} : {url}")
        soup = get_soup(url)
        if soup is None:
            continue
        for a in soup.find_all("a", href=True):
            href = str(a["href"])
            if "/origine-du-nom/" in href:
                slug = href.split("/origine-du-nom/")[-1].rstrip("/")
                if slug and slug not in seen:
                    seen.add(slug)
                    slugs.append(slug)
        time.sleep(DELAY)

    print(f"Slugs collectés : {len(slugs)}")
    return slugs


def _section_text(responses: list, keyword: str) -> str:
    """
    Trouve le div.response dont le h2 précédent contient `keyword`
    et retourne son texte brut.
    """
    for div in responses:
        prev_h2 = div.find_previous_sibling("h2")
        if prev_h2 and keyword.lower() in prev_h2.get_text(strip=True).lower():
            return div.get_text(" ", strip=True)
    return ""


def scrape_nom_page(slug: str) -> dict | None:
    """
    Retourne un dict :
      {
        "slug":       str,
        "etymology":  str,   # fusion origine + sens
        "variants":   str,   # texte brut de la section variantes (pour info)
      }
    """
    soup = get_soup(f"{BASE_URL}/origine-du-nom/{slug}")
    if soup is None:
        return None

    responses = soup.find_all("div", class_="response")
    if not responses:
        return {"slug": slug, "etymology": "", "variants": ""}

    origine = _section_text(responses, "origine")
    sens    = _section_text(responses, "sens")

    # Fusion : origine + sens séparés par un espace si les deux existent
    etymology = " ".join(filter(None, [origine, sens])).strip()

    variantes = _section_text(responses, "variante")

    return {
        "slug":      slug,
        "etymology": etymology,
        "variants":  variantes,
    }


# ---------------------------------------------------------------------------
# Construction des sorties
# ---------------------------------------------------------------------------

def build_outputs(scraped: dict[str, dict]) -> tuple[list[dict], dict[str, str]]:
    """
    scraped : slug → données page

    Retourne :
      noms_list    : [{"name": str, "origins": ["ON_<slug>"]}, ...]
      origins_dict : {"ON_<slug>": texte, ...}
    """
    noms_list: list[dict] = []
    origins_dict: dict[str, str] = {}

    for slug, data in sorted(scraped.items()):
        origin_id = f"ON_{slug}"
        etymology = data.get("etymology", "")

        origins_dict[origin_id] = etymology
        noms_list.append({
            "name":    slug.replace("-", " "),   # ex. "de-la-tour" → "de la tour"
            "origins": [origin_id],
        })

    return noms_list, origins_dict


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    (_ROOT / "data/raw").mkdir(parents=True, exist_ok=True)

    # --- Chargement du checkpoint ---
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, encoding="utf-8") as f:
            checkpoint = json.load(f)
        scraped: dict[str, dict]  = checkpoint.get("scraped", {})
        all_slugs: list[str]      = checkpoint.get("all_slugs", [])
        print(f"Reprise détectée : {len(scraped)}/{len(all_slugs)} noms déjà traités.")
    else:
        scraped   = {}
        all_slugs = collect_slugs()
        print(f"Début du scraping : {len(all_slugs)} noms.")

    # --- Scraping des pages individuelles ---
    todo = [s for s in all_slugs if s not in scraped]
    print(f"À traiter : {len(todo)}")

    for i, slug in enumerate(todo, 1):
        data = scrape_nom_page(slug)
        if data is None:
            print(f"  [{i}/{len(todo)}] ÉCHEC : {slug}")
            scraped[slug] = {"slug": slug, "etymology": "", "variants": ""}
        else:
            etym_preview = data["etymology"][:80].replace("\n", " ") if data["etymology"] else "—"
            print(f"  [{i}/{len(todo)}] {slug} — {len(data['etymology'])} car.  {etym_preview}")
            scraped[slug] = data

        if i % SAVE_EVERY == 0:
            with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
                json.dump({"all_slugs": all_slugs, "scraped": scraped}, f, ensure_ascii=False, indent=2)
            print(f"  Checkpoint sauvegardé ({len(scraped)}/{len(all_slugs)})")

        time.sleep(DELAY)

    # Checkpoint final
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
        json.dump({"all_slugs": all_slugs, "scraped": scraped}, f, ensure_ascii=False, indent=2)

    # --- Construction des sorties ---
    noms_list, origins_dict = build_outputs(scraped)

    with open(NOMS_OUT, "w", encoding="utf-8") as f:
        json.dump(noms_list, f, ensure_ascii=False, indent=2)

    with open(ORIGINS_NOMS_OUT, "w", encoding="utf-8") as f:
        json.dump(origins_dict, f, ensure_ascii=False, indent=2)

    # --- Statistiques ---
    non_vides = sum(1 for v in origins_dict.values() if v)
    print(f"\n=== Résultats ===")
    print(f"Noms scrapés        : {len(scraped)}")
    print(f"Entrées noms.json   : {len(noms_list)}")
    print(f"Textes non vides    : {non_vides}")
    print(f"\nSauvegardé dans :")
    print(f"  {NOMS_OUT}")
    print(f"  {ORIGINS_NOMS_OUT}")


if __name__ == "__main__":
    main()
