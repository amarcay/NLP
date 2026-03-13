"""
Étape 3 – Scraping des prénoms français

Source : behindthename.com (index /names/usage/french, pages 1-4)
Pour chaque prénom :
  - texte étymologique (div.namedef)
  - variantes et diminutifs listés sur la page

Sortie :
  data/raw/prenoms.json       → [{"name": "marie", "origins": ["P_marie", ...]}, ...]
  data/raw/origins_prenoms.json → {"P_marie": "texte...", ...}

Le format est identique à names.json / origins.json pour que
etape3_variantes.py et etape3_resume.py puissent les traiter sans modification.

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

BASE_URL   = "https://www.behindthename.com"
INDEX_URL  = BASE_URL + "/names/usage/french"
N_PAGES    = 4          # pages 1-4 de l'index français

DELAY      = 0.8        # secondes entre deux requêtes
SAVE_EVERY = 50         # sauvegarde intermédiaire du checkpoint

CHECKPOINT_PATH     = _ROOT / "data/raw/prenoms_checkpoint.json"
PRENOMS_OUT         = _ROOT / "data/raw/prenoms.json"
ORIGINS_PRENOMS_OUT = _ROOT / "data/raw/origins_prenoms.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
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


def collect_french_slugs() -> list[str]:
    """Récupère tous les slugs de prénoms de l'index français (pages 1-4)."""
    slugs: list[str] = []
    seen: set[str] = set()

    for page in range(1, N_PAGES + 1):
        url = INDEX_URL if page == 1 else f"{INDEX_URL}/{page}"
        print(f"Index page {page} : {url}")
        soup = get_soup(url)
        if soup is None:
            continue
        for a in soup.find_all("a", href=True):
            href = str(a["href"])
            if href.startswith("/name/") and href not in seen:
                seen.add(href)
                slug = href.removeprefix("/name/")
                slugs.append(slug)
        time.sleep(DELAY)

    print(f"Slugs collectés : {len(slugs)}")
    return slugs


def scrape_name_page(slug: str) -> dict | None:
    """
    Retourne un dict :
      {
        "slug": str,
        "display_name": str,
        "etymology": str,          # texte brut, peut être vide
        "variant_slugs": [str],    # slugs des variantes/diminutifs listés
      }
    """
    soup = get_soup(f"{BASE_URL}/name/{slug}")
    if soup is None:
        return None

    # Nom affiché (h1)
    h1 = soup.find("h1")
    display_name = h1.get_text(strip=True) if h1 else slug

    # Texte étymologique
    namedef = soup.find("div", class_="namedef")
    etymology = namedef.get_text(" ", strip=True) if namedef else ""

    # Variantes et diminutifs (blocs inforel dans relblurb)
    variant_slugs: list[str] = []
    relblurb = soup.find("div", class_="relblurb")
    if relblurb:
        for inforel in relblurb.find_all("div", class_="inforel"):
            title_span = inforel.find("span", class_="inforel-title")
            if title_span is None:
                continue
            title = title_span.get_text(strip=True)
            # On garde Variants et Diminutives (pas Other Languages)
            if title not in ("Variants", "Diminutives"):
                continue
            for a in inforel.find_all("a", class_="ngl"):
                href = str(a.get("href", ""))
                if href.startswith("/name/"):
                    v_slug = href.removeprefix("/name/")
                    if v_slug and v_slug != slug:
                        variant_slugs.append(v_slug)

    return {
        "slug": slug,
        "display_name": display_name,
        "etymology": etymology,
        "variant_slugs": variant_slugs,
    }


# ---------------------------------------------------------------------------
# Normalisation du nom de prénom
# ---------------------------------------------------------------------------

def normalize_name(_slug: str, display_name: str) -> str:
    """
    Utilise le nom affiché (display_name) en minuscules.
    BehindTheName ajoute un chiffre en exposant dans le h1 pour désambiguïser
    les noms identiques (ex. 'Jean1'). On supprime ce chiffre final.
    """
    import re
    name = display_name.lower().strip()
    name = re.sub(r"\d+$", "", name).strip()  # supprime '1' de 'jean1'
    return name


# ---------------------------------------------------------------------------
# Construction des sorties
# ---------------------------------------------------------------------------

def build_outputs(
    scraped: dict[str, dict]
) -> tuple[list[dict], dict[str, str]]:
    """
    scraped : slug → données page

    Retourne :
      prenoms_list  : [{"name": str, "origins": [str]}, ...]
      origins_dict  : {"P_slug": texte, ...}
    """
    # Ensemble des slugs que nous avons effectivement scrapés
    known_slugs = set(scraped.keys())

    # Pour chaque slug : liste des origin IDs associés
    name_to_origins: dict[str, list[str]] = {s: [] for s in known_slugs}

    origins_dict: dict[str, str] = {}

    for slug, data in scraped.items():
        origin_id = f"P_{slug}"

        # Stocker le texte d'origine s'il existe
        if data["etymology"]:
            origins_dict[origin_id] = data["etymology"]
            # Le prénom lui-même
            name_to_origins[slug].append(origin_id)

        # Propager l'origin_id aux variantes connues
        for v_slug in data["variant_slugs"]:
            if v_slug in known_slugs:
                if origin_id not in name_to_origins[v_slug]:
                    name_to_origins[v_slug].append(origin_id)

    # Prénoms qui n'ont aucune origine → on leur crée quand même un origin_id
    # avec une chaîne vide (pour garder la trace du prénom)
    for slug, data in scraped.items():
        if not name_to_origins[slug]:
            origin_id = f"P_{slug}"
            origins_dict[origin_id] = data["etymology"]  # peut être ""
            name_to_origins[slug].append(origin_id)

    prenoms_list = [
        {"name": normalize_name(slug, scraped[slug]["display_name"]), "origins": origins}
        for slug, origins in sorted(name_to_origins.items())
        if origins  # exclure prénoms sans aucune origine
    ]

    return prenoms_list, origins_dict


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    (_ROOT / "data/raw").mkdir(parents=True, exist_ok=True)

    # --- Chargement du checkpoint ---
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, encoding="utf-8") as f:
            checkpoint = json.load(f)
        scraped: dict[str, dict] = checkpoint.get("scraped", {})
        all_slugs: list[str]     = checkpoint.get("all_slugs", [])
        print(f"Reprise détectée : {len(scraped)}/{len(all_slugs)} prénoms déjà traités.")
    else:
        scraped    = {}
        all_slugs  = collect_french_slugs()
        print(f"Début du scraping : {len(all_slugs)} prénoms.")

    # --- Scraping des pages individuelles ---
    todo = [s for s in all_slugs if s not in scraped]
    print(f"À traiter : {len(todo)}")

    for i, slug in enumerate(todo, 1):
        data = scrape_name_page(slug)
        if data is None:
            print(f"  [{i}/{len(todo)}] ÉCHEC : {slug}")
            scraped[slug] = {
                "slug": slug,
                "display_name": slug,
                "etymology": "",
                "variant_slugs": [],
            }
        else:
            print(f"  [{i}/{len(todo)}] {data['display_name']} — {len(data['etymology'])} car., {len(data['variant_slugs'])} variantes")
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
    prenoms_list, origins_dict = build_outputs(scraped)

    with open(PRENOMS_OUT, "w", encoding="utf-8") as f:
        json.dump(prenoms_list, f, ensure_ascii=False, indent=2)

    with open(ORIGINS_PRENOMS_OUT, "w", encoding="utf-8") as f:
        json.dump(origins_dict, f, ensure_ascii=False, indent=2)

    # --- Statistiques ---
    print(f"\n=== Résultats ===")
    print(f"Prénoms scrapés          : {len(scraped)}")
    print(f"Entrées prenoms.json     : {len(prenoms_list)}")
    print(f"Entrées origins_prenoms  : {len(origins_dict)}")
    multi = sum(1 for p in prenoms_list if len(p["origins"]) > 1)
    print(f"Prénoms multi-origines   : {multi}")
    print(f"\nSauvegardé dans :")
    print(f"  {PRENOMS_OUT}")
    print(f"  {ORIGINS_PRENOMS_OUT}")


if __name__ == "__main__":
    main()
