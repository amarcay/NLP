"""
Backend FastAPI — Origines & Étymologie

Endpoints :
  POST /api/search  → retrieval agentic + enrichissement → JSON
  POST /api/stream  → génération Ollama en SSE streaming

Lancer :
  uv run uvicorn src.api:app --reload --port 8000
"""

import asyncio
import json
import sys
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))
load_dotenv()

from src.rag.retriever import NomRetriever, PrenomRetriever

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL = "llama3.2:3b"
OLLAMA_BASE_URL = "http://localhost:11434/v1"

SYSTEM_PROMPT = (
    "Tu es un expert en généalogie, étymologie et onomastique française. "
    "On te fournit les origines d'un nom de famille et d'un prénom issus de bases de données spécialisées. "
    "Rédige un texte fluide et naturel qui présente l'histoire et les origines de la personne. "
    "Sois précis, informatif et agréable à lire. Réponds en français."
)

JUDGE_SYSTEM_PROMPT = (
    "Tu es un juge de pertinence pour un système RAG onomastique. "
    "Réponds UNIQUEMENT en JSON valide : {\"pertinent\": true, \"raison\": \"...\"} "
    "ou {\"pertinent\": false, \"raison\": \"...\"}. "
    "Sois strict : si le résultat concerne clairement un autre nom sans lien étymologique direct, réponds false."
)

DISTANCE_WARN   = 0.35
MIN_DESC_LENGTH = 80

_ETYM_KEYWORDS = (
    "origin", "étymol", "latin", "germani", "grec", "celtiq", "hébreux", "arabe",
    "vieux français", "ancien français", "racine", "dérivé de", "signifi", "sens du",
    "vient de", "issu de", "sobriquet", "nom de personne", "nom de baptême",
    "indo-européen", "occitan", "breton", "gascon", "normand",
)

# ---------------------------------------------------------------------------
# App & CORS
# ---------------------------------------------------------------------------

app = FastAPI(title="Origines & Étymologie")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
async def startup():
    """Pré-charge ChromaDB + sentence-transformers au démarrage pour éviter le cold start."""
    await asyncio.to_thread(get_retrievers)
    get_client()

# ---------------------------------------------------------------------------
# Singletons (lazy init)
# ---------------------------------------------------------------------------

_nom_retriever:    NomRetriever    | None = None
_prenom_retriever: PrenomRetriever | None = None
_client:           OpenAI          | None = None


def get_retrievers() -> tuple[NomRetriever, PrenomRetriever]:
    global _nom_retriever, _prenom_retriever
    if _nom_retriever is None:
        _nom_retriever    = NomRetriever()
        _prenom_retriever = PrenomRetriever()
    return _nom_retriever, _prenom_retriever


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    return _client


# ---------------------------------------------------------------------------
# Business logic (miroir de app.py, sans dépendances Streamlit)
# ---------------------------------------------------------------------------

def is_desc_insuffisante(texte: str) -> bool:
    t = texte.strip()
    if len(t) < MIN_DESC_LENGTH:
        return True
    t_lower = t.lower()
    prefixes = ("forme ", "variante ", "diminutif ", "augmentatif ", "féminin ", "masculin ")
    if any(t_lower.startswith(p) for p in prefixes) and len(t) < 150:
        return True
    if not any(kw in t_lower for kw in _ETYM_KEYWORDS):
        return True
    return False


def extraire_contexte_pertinent(query: str, texte_final: str) -> str:
    paragraphes = [p.strip() for p in texte_final.split("\n") if p.strip()]
    q_lower = query.lower()
    pertinents = [p for p in paragraphes if q_lower in p.lower()]
    if pertinents:
        return "\n".join(pertinents)
    mots = [m for m in q_lower.split() if len(m) > 3]
    if mots:
        par_mots = [p for p in paragraphes if any(m in p.lower() for m in mots)]
        if par_mots:
            return "\n".join(par_mots)
    return texte_final


def juge_pertinence(type_: str, query: str, result: dict) -> bool:
    prompt = (
        f"L'utilisateur a recherché le {type_} « {query.title()} ».\n"
        f"Le système RAG a retourné : « {result['name'].title()} »\n"
        f"Variantes du groupe : {result.get('variants', '')}\n"
        f"Distance cosine : {result['distance']:.4f}\n\n"
        f"Le terme recherché est-il une variante orthographique ou dialectale du résultat ?\n"
        f"Réponds en JSON : {{\"pertinent\": true/false, \"raison\": \"...\"}}"
    )
    try:
        resp = get_client().chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.0,
            max_tokens=120,
        )
        return bool(json.loads(resp.choices[0].message.content.strip()).get("pertinent", False))
    except Exception:
        return result["distance"] < DISTANCE_WARN


def _llm_fallback(type_: str, query: str) -> dict:
    prompt = (
        f"Donne l'étymologie, l'origine géographique et l'histoire du {type_} « {query.title()} » "
        f"en 4-6 phrases, en français. "
        f"Si tu ne connais pas ce {type_} précisément, dis-le clairement."
    )
    try:
        resp = get_client().chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.3,
            max_tokens=300,
        )
        texte = resp.choices[0].message.content.strip()
    except Exception:
        texte = f"Aucune information disponible pour « {query.title()} »."
    return {"name": query, "group_id": query, "variants": query.title(),
            "texte_final": texte, "source": "llm_fallback", "distance": 1.0}


def enrichir_description(type_: str, nom: str, desc_courte: str) -> str:
    prompt = (
        f"Le {type_} « {nom.title()} » a cette description : « {desc_courte} »\n"
        f"Elle est trop courte ou sans étymologie. "
        f"Rédige un paragraphe complet (4-6 phrases) sur l'étymologie, l'origine et l'histoire de ce {type_}."
    )
    resp = get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.3,
        max_tokens=300,
    )
    return resp.choices[0].message.content.strip()


def agentic_retrieve(type_: str, query: str, retriever) -> dict | None:
    exact = retriever.get_exact(query)
    if exact:
        return exact
    candidates = retriever.query(query, n_results=3)
    if not candidates:
        return _llm_fallback(type_, query)
    best = candidates[0]
    if best["distance"] > 0.05:
        if not juge_pertinence(type_, query, best):
            return _llm_fallback(type_, query)
    return best


def prepare_card(query: str, result: dict) -> dict:
    is_fallback = result.get("source") == "llm_fallback"
    is_exact    = result["distance"] < 0.05
    is_approx   = result["distance"] > DISTANCE_WARN

    if is_fallback:
        match_type  = "llm_fallback"
        description = result["texte_final"]
    else:
        match_type  = "exact" if is_exact else ("approx" if is_approx else "similar")
        description = extraire_contexte_pertinent(query, result["texte_final"])

    variants = [v.strip() for v in result["variants"].split(",") if v.strip()]
    return {
        "query":       query,
        "found_name":  result["name"],
        "match_type":  match_type,
        "distance":    round(result["distance"], 4),
        "description": description,
        "variants":    variants,
        "source":      result.get("source", ""),
    }


def build_prompt(nom_q: str, res_nom: dict | None,
                 prenom_q: str, res_prenom: dict | None) -> str:
    def ctx(q, r):
        return extraire_contexte_pertinent(q, r["texte_final"]) if r else ""

    if res_nom and res_prenom:
        return (
            f"Nom de famille recherché : {nom_q.title()}\n"
            f"Variantes connues : {res_nom['variants']}\n"
            f"Contexte étymologique : {ctx(nom_q, res_nom)}\n\n"
            f"Prénom recherché : {prenom_q.title()}\n"
            f"Variantes connues : {res_prenom['variants']}\n"
            f"Contexte étymologique : {ctx(prenom_q, res_prenom)}\n\n"
            f"Rédige une présentation concise (3-5 phrases) centrée UNIQUEMENT sur les origines "
            f"de {prenom_q.title()} {nom_q.title()} tels qu'ils ont été saisis. "
            f"Ne parle pas des autres variantes du groupe."
        )
    if res_nom:
        return (
            f"Nom de famille recherché : {nom_q.title()}\n"
            f"Variantes connues : {res_nom['variants']}\n"
            f"Contexte étymologique : {ctx(nom_q, res_nom)}\n\n"
            f"Rédige une présentation concise des origines du nom {nom_q.title()} tel qu'il a été saisi."
        )
    return (
        f"Prénom recherché : {prenom_q.title()}\n"
        f"Variantes connues : {res_prenom['variants']}\n"
        f"Contexte étymologique : {ctx(prenom_q, res_prenom)}\n\n"
        f"Rédige une présentation concise des origines du prénom {prenom_q.title()} tel qu'il a été saisi."
    )


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class SearchRequest(BaseModel):
    nom:    str = ""
    prenom: str = ""


class StreamRequest(BaseModel):
    prompt: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/search")
async def search(req: SearchRequest):
    nom_q    = req.nom.strip().lower()
    prenom_q = req.prenom.strip().lower()

    nom_ret, prenom_ret = get_retrievers()

    # Retrieval nom + prénom en parallèle
    res_nom, res_prenom = await asyncio.gather(
        asyncio.to_thread(agentic_retrieve, "nom de famille", nom_q,    nom_ret)    if nom_q    else asyncio.sleep(0, result=None),
        asyncio.to_thread(agentic_retrieve, "prénom",         prenom_q, prenom_ret) if prenom_q else asyncio.sleep(0, result=None),
    )

    # Enrichissement en parallèle si nécessaire
    async def enrichir_si_besoin(type_: str, query: str, res: dict) -> dict:
        if res and res.get("source") != "llm_fallback":
            ctx = extraire_contexte_pertinent(query, res["texte_final"])
            if is_desc_insuffisante(ctx):
                res["texte_final"] = await asyncio.to_thread(enrichir_description, type_, query, ctx)
        return res

    res_nom, res_prenom = await asyncio.gather(
        enrichir_si_besoin("nom de famille", nom_q,    res_nom)    if res_nom    else asyncio.sleep(0, result=None),
        enrichir_si_besoin("prénom",         prenom_q, res_prenom) if res_prenom else asyncio.sleep(0, result=None),
    )

    card_nom    = prepare_card(nom_q,    res_nom)    if res_nom    else None
    card_prenom = prepare_card(prenom_q, res_prenom) if res_prenom else None
    prompt      = build_prompt(nom_q, res_nom, prenom_q, res_prenom)

    return {"nom": card_nom, "prenom": card_prenom, "prompt": prompt}


@app.post("/api/stream")
def stream_analysis(req: StreamRequest):
    def generate() -> Iterator[str]:
        stream = get_client().chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": req.prompt},
            ],
            temperature=0.4,
            max_tokens=400,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield f"data: {json.dumps({'text': delta})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Static files — monté en dernier pour ne pas masquer les routes /api
_FRONTEND = Path(__file__).parent / "frontend"
if _FRONTEND.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND), html=True), name="frontend")
