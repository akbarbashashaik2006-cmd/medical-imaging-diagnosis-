"""Semantic Scholar literature search (optional, cached, never blocks the pipeline when offline)."""
from __future__ import annotations

import hashlib
import json
import os

import requests

from src import config as C

API = "https://api.semanticscholar.org/graph/v1/paper/search"


def search_literature(query: str, top_k: int = 3, year_min: int = 2015, timeout: float = 6.0) -> list[dict]:
    key = hashlib.md5(f"{query}|{top_k}|{year_min}".encode()).hexdigest()
    path = C.LIT_CACHE_DIR / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    if os.environ.get("LUCENT_OFFLINE", "0") == "1":
        return []
    headers = {"x-api-key": os.environ["SEMANTIC_SCHOLAR_API_KEY"]} if os.environ.get("SEMANTIC_SCHOLAR_API_KEY") else {}
    try:
        r = requests.get(API, params={"query": query, "limit": top_k * 4, "year": f"{year_min}-",
                                      "fields": "title,abstract,year,venue,url,citationCount"},
                         headers=headers, timeout=timeout)
        if r.status_code != 200:
            return []
        papers = [p for p in r.json().get("data", []) if p.get("abstract")]
    except requests.RequestException:
        return []
    papers.sort(key=lambda p: -(p.get("citationCount") or 0))
    out = [{"title": p["title"], "abstract": p["abstract"][:900], "year": p.get("year"), "venue": p.get("venue", ""),
            "url": p.get("url", ""), "citations": p.get("citationCount", 0), "source": "Semantic Scholar"}
           for p in papers[:top_k]]
    if out:
        path.write_text(json.dumps(out))
    return out
