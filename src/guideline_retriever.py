"""FAISS retrieval over the ATS/IDSA 2019 Community-Acquired Pneumonia guideline.

The guideline is copyrighted, so its text is not in this repository. The index is built from the PDF placed at
src/rag/ATS.pdf (or from already extracted text in data/faiss/metadata.pkl) the first time it is needed.

Only guidance is indexed. The text is cut along the guideline's own structure (question -> recommendation, evidence,
rationale; tables; scope), and the author list, contents, page footers and reference list are left out. Before this,
the titles in the reference list were the best "matches" and were cited as if they were recommendations.
"""
from __future__ import annotations

import pickle
import re
import unicodedata
from functools import lru_cache

import faiss
import numpy as np

from src import config as C


SOURCE = "ATS/IDSA 2019"
MAX_CHARS = 800          # the embedding model reads about 256 tokens
MAX_RECOMMENDATION = 2000   # recommendations stay whole: a cited tail end such as "or c. were hospitalized" says nothing
# words the PDF extraction split at an fi / fl ligature: "classi fied", "in fluenza"
_LIGATURE = re.compile(r"\b(ampli|bene|classi|con|de|dif|ef|identi|insuf|levo|moxi|re|reaf|signi|speci|suf|antiin) (f[il]\w+)"
                       r"|\b(in) (fluenza\w*|filtrat\w+|flammat\w+)", re.I)
_FOOTER = re.compile(r"(?:e\d+ )?American Journal of Respiratory and Critical Care Medicine Volume \d+ Number \d+ \| \w+ \d+ \d{4}"
                     r"|American Thoracic Society Documents e\d+|Downloaded from \S+ by .{0,80}? on \d+ \w+ \d{4}"
                     r"|AMERICAN THORACIC SOCIETY DOCUMENTS")
_HEADING = re.compile(r"(?P<question>Question \d+: )|(?P<recommendation>Recommendations?(?: \d+\.\d)?\. (?=[A-Z\d]))"
                      r"|(?P<evidence>Summary of the evidence\. )|(?P<rationale>Rationale for the recommendation\. ?)"
                      r"|(?P<skip>Research needed in this area\. ?|Methods The guideline development|Conclusions Recommendations to help)"
                      r"|(?P<table>Table \d\. (?=2007 Infectious|Differences between|Initial Treatment))")   # captions, not "see Table 2."
_JOURNAL_REF = re.compile(r"\b(?:19|20)\d\d;\s?\d+(?:\s?\(\w+\))?:\s?\w+")


def is_reference_list(text: str) -> bool:
    """True for bibliography text ("Chest 2011;140:156-163"), which must never be cited as guidance."""
    return len(_JOURNAL_REF.findall(text)) >= 2


def _clean(t: str) -> str:
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"-\n(\w)", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = _LIGATURE.sub(lambda m: "".join(g for g in m.groups() if g), t)
    t = re.sub(r"(?<=\s),(?=\d+%)", "<", t)                                        # "resistance is ,25%"
    t = re.sub(r"(?<=count) ,(?= ?\d)|(?<=temperature) ,(?= ?\d)", " <", t).replace("36 8C", "36 \u00b0C")
    t = re.sub(r"(?<=: )d (?=[A-Za-z])|(?<=\b[oO][rR] )d (?=[A-Za-z])", "- ", t)      # list bullets
    t = re.sub(r"(?<=: )B (?=[a-z])|(?<=AND )B (?=[a-z])", "", t)
    return re.sub(r"(lactam|ampicillin) 1 (?=[a-z])", r"\1 + ", t, flags=re.I)      # "b-lactam 1 macrolide"


def _pages_from_pdf() -> list[tuple[int, str]]:
    from pypdf import PdfReader
    return [(n, _clean(p.extract_text() or "")) for n, p in enumerate(PdfReader(str(C.GUIDELINE_PDF)).pages, 1)]


def _pages_from_chunks() -> list[tuple[int, str]]:
    """Rebuild the page texts from the recovered chunks, which overlap by a few words."""
    with open(C.LEGACY_CHUNKS, "rb") as f:
        raw = pickle.load(f)
    pages: dict[int, str] = {}
    for c in raw:
        have, text = pages.get(int(c["page"]), ""), _clean(c["text"])
        if have.endswith("-"):         # a word cut at the line end is whole in the next chunk
            have = have[:-1]
        n = next((k for k in range(min(len(have), len(text), 120), 5, -1) if have.endswith(text[:k])), 0)
        pages[int(c["page"])] = f"{have} {text}".strip() if n == 0 else have + text[n:]
    return sorted(pages.items())


def _split(text: str, limit: int = MAX_CHARS) -> list[tuple[int, str]]:
    """(offset, piece) with pieces of at most `limit`, cut after a sentence or a graded recommendation."""
    out, start = [], 0
    while len(text) - start > limit:
        cuts = [m.end() for m in re.finditer(r"(?:[a-z)\]]{2}\.|evidence\)[;,.]?(?: or| and)?|;)\s", text[start:start + limit])]
        cut = max([c for c in cuts if c > limit // 3], default=text.rfind(" ", start, start + limit) - start + 1)
        out.append((start, text[start:start + cut].strip()))
        start += cut
    return out + [(start, text[start:].strip())]


def sections(pages: list[tuple[int, str]]) -> list[dict]:
    """Cut the guideline into citable passages: {text, page, source, section, question}."""
    body, starts = "", []
    for number, text in pages:
        starts.append((len(body), number))
        body += re.sub(r"\s+", " ", _FOOTER.sub(" ", text)).strip() + " "

    def page_at(pos):
        return max((s, n) for s, n in starts if s <= pos)[1]

    def page_end(pos):
        return min([s for s, _ in starts if s > pos], default=len(body))

    first = re.search(r"Overview In the more than", body)
    last = re.search(r"This clinical practice guideline was prepared by|References 1\. ", body)
    if not first or not last:
        raise RuntimeError("The guideline text does not have the expected structure (Overview ... References).")
    heads = [m for m in _HEADING.finditer(body, first.start(), last.start())]
    out, section, question, pos = [], "scope", "", first.start()

    def add(sec, a, b):
        for offset, piece in _split(body[a:b], MAX_RECOMMENDATION if sec == "recommendation" else MAX_CHARS) if sec != "skip" else []:
            if len(piece) >= 40 and not is_reference_list(piece):
                out.append({"text": piece, "page": page_at(a + offset), "source": SOURCE, "section": sec,
                            "question": "" if sec == "table" else question})

    for m in heads:
        if m.start() < pos:            # inside a table that was already added
            continue
        add(section, pos, m.start())
        kind, pos = m.lastgroup, m.end()
        if kind == "table":            # tables fill the rest of their page; the text then goes on where it stopped
            end = page_end(m.start())
            add("table", m.start(), end)
            pos = end
        elif kind == "question":
            question = body[m.start(): body.index("?", m.end()) + 1]
            section, pos = "skip", m.start() + len(question)
        else:
            section = kind
    add(section, pos, last.start())
    return out


def _load_chunks():
    pages = []
    try:
        pages = _pages_from_pdf()
    except Exception:
        pages = []
    if sum(len(t) for _, t in pages) < 50_000 and C.LEGACY_CHUNKS.exists():   # truncated PDF -> use recovered text
        pages = _pages_from_chunks()
    chunks = sections(pages) if pages else []
    for i, c in enumerate(chunks):
        c["chunk_id"] = i
    return chunks


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(C.EMBED_MODEL, device="cpu")


def embed(texts):
    v = embedder().encode(list(texts), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return v.astype(np.float32)


def build_index():
    chunks = _load_chunks()
    if not chunks:
        raise RuntimeError("No guideline text found (need src/rag/ATS.pdf or data/faiss/metadata.pkl).")
    vecs = embed(f"{c['question']} {c['text']}" for c in chunks)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(C.FAISS_INDEX))
    with open(C.FAISS_META, "wb") as f:
        pickle.dump(chunks, f)
    return index, chunks


@lru_cache(maxsize=1)
def load_index():
    if C.FAISS_INDEX.exists() and C.FAISS_META.exists():
        index = faiss.read_index(str(C.FAISS_INDEX))
        with open(C.FAISS_META, "rb") as f:
            chunks = pickle.load(f)
        if chunks and "section" in chunks[0]:      # an index from before the reference list was removed is rebuilt
            return index, chunks
    return build_index()


def retrieve_guidelines(query: str, top_k: int = 4, sections: tuple[str, ...] | None = None) -> list[dict]:
    """Best passages for the query, optionally only from some sections ("recommendation", "table", "scope", ...)."""
    index, chunks = load_index()
    scores, ids = index.search(embed([query]), len(chunks))
    hits = [{**chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0])
            if i >= 0 and (sections is None or chunks[i]["section"] in sections)]
    return hits[:top_k]


if __name__ == "__main__":
    idx, ch = build_index()
    print(f"Indexed {len(ch)} guideline chunks from pages {min(c['page'] for c in ch)}-{max(c['page'] for c in ch)}")
    for r in retrieve_guidelines("empiric antibiotic therapy outpatient without comorbidities"):
        print(f"p.{r['page']} ({r['score']:.2f}): {r['text'][:160]}")
