"""Hybrid RAG tool: semantic (EmbeddingGemma 2 fused vectors in Qdrant) + keyword (BM25), merged with RRF."""
import io, json, os, re, requests
from typing import Optional
from PIL import Image

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_state = {}
_STOP = set("a an the and or for of to in on with by is are be me my i want need show find looking some any under over below above rs rupees please".split())
RRF_K, POOL = 60, 30  # RRF constant; candidates taken from each retriever before fusion


def _tok(s):
    toks = [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in _STOP]
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in toks]  # crude plural stem


def _load():
    if not _state:  # lazy: heavy imports + model load happen on first search only
        from qdrant_client import QdrantClient
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer
        db = QdrantClient(path=os.path.join(_ROOT, "data", "qdrant"))
        pay, off = {}, None
        while True:
            b, off = db.scroll("flipkart_fused", limit=200, offset=off, with_payload=True)
            pay.update({p.payload["uniq_id"]: p.payload for p in b})
            if off is None: break
        docs = json.load(open(os.path.join(_ROOT, "data", "bm25_corpus.json")))
        _state.update(db=db, pay=pay, uids=[d["uniq_id"] for d in docs],
                      snip={d["uniq_id"]: d["snippet"] for d in docs},
                      bm25=BM25Okapi([_tok(d["text"]) for d in docs]),
                      model=SentenceTransformer("google/embeddinggemma-2", config_kwargs={"audio_config": None}))
    return _state


def _num(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def search_products(query: str = "", image_url: str = "", category: str = "",
                    max_price: float = 0, top_k: int = 5) -> list[str]:
    """Hybrid search of the product catalogue (meaning-based + keyword). Give a text `query`, an `image_url`, or both.

    Args:
        query: What the shopper wants, e.g. "beer shampoo" or "red cotton kurta for women".
        image_url: Optional http(s) link to a photo; finds visually/semantically similar products.
        category: Optional word(s) to restrict results to, e.g. "Clothing" or "Kitchen".
        max_price: Optional maximum selling price in rupees. 0 means no limit.
        top_k: How many results to return (1-10, default 5).

    Returns:
        Lines "id | name | Rs price | category | rating | sem#N kw#N | description".
        sem#N / kw#N are the product's rank in the meaning-based and keyword searches
        (missing = not found by that search). Lines are ordered best-first by the combined rank.
    """
    q = (query or "").strip()
    if not q and not image_url:
        return ["Error: give a text query, an image_url, or both."]
    top_k = max(1, min(int(top_k or 5), 10))
    st = _load()
    img = None
    if image_url:
        try:
            img = Image.open(io.BytesIO(requests.get(image_url, headers={"User-Agent": "shop-agent/1.0"}, timeout=20).content)).convert("RGB")
            img.thumbnail((512, 512))
        except Exception as e:
            return [f"Error: could not load image ({type(e).__name__})."]
    m = st["model"]
    if img is not None:
        qv = m.encode({"text": f"task: search result | query: {q} <|image|>" if q else "<|image|>", "image": [img]}, normalize_embeddings=True)
    else:
        qv = m.encode(f"task: search result | query: {q}", normalize_embeddings=True)

    cat_words = set(re.findall(r"[a-z0-9]+", category.lower()))
    def ok(uid):  # category / price filters, applied to both retrievers
        p = st["pay"][uid]
        if cat_words and not cat_words <= set(re.findall(r"[a-z0-9]+", p.get("category", "").lower())): return False
        if max_price:
            price = _num(p.get("discounted_price")) or _num(p.get("retail_price"))
            if price is None or price > max_price: return False
        return True

    sem = [h.payload["uniq_id"] for h in st["db"].query_points("flipkart_fused", query=qv.tolist(), using="fused",
                                                                limit=len(st["uids"])).points]
    sem = [u for u in sem if ok(u)][:POOL]
    kw = []
    if q:  # keyword search needs text; an image-only query is semantic-only
        sc = st["bm25"].get_scores(_tok(q))
        kw = [st["uids"][i] for i in sc.argsort()[::-1] if sc[i] > 0 and ok(st["uids"][i])][:POOL]
    rrf = {}
    for lst in (sem, kw):
        for r, u in enumerate(lst): rrf[u] = rrf.get(u, 0) + 1 / (RRF_K + r + 1)
    out, seen = [], set()
    for u in sorted(rrf, key=rrf.get, reverse=True):
        p = st["pay"][u]
        price = _num(p.get("discounted_price")) or _num(p.get("retail_price"))
        if (p["name"], price) in seen: continue  # same listing twice in the catalogue
        seen.add((p["name"], price))
        cat = " > ".join(x.strip() for x in p.get("category", "").split(">>")[-2:])[:45]
        rating = p.get("rating") if _num(p.get("rating")) is not None else "-"
        ranks = " ".join(x for x in (f"sem#{sem.index(u) + 1}" if u in sem else "", f"kw#{kw.index(u) + 1}" if u in kw else "") if x)
        out.append(f"{u[:8]} | {p['name'][:65]} | {'Rs %g' % price if price is not None else 'price n/a'} | {cat} | "
                   f"rating {rating} | {ranks} | {st['snip'].get(u, '')}")
        if len(out) == top_k: break
    return out or ["No matching products found."]
