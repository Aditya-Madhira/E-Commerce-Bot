"""Single RAG tool over the fused Flipkart index (EmbeddingGemma 2 text+image vectors in Qdrant)."""
import io, os, re, requests
from typing import Optional
from PIL import Image

_DB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "qdrant")
_state = {}


def _load():
    if not _state:  # lazy: heavy imports + model load happen on first search only
        from qdrant_client import QdrantClient
        from sentence_transformers import SentenceTransformer
        _state["db"] = QdrantClient(path=_DB)
        _state["model"] = SentenceTransformer("google/embeddinggemma-2", config_kwargs={"audio_config": None})
    return _state["db"], _state["model"]


def _num(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def search_products(query: str = "", image_url: str = "", category: str = "",
                    max_price: float = 0, top_k: int = 5) -> list[str]:
    """Search the product catalogue by meaning. Give a text `query`, an `image_url`, or both.

    Args:
        query: What the shopper wants, e.g. "beer shampoo" or "red cotton kurta for women".
        image_url: Optional http(s) link to a photo; finds visually/semantically similar products.
        category: Optional word to restrict results to, e.g. "Clothing" or "Kitchen".
        max_price: Optional maximum selling price in rupees. 0 means no limit.
        top_k: How many results to return (1-10, default 5).

    Returns:
        Up to top_k lines: "id | name | Rs price | category | rating | score".
    """
    if not query.strip() and not image_url:
        return ["Error: give a text query, an image_url, or both."]
    top_k = max(1, min(int(top_k or 5), 10))
    db, model = _load()
    img = None
    if image_url:
        try:
            img = Image.open(io.BytesIO(requests.get(image_url, headers={"User-Agent": "shop-agent/1.0"}, timeout=20).content)).convert("RGB")
            img.thumbnail((512, 512))
        except Exception as e:
            return [f"Error: could not load image ({type(e).__name__})."]
    if img is not None:
        text = f"task: search result | query: {query.strip()} <|image|>" if query.strip() else "<|image|>"
        qv = model.encode({"text": text, "image": [img]}, normalize_embeddings=True)
    else:
        qv = model.encode(f"task: search result | query: {query.strip()}", normalize_embeddings=True)
    filtered = bool(category or max_price)
    hits = db.query_points("flipkart_fused", query=qv.tolist(), using="fused",
                           limit=60 if filtered else top_k).points  # oversample so filters still leave top_k
    out = []
    for h in hits:
        p = h.payload
        price = _num(p.get("discounted_price")) or _num(p.get("retail_price"))
        if category and not set(re.findall(r"[a-z0-9]+", category.lower())) <= set(re.findall(r"[a-z0-9]+", p.get("category", "").lower())): continue
        if max_price and (price is None or price > max_price): continue
        cat = " > ".join(p.get("category", "").split(">>")[-2:]).strip()
        out.append(f"{p['uniq_id'][:8]} | {p['name'][:70]} | Rs {price:g} | {cat[:50]} | {p.get('rating')} | {h.score:.2f}"
                   if price is not None else f"{p['uniq_id'][:8]} | {p['name'][:70]} | price n/a | {cat[:50]} | {p.get('rating')} | {h.score:.2f}")
        if len(out) == top_k: break
    return out or ["No matching products found."]
