"""Image query against the Flipkart Qdrant index: fused vs separate vs RRF."""
import io, sys, requests
from PIL import Image
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
url = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
img = Image.open(io.BytesIO(requests.get(url, headers={"User-Agent": "image-search-demo/1.0"}, timeout=30).content)).convert("RGB")
img.thumbnail((512, 512))
c = QdrantClient(path="data/qdrant")
m = SentenceTransformer("google/embeddinggemma-2", config_kwargs={"audio_config": None})
qv = m.encode({"text": "<|image|>", "image": [img]}, normalize_embeddings=True).tolist()
print(f"{c.count('flipkart_products').count} products indexed | image query: {url} | top {K}\n")
def show(title, pts):
    print(title)
    for r in pts: print(f"  {r.score:.3f}  {r.payload['name'][:55]:<55} [{r.payload['top_category'][:18]}]")
    print()
q = lambda **kw: c.query_points("flipkart_products", query=qv, limit=K, **kw).points
show("A) FUSED vectors (text+image per product)", q(using="fused"))
show("B1) SEPARATE: image vectors (image -> image)", q(using="image"))
show("B2) SEPARATE: text vectors (image -> text, cross-modal)", q(using="text"))
show("B3) SEPARATE image + text -> RRF (score = RRF, not cosine)", c.query_points("flipkart_products", limit=K,
    query=models.FusionQuery(fusion=models.Fusion.RRF),
    prefetch=[models.Prefetch(query=qv, using="text", limit=20), models.Prefetch(query=qv, using="image", limit=20)]).points)
c.close()
