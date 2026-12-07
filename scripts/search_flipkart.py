"""Query the Flipkart Qdrant index: fused vs separate text+image (with RRF rank fusion)."""
import sys
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
query = sys.argv[1] if len(sys.argv) > 1 else "beer shampoo"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
c = QdrantClient(path="data/qdrant")
m = SentenceTransformer("google/embeddinggemma-2", config_kwargs={"audio_config": None})
qv = m.encode(f"task: search result | query: {query}", normalize_embeddings=True).tolist()
print(f"{c.count('flipkart_products').count} products indexed | query: {query!r} | top {K}\n")
def show(title, pts):
    print(title)
    for r in pts: print(f"  {r.score:.3f}  {r.payload['name'][:55]:<55} [{r.payload['top_category'][:18]}]")
    print()
q = lambda **kw: c.query_points("flipkart_products", query=qv, limit=K, **kw).points
show("A) FUSED vector (text+image in one)", q(using="fused"))
show("B1) SEPARATE: text vector only", q(using="text"))
show("B2) SEPARATE: image vector only", q(using="image"))
rrf = c.query_points("flipkart_products", limit=K, query=models.FusionQuery(fusion=models.Fusion.RRF),
    prefetch=[models.Prefetch(query=qv, using="text", limit=20), models.Prefetch(query=qv, using="image", limit=20)]).points
show("B3) SEPARATE text + image -> RRF rank fusion (score = RRF, not cosine)", rrf)
