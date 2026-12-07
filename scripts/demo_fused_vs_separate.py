"""3-product demo: fused (text+image in one vector) vs separate text / image vectors."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from index_flipkart_qdrant import fetch_rows, parse, load_image, DATASET, MODEL
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

K = 3
QUERIES = ["kids sportswear", "something to hang on a window", "gift set for men", "blue and white stripes"]
P = [parse(r) for r in fetch_rows(DATASET, 3)]
ims = [load_image(p["images"][0]) for p in P]
m = SentenceTransformer(MODEL, config_kwargs={"audio_config": None})
enc = lambda x: m.encode(x, normalize_embeddings=True, show_progress_bar=False)
docs = [f"title: {p['name']} | text: {p['text']}" for p in P]

v_text = enc(docs)
v_img = enc([{"text": "<|image|>", "image": [i]} for i in ims])
v_fused = enc([{"text": d + " <|image|>", "image": [i]} for d, i in zip(docs, ims)])

c = QdrantClient(":memory:")
cfg = models.VectorParams(size=768, distance=models.Distance.COSINE)
c.create_collection("fused", vectors_config=cfg)
c.create_collection("separate", vectors_config={"text": cfg, "image": cfg})
c.upsert("fused", [models.PointStruct(id=i, vector=v_fused[i].tolist(), payload={"name": P[i]["name"]}) for i in range(3)])
c.upsert("separate", [models.PointStruct(id=i, vector={"text": v_text[i].tolist(), "image": v_img[i].tolist()},
                                         payload={"name": P[i]["name"]}) for i in range(3)])
print("PRODUCTS:"); [print(f"  {i}: {p['name'][:60]}  [{p['top_category']}]") for i, p in enumerate(P)]

def q(coll, vec, using=None):
    return {r.id: r.score for r in c.query_points(coll, query=vec, using=using, limit=K).points}
def show(label, scores):
    print(f"  {label:<26}" + "  ".join(f"#{i}:{s:.3f}" for i, s in sorted(scores.items(), key=lambda x: -x[1])))

for query in QUERIES:
    qv = m.encode(f"task: search result | query: {query}", normalize_embeddings=True).tolist()
    print(f"\nQUERY: {query!r}   (ranked best -> worst)")
    show("FUSED (1 vector)", q("fused", qv))
    t, i = q("separate", qv, "text"), q("separate", qv, "image")
    show("SEPARATE: text vector", t)
    show("SEPARATE: image vector", i)
    show("SEPARATE: avg of both", {k: (t[k] + i[k]) / 2 for k in t})
