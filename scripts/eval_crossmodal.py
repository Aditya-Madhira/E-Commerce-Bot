"""Eval: fused vs separate (text / image / RRF) retrieval, same-modality and cross-modal.
Corpus = products already in data/qdrant that have text, image and fused vectors.
Text query  = product name.   Image query = a DIFFERENT photo of the same product (2nd image).
Success = the query's own product is retrieved. Metrics: Hit@1, Hit@5, MRR."""
import io, sys, requests, numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
sys.path.insert(0, "scripts")
from index_flipkart_qdrant import fetch_rows, parse, load_image, DATASET, MODEL

c = QdrantClient(path="data/qdrant")
pts, off = [], None
while True:
    b, off = c.scroll("flipkart_products", limit=100, offset=off, with_vectors=True, with_payload=True)
    pts += b
    if off is None: break
c.close()
pts = [p for p in pts if {"text", "image", "fused"} <= set(p.vector)]
V = {k: np.array([p.vector[k] for p in pts]) for k in ("text", "image", "fused")}
by_uid = {p.payload["uniq_id"]: i for i, p in enumerate(pts)}

prods = {p["uniq_id"]: p for p in (parse(r) for r in fetch_rows(DATASET, 1000)) if p["uniq_id"] in by_uid}
uids = [u for u, p in prods.items() if len(p["images"]) >= 2]
with ThreadPoolExecutor(8) as ex: ims = list(ex.map(lambda u: load_image(prods[u]["images"][1]), uids))
keep = [(u, im) for u, im in zip(uids, ims) if im is not None]
print(f"corpus {len(pts)} products | queries {len(keep)} (name text + 2nd photo each)", flush=True)

m = SentenceTransformer(MODEL, config_kwargs={"audio_config": None})
enc = lambda x: m.encode(x, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
tgt = np.array([by_uid[u] for u, _ in keep])
Q_text = enc([f"task: search result | query: {prods[u]['name']}" for u, _ in keep])
Q_img = enc([{"text": "<|image|>", "image": [im]} for _, im in keep])

def ranks(S):  # rank position (0=best) of each query's own product
    return (S > S[np.arange(len(S)), tgt][:, None]).sum(1)
def rrf(*Ss, k=60):
    tot = 0
    for S in Ss: tot = tot + 1.0 / (k + 1 + np.argsort(np.argsort(-S, 1), 1))
    return tot
def row(label, S):
    r = ranks(S); print(f"  {label:<44} {np.mean(r<1):5.0%} {np.mean(r<5):5.0%}  {np.mean(1/(r+1)):.3f}")

print(f"\n{'':<46}Hit@1 Hit@5   MRR")
for name, Q in (("TEXT query (product name)", Q_text), ("IMAGE query (different photo)", Q_img)):
    S = {k: Q @ V[k].T for k in V}
    print(f"\n{name}")
    for k, lab in (("text", "text vectors"), ("image", "image vectors"), ("fused", "fused vectors")):
        kind = "same-modality" if (k == "text") == (Q is Q_text) and k != "fused" else ("cross-modal" if k != "fused" else "both")
        row(f"{lab} ({kind})", S[k])
    row("RRF (text + image vectors)", rrf(S["text"], S["image"]))
