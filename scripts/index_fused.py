"""Fused-only demo index: ~N random Flipkart products, one EmbeddingGemma 2 vector each
(text + first image interleaved). Products whose image can't be downloaded fall back to text-only
input in the same vector space.   Usage: python scripts/index_fused.py [--n 500] [--seed 0]"""
import argparse, random, sys, time, uuid, os
from concurrent.futures import ThreadPoolExecutor
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
sys.path.insert(0, os.path.dirname(__file__))
from index_flipkart_qdrant import fetch_rows, parse, load_image, DATASET, MODEL

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--path", default="data/qdrant"); ap.add_argument("--collection", default="flipkart_fused")
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()

products = [parse(r) for r in fetch_rows(DATASET, 0)]
products = random.Random(a.seed).sample(products, min(a.n, len(products)))
print(f"{len(products)} random products (seed {a.seed})", flush=True)

model = SentenceTransformer(MODEL, config_kwargs={"audio_config": None})
enc = lambda x: model.encode(x, normalize_embeddings=True, batch_size=a.batch, show_progress_bar=False)
c = QdrantClient(path=a.path)
if c.collection_exists(a.collection): c.delete_collection(a.collection)
c.create_collection(a.collection, vectors_config={"fused": models.VectorParams(size=768, distance=models.Distance.COSINE)})

t0, n_img = time.time(), 0
with ThreadPoolExecutor(8) as pool:
    for i in range(0, len(products), a.batch):
        b = products[i:i + a.batch]
        ims = list(pool.map(lambda p: load_image(p["images"][0]) if p["images"] else None, b))
        docs = [f"title: {p['name']} | text: {p['text']}" for p in b]
        inputs = [{"text": d + " <|image|>", "image": [im]} if im is not None else d for d, im in zip(docs, ims)]
        n_img += sum(im is not None for im in ims)
        vecs = enc(inputs)
        pl = ("uniq_id", "name", "category", "top_category", "brand", "retail_price", "discounted_price", "rating", "url")
        c.upsert(a.collection, [models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, p["uniq_id"])), vector={"fused": v.tolist()},
            payload={**{x: p[x] for x in pl}, "image_url": p["images"][0] if p["images"] else None, "has_image": im is not None})
            for p, v, im in zip(b, vecs, ims)])
        print(f"{i + len(b)}/{len(products)}  with image: {n_img}  {time.time() - t0:.0f}s", flush=True)
print("done:", c.count(a.collection).count, "points ->", a.path, "/", a.collection)
c.close()
