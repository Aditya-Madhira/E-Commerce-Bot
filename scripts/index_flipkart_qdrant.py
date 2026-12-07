"""Build a multimodal Qdrant index of the Flipkart products using EmbeddingGemma 2.

Each product becomes one Qdrant point with three named vectors (all in the same
768-d EmbeddingGemma 2 space, so a text query can search any of them):
  text   - product text only
  image  - first product image only
  fused  - text + image interleaved in one input

Usage:  python scripts/index_flipkart_qdrant.py [--limit N] [--dim 768]
"""
import argparse, io, json, re, sys, time, uuid
from concurrent.futures import ThreadPoolExecutor
import requests
from PIL import Image
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

DATASET = "gcp-acp/flipkart-raw-subset"  # kenthua/flipkart-raw-demo is identical (same uniq_ids)
MODEL = "google/embeddinggemma-2"
HF_ROWS = "https://datasets-server.huggingface.co/rows"


def fetch_rows(dataset, limit):
    rows, off = [], 0
    while True:
        j = requests.get(HF_ROWS, params=dict(dataset=dataset, config="default", split="train",
                                              offset=off, length=100), timeout=60).json()
        rows += [r["row"] for r in j["rows"]]
        off += 100
        if off >= j["num_rows_total"] or (limit and len(rows) >= limit):
            return rows[:limit] if limit else rows


def parse(row):
    try:
        cat = json.loads(row["product_category_tree"])[0]
    except Exception:
        cat = str(row["product_category_tree"] or "")
    try:
        imgs = json.loads(row["image"] or "[]")
    except Exception:
        imgs = []
    desc = re.sub(r"\s+", " ", row["description"] or "").strip()
    return dict(uniq_id=row["uniq_id"], name=row["product_name"], category=cat,
                top_category=cat.split(">>")[0].strip(), brand=row["brand"],
                retail_price=row["retail_price"], discounted_price=row["discounted_price"],
                rating=row["product_rating"], url=row["product_url"], images=imgs,
                text=f"{row['product_name']}. Category: {cat}. {desc}"[:3000])


def load_image(url):
    try:
        im = Image.open(io.BytesIO(requests.get(url, timeout=20).content)).convert("RGB")
        im.thumbnail((512, 512))
        return im
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dim", type=int, default=768, choices=[128, 256, 512, 768])
    ap.add_argument("--path", default="data/qdrant")
    ap.add_argument("--collection", default="flipkart_products")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    products = [parse(r) for r in fetch_rows(DATASET, a.limit)]
    print(f"{len(products)} products", flush=True)

    # Text + image encoders only (skip the 300M audio encoder). bf16 (model default); never fp16.
    model = SentenceTransformer(MODEL, config_kwargs={"audio_config": None})
    enc = lambda x: model.encode(x, truncate_dim=a.dim, normalize_embeddings=True,
                                 batch_size=a.batch, show_progress_bar=False)

    client = QdrantClient(path=a.path)
    if client.collection_exists(a.collection):
        client.delete_collection(a.collection)
    cfg = models.VectorParams(size=a.dim, distance=models.Distance.COSINE)
    client.create_collection(a.collection, vectors_config={"text": cfg, "image": cfg, "fused": cfg})

    t0, n_img = time.time(), 0
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(products), a.batch):
            batch = products[i:i + a.batch]
            ims = list(pool.map(lambda p: load_image(p["images"][0]) if p["images"] else None, batch))
            docs = [f"title: {p['name']} | text: {p['text']}" for p in batch]
            vecs = {"text": enc(docs)}
            ok = [k for k, im in enumerate(ims) if im is not None]
            n_img += len(ok)
            img_vec = {k: v for k, v in zip(ok, enc([{"text": "<|image|>", "image": [ims[k]]} for k in ok]))}
            fused_vec = {k: v for k, v in zip(ok, enc([{"text": docs[k] + " <|image|>", "image": [ims[k]]} for k in ok]))}
            points = []
            for k, p in enumerate(batch):
                vec = {"text": vecs["text"][k].tolist()}
                if k in img_vec:
                    vec["image"] = img_vec[k].tolist()
                    vec["fused"] = fused_vec[k].tolist()
                payload = {x: p[x] for x in ("uniq_id", "name", "category", "top_category", "brand",
                                             "retail_price", "discounted_price", "rating", "url")}
                payload["image_url"] = p["images"][0] if p["images"] else None
                points.append(models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, p["uniq_id"])),
                                                 vector=vec, payload=payload))
            client.upsert(a.collection, points)
            print(f"{i + len(batch)}/{len(products)}  images ok: {n_img}  {time.time() - t0:.0f}s", flush=True)
    print("done:", client.count(a.collection).count, "points in", a.path)


if __name__ == "__main__":
    main()
