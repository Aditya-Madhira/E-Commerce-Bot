"""Build the keyword (BM25) corpus for the products in the fused index -> data/bm25_corpus.json.
Each doc: uniq_id, text (name x2 + category + brand + description + specs, for BM25), snippet (for the LLM)."""
import json, re, sys, os
from qdrant_client import QdrantClient
sys.path.insert(0, os.path.dirname(__file__))
from index_flipkart_qdrant import fetch_rows, DATASET

c = QdrantClient(path="data/qdrant")
ids, off = set(), None
while True:
    b, off = c.scroll("flipkart_fused", limit=200, offset=off, with_payload=["uniq_id"])
    ids |= {p.payload["uniq_id"] for p in b}
    if off is None: break
c.close()
def snippet(desc, name, n=100):
    """Short, informative description for the LLM: drop the repeated name and store boilerplate."""
    d = re.sub(re.escape(name), "", desc, flags=re.I)
    d = re.sub(r"(for only )?rs\.?\s*[\d,]+(\.\d+)?", "", d, flags=re.I)  # list prices in boilerplate are misleading
    d = re.sub(r"key features of|buy [\w ]*(online)?|price:", "", d, flags=re.I)
    sents = [x.strip(" -:") for x in re.split(r"(?<=[.!?])\s+", d)]
    sents = [x for x in sents if x and not re.search(r"flipkart|online in india|shop online|for only|free shipping|cash on delivery|genuine products|30 day|specifications of", x, re.I)]
    out = " ".join(sents)[:n].strip()
    return out if re.search(r"[A-Za-z]{4}", out) else ""
docs = []
for r in fetch_rows(DATASET, 0):
    if r["uniq_id"] not in ids: continue
    clean = lambda s: re.sub(r"\s+", " ", str(s or "")).strip()
    desc, name = clean(r["description"]), clean(r["product_name"])
    cat = " ".join(clean(r["product_category_tree"]).strip('[]"').split(">>"))
    specs = re.sub(r'[{}\[\]"=>]|product_specification|key|value', " ", clean(r["product_specifications"]))
    brand = "" if clean(r["brand"]) in ("", "None") else clean(r["brand"])
    docs.append(dict(uniq_id=r["uniq_id"], text=f"{name} {name} {cat} {brand} {desc} {clean(specs)}",
                     snippet=snippet(desc, name)))
json.dump(docs, open("data/bm25_corpus.json", "w"))
print(len(docs), "docs ->", "data/bm25_corpus.json")
