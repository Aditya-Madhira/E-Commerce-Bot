"""Retrieval metrics for semantic vs keyword vs hybrid (RRF) on the 500-product index.
Ground truth (no human labels): product class = the 2nd-to-last category segment (e.g. 'Track Pants').
Query = the class name; relevant = every indexed product in that class (classes with >= 3 products)."""
import sys, collections, numpy as np
sys.path.insert(0, ".")
from ecommerce_agent import tools as T

st = T._load(); pay, uids = st["pay"], st["uids"]
def cls(p):
    s = [x.strip() for x in p["category"].split(">>")]
    return s[-2] if len(s) > 1 else s[-1]
members = collections.defaultdict(set)
for u in uids: members[cls(pay[u])].add(u)
classes = {c: m for c, m in members.items() if len(m) >= 3}
Ks = (1, 3, 5, 10)
res = {r: {k: {"p": [], "r": []} for k in Ks} | {"mrr": []} for r in ("semantic", "keyword", "hybrid")}
for c, rel in classes.items():
    qv = st["model"].encode(f"task: search result | query: {c}", normalize_embeddings=True)
    sem = [h.payload["uniq_id"] for h in st["db"].query_points("flipkart_fused", query=qv.tolist(), using="fused", limit=len(uids)).points]
    sc = st["bm25"].get_scores(T._tok(c))
    kw = [uids[i] for i in sc.argsort()[::-1] if sc[i] > 0]
    rrf = {}
    for lst in (sem[:T.POOL], kw[:T.POOL]):
        for r, u in enumerate(lst): rrf[u] = rrf.get(u, 0) + 1 / (T.RRF_K + r + 1)
    hyb = sorted(rrf, key=rrf.get, reverse=True)
    for name, ranked in (("semantic", sem), ("keyword", kw), ("hybrid", hyb)):
        for k in Ks:
            hits = sum(u in rel for u in ranked[:k])
            res[name][k]["p"].append(hits / k); res[name][k]["r"].append(hits / len(rel))
        res[name]["mrr"].append(next((1 / (i + 1) for i, u in enumerate(ranked) if u in rel), 0))
sizes = [len(m) for m in classes.values()]
print(f"{len(classes)} queries (classes with >=3 products; avg {np.mean(sizes):.1f} relevant, max {max(sizes)})\n")
print(f"{'':<10}" + "".join(f"  P@{k:<2} R@{k:<2}" for k in Ks) + "   MRR")
for name in res:
    print(f"{name:<10}" + "".join(f"  {np.mean(res[name][k]['p']):.2f} {np.mean(res[name][k]['r']):.2f}" for k in Ks) + f"   {np.mean(res[name]['mrr']):.3f}")
