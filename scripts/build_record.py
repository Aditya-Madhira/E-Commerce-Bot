"""Turn one raw Amazon-Reviews-2023 `meta_*` row into index records.

One product -> 1 text point + up to MAX_IMAGES image points, all living in the
same 768-d EmbeddingGemma-2 space and tied together by `parent_asin`.

This module only BUILDS the inputs (strings / URLs / payloads). It does not
call the model or the vector DB, so it is cheap to test and iterate on.
"""
import html
import json
import re
import sys
import uuid

MAX_IMAGES = 6          # image points per product
TEXT_BODY_CHARS = 3500  # ~900 tokens; leaves lots of headroom in the 8192 window
DESC_CHARS = 1200       # description share of the body (model-compat lists get long)
NS = uuid.UUID("6f1c1d0e-2b7a-4e55-9a0e-3d7f6f0c5a11")  # fixed namespace -> stable ids

# `details` keys we lift into first-class payload fields (lower-cased lookup).
DETAIL_LIFT = {
    "manufacturer": "manufacturer",
    "part number": "part_number",
    "item model number": "model_number",
    "date first available": "date_first_available",
}


def _ws(s):
    return re.sub(r"\s+", " ", html.unescape(str(s))).strip()


def parse_price(p):
    """price is float | None, but a handful of rows carry strings like '$12.99'."""
    if p is None:
        return None
    if isinstance(p, (int, float)):
        return float(p)
    m = re.search(r"\d[\d,]*\.?\d*", str(p))
    return float(m.group().replace(",", "")) if m else None


def clean_features(features):
    out = []
    for f in features or []:
        f = _ws(f)
        f = re.sub(r"^[^\w]+", "", f)  # strip decorative bullets such as '☪'
        f = _squash_code_lists(f)
        if f and not BOILERPLATE.match(f):
            out.append(f)
    return out


# Seller-boilerplate section labels: carry no product meaning, so we drop them
# from the text we embed (the raw description is still reachable via payload.details/raw).
BOILERPLATE = re.compile(
    r"^(why choose us|please note|warm tips?|notice|package (includes|list)|"
    r"does this fit (you|your) model\??|model cross reference|after[- ]sales?( service)?|"
    r"customer service|contact us)\b", re.I)
CODE_LIST = re.compile(r"(?:[A-Za-z0-9\-]{4,},){8,}[A-Za-z0-9\-]{4,}")


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _squash_code_lists(s, keep=6):
    """'A1,B2,C3,... x60' -> 'A1,B2,...,F6, (+54 more)'. Part/model lists are
    useful as exact-match payload, but 60 of them wreck the semantic embedding."""
    def f(m):
        items = m.group().split(",")
        return ",".join(items[:keep]) + f" (+{len(items) - keep} more)"
    return CODE_LIST.sub(f, s)


def clean_description(desc_lines, features):
    """description is a list of fragments. Merge 'Label:' + value pairs, drop
    boilerplate sections, drop anything already said in `features` or earlier
    (compared on alphanumerics only, so spacing/punctuation can't hide dupes),
    squash code lists, truncate."""
    lines = [_ws(x) for x in desc_lines or [] if _ws(x)]
    merged, i = [], 0
    while i < len(lines):
        if lines[i].rstrip().endswith(":") and i + 1 < len(lines):
            merged.append(f"{lines[i]} {lines[i + 1]}")
            i += 2
        else:
            merged.append(lines[i])
            i += 1
    feat_norm = [_norm(f) for f in features]
    seen, keep = set(), []
    for m in merged:
        if BOILERPLATE.match(m):
            continue
        n = _norm(m)
        # also try the value after "Label:" so 'Replace Parts: X' matches a feature 'Replace Parts:X'
        val = _norm(m.split(":", 1)[1]) if ":" in m else n
        if not n or n in seen or any(n in f or (val and len(val) > 15 and val in f) for f in feat_norm):
            continue
        seen.add(n)
        keep.append(_squash_code_lists(m))
    text = " ".join(keep)
    return text[:DESC_CHARS].rsplit(" ", 1)[0] + " ..." if len(text) > DESC_CHARS else text


def detail_lookup(details):
    return {k.lower(): v for k, v in (details or {}).items()}


def build_text_input(row, features, description, lifted):
    """EXACT string sent to the text encoder (the 'Document' format from the
    model card: `title: {title} | text: {content}`)."""
    title = _ws(row.get("title"))
    cats = [c for c in row.get("categories") or []]
    parts = []
    brand = row.get("store") or lifted.get("manufacturer")
    if brand:
        parts.append(f"Brand: {brand}.")
    if cats:
        parts.append("Category: " + " > ".join(cats) + ".")
    elif row.get("main_category"):
        parts.append(f"Category: {row['main_category']}.")
    if lifted.get("part_number"):
        parts.append(f"Part number: {lifted['part_number']}.")
    if lifted.get("model_number") and lifted.get("model_number") != lifted.get("part_number"):
        parts.append(f"Model number: {lifted['model_number']}.")
    if features:
        parts.append("Features: " + " ".join(f"- {f}" for f in features))
    if description:
        parts.append("Description: " + description)
    body = " ".join(parts)[:TEXT_BODY_CHARS]
    return f"title: {title} | text: {body}"


def build_records(row):
    asin = row["parent_asin"]
    features = clean_features(row.get("features"))
    description = clean_description(row.get("description"), features)
    details = row.get("details") or {}
    dl = detail_lookup(details)
    lifted = {name: _ws(dl[k]) for k, name in DETAIL_LIFT.items() if k in dl and isinstance(dl[k], str)}
    cats = row.get("categories") or []
    price = parse_price(row.get("price"))
    imgs = row.get("images") or []

    # Fields on EVERY point -> filters (price/category/brand/rating) work no
    # matter which modality matched. Kept small on purpose.
    common = {
        "parent_asin": asin,
        "title": _ws(row.get("title")),
        "brand": row.get("store") or lifted.get("manufacturer"),
        "main_category": row.get("main_category"),
        "categories": cats,
        "category_path": " > ".join(cats) if cats else None,
        "category_leaf": cats[-1] if cats else None,
        "price": price,
        "has_price": price is not None,
        "average_rating": row.get("average_rating"),
        "rating_number": row.get("rating_number"),
        "n_images": len(imgs),
        "thumbnail_url": imgs[0].get("large") if imgs else None,
        "product_url": f"https://www.amazon.com/dp/{asin}",
        "source_dataset": "Amazon-Reviews-2023/meta_Appliances",
    }

    text_in = build_text_input(row, features, description, lifted)
    text_point = {
        "id": str(uuid.uuid5(NS, f"{asin}:text")),
        "modality": "text",
        "embed_input": {"text": text_in},          # what the TEXT encoder sees
        "payload": {
            **common,
            "point_type": "text",
            "features": features,
            "description": description,
            "details": details,                     # full raw dict, for display
            "best_sellers_rank": details.get("Best Sellers Rank"),
            **{k: v for k, v in lifted.items()},
            "videos": row.get("videos") or [],
            "all_images": imgs,                     # every URL variant, for display
            "embedded_text": text_in,               # reproducibility / debugging
        },
    }

    image_points = []
    for i, im in enumerate(imgs[:MAX_IMAGES]):
        url = im.get("large") or im.get("hi_res") or im.get("thumb")
        if not url:
            continue
        image_points.append({
            "id": str(uuid.uuid5(NS, f"{asin}:img:{i}")),
            "modality": "image",
            "embed_input": {"image_url": url},      # what the VISION encoder sees (no text prefix)
            "payload": {
                **common,
                "point_type": "image",
                "image_index": i,
                "image_variant": im.get("variant"),
                "image_url_thumb": im.get("thumb"),
                "image_url_large": im.get("large"),
                "image_url_hi_res": im.get("hi_res"),
                "embedded_image_url": url,
            },
        })
    return [text_point] + image_points


if __name__ == "__main__":
    import gzip
    path, idx = sys.argv[1], int(sys.argv[2])
    with gzip.open(path, "rt") as f:
        for n, line in enumerate(f):
            if n == idx:
                row = json.loads(line)
                break
    recs = build_records(row)
    print("=" * 78, "\nPOINTS FOR THIS PRODUCT:", len(recs), "\n" + "=" * 78)
    t = recs[0]
    print("\n[TEXT POINT] id =", t["id"])
    print("--- string fed to TEXT encoder (%d chars) ---" % len(t["embed_input"]["text"]))
    print(t["embed_input"]["text"])
    p = dict(t["payload"]); p.pop("embedded_text"); p["all_images"] = f"<{len(p['all_images'])} image dicts>"
    p["videos"] = f"<{len(p['videos'])} videos>"
    print("\n--- text point payload (embedded_text omitted, shown above) ---")
    print(json.dumps(p, indent=1, ensure_ascii=False))
    for r in recs[1:]:
        print(f"\n[IMAGE POINT {r['payload']['image_index']}] id = {r['id']}")
        print("  fed to VISION encoder:", r["embed_input"]["image_url"], " (no text prefix)")
    r = recs[1]
    print("\n--- image point payload (example: image 0) ---")
    print(json.dumps(r["payload"], indent=1, ensure_ascii=False))
