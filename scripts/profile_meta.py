import gzip, json, sys, collections
path = sys.argv[1]
n=0; filled=collections.Counter(); types=collections.defaultdict(collections.Counter)
img_cnt=collections.Counter(); price_ok=0; desc_ok=0; hires=0; cat_len=collections.Counter()
with gzip.open(path,'rt') as f:
    for line in f:
        r=json.loads(line); n+=1
        for k,v in r.items():
            types[k][type(v).__name__]+=1
            if v not in (None,'',[],{}): filled[k]+=1
        img_cnt[len(r.get('images') or [])]+=1
        if r.get('price') is not None: price_ok+=1
        if r.get('description'): desc_ok+=1
        cat_len[len(r.get('categories') or [])]+=1
print("rows",n)
for k in types: print(f"{k:16s} filled {filled[k]/n:6.1%}  types {dict(types[k])}")
print("images per item:", sorted(img_cnt.items())[:8])
print("categories list length:", sorted(cat_len.items())[:6])
