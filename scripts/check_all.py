import gzip, json, sys, statistics, collections
sys.path.insert(0, sys.argv[2])
from build_record import build_records
n=pts=img_pts=0; tl=[]; noimg=0; nocat=0; noprice=0; errs=0; nfeat_empty=0
with gzip.open(sys.argv[1],'rt') as f:
    for line in f:
        r=json.loads(line)
        try: recs=build_records(r)
        except Exception as e:
            errs+=1; print("ERR",r.get('parent_asin'),repr(e)); continue
        n+=1; pts+=len(recs); img_pts+=len(recs)-1
        tl.append(len(recs[0]['embed_input']['text']))
        p=recs[0]['payload']
        noimg+= p['n_images']==0; nocat+= not p['categories']; noprice+= not p['has_price']
ids=None
tl.sort()
print(f"products={n} errors={errs}  points={pts} (text={n}, image={img_pts})  avg img/product={img_pts/n:.2f}")
print(f"no images={noimg} ({noimg/n:.1%})  no categories={nocat} ({nocat/n:.1%})  no price={noprice} ({noprice/n:.1%})")
print(f"text chars: median={statistics.median(tl)} p90={tl[int(.9*n)]} p99={tl[int(.99*n)]} max={tl[-1]}  (~chars/4 = tokens)")
print(f"image tokens/product (280 ea): avg {280*img_pts/n:.0f}")
