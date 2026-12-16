import json, re, sys, time, logging
from pathlib import Path
from rapidfuzz.distance import Levenshtein
sys.path.insert(0, "src")
from warraq import pipeline as E
logging.disable(logging.CRITICAL)
D = Path("bench/data"); gt = json.loads((D/"gt.json").read_text())
norm = lambda s: re.sub(r"\s+", "", s)
GT = [norm(p) for p in gt["pages"]]; KT = [norm(t) for t in gt["key_tokens"]]
engines = sys.argv[1:] or ["rapidocr"]

def score(texts):
    cer = []; 
    for g, t in zip(GT, texts):
        cer.append(Levenshtein.distance(g, norm(t)) / len(g))
    blob = norm("".join(texts))
    rec = sum(k in blob for k in KT) / len(KT)
    from collections import Counter
    gw, ow = Counter(), Counter()
    for g in gt["pages"]: gw.update(g.split())
    for t in texts: ow.update(t.split())
    wr = sum(min(c, ow[w]) for w, c in gw.items()) / sum(gw.values())
    return sum(cer)/len(cer), rec, wr

import os
PAT = os.getenv("BENCH_PREFIX", "")
names = sorted({re.sub(r"_p\d$", "", p.stem) for p in D.glob("*_p?.*") if p.stem.startswith(PAT)})
rows = []
for eng in engines:
    E.process((D/"clean_300_p1.png").read_bytes(), "eng", eng)  # warm-up
    for n in names:
        texts = []; t0 = time.time(); srcs = set()
        for pno in (1, 2):
            f = next(D.glob(f"{n}_p{pno}.*"))
            pg = E.process(f.read_bytes(), "eng", eng)[0]
            texts.append(pg.text); srcs.add(pg.source)
        dt = (time.time() - t0) / 2
        cer, rec, wr = score(texts)
        rows.append((eng, n, cer, rec, wr, dt))
    if PAT: continue
    # digital PDF: embedded-text fast path
    t0 = time.time(); pgs = E.process((D/"gt_digital.pdf").read_bytes(), "eng", eng)
    cer, rec, wr = score([p.text for p in pgs])
    rows.append((eng, "digital_pdf("+"/".join(sorted({p.source for p in pgs}))+")", cer, rec, wr, (time.time()-t0)/2))
print(f"{'engine':9} {'variant':26} {'CER%':>6} {'keytok%':>8} {'words%':>7} {'s/page':>7}")
for eng, n, cer, rec, wr, dt in rows:
    print(f"{eng:9} {n:26} {cer*100:6.2f} {rec*100:8.0f} {wr*100:7.0f} {dt:7.2f}")
