"""Train KinSeg-Rules (the rule engine's cost model) (hard EM over corpus word types) and detect tweet word-joins.
No gold labels are used. Prints a few NON-gold sanity words at the end."""
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kinseg_engine import KinSeg, ROOT, load_english  # noqa: E402

DEV_WORDS = ["umukobwa", "abakobwa", "kurya", "baravuga", "ntibazaza", "yarampaye", "turabashimira",
             "abanyamahanga", "gushimangira", "bizakorwa", "ibikorwa", "ntibyoroshye", "ndashaka", "kurikira", "please", "mn", "gushinga", "guhinga", "baradupostinga", "nashyizeho",
             "barakubwiye", "amashuri", "ishuri", "inzu", "amakuru", "kugirango", "abayobozi", "yavuze"]


def main():
    freq, native = {}, {}
    with open(os.path.join(ROOT, "data", "word_freq.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.split("\t")
            freq[p[0]] = int(p[1])
            native[p[0]] = int(p[2]) + int(p[3])  # news + MasakhaPOS
    t0 = time.time()
    m = KinSeg()
    import json
    with open(os.path.join(ROOT, "data", "deepkin_hints.json"), encoding="utf-8") as f:
        m.hints = json.load(f)
    max_types = int(sys.argv[1]) if len(sys.argv) > 1 else 80000
    m.train(freq, iters=4, max_types=max_types, log=lambda s: print(f"[{time.time()-t0:5.0f}s] {s}", flush=True))
    m.learn_phonotactics(native, min_freq=5, min_types=20)
    m.english = load_english()
    print(f"native consonant clusters: {len(m.native_clusters)}", flush=True)
    m.find_joins(sorted(glob.glob(os.path.join(ROOT, "data", "corpus", "*.txt"))))
    print(f"[{time.time()-t0:5.0f}s] joins found: {len(m.joins)}", flush=True)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    m.save(os.path.join(ROOT, "models", "kinseg_engine.json"))
    for w in DEV_WORDS:
        print(f"  {w:16s} {' | '.join(f'{p}:{t}' for p, t in m.analyze(w))}")


if __name__ == "__main__":
    main()
