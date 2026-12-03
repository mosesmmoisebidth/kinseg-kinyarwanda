"""Build the Kinyarwanda training corpus + word frequency list.

Sources (all open):
  tweet : AfriSenti Kinyarwanda tweets (DeepKIN repo, MIT)       -> slang / informal
  news  : KINLP NER + NER_V2 news sentences (DeepKIN repo)         -> standard
  mt    : GLUE tasks translated to Kinyarwanda (DeepKIN repo)      -> machine-translated, lower weight
  pos   : MasakhaPOS kin (CC-BY-NC-4.0)                            -> standard
  wiki  : Kinyarwanda Wikipedia (wikimedia/wikipedia 20231101.rw)  -> standard
Outputs: data/corpus/<source>.txt (one sentence per line, lowercased)
         data/word_freq.tsv  (word, total, per-source counts)
"""
import collections
import csv
import glob
import os
import re

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DK = os.path.join(ROOT, "external", "DeepKIN", "datasets")
OUT = os.path.join(ROOT, "data", "corpus")
os.makedirs(OUT, exist_ok=True)

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]*)?")


def norm(line: str) -> str:
    line = line.lower().replace("\u2019", "'").replace("`", "'")
    return " ".join(line.split())


def parsed_surfaces(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            toks = []
            for item in line.rstrip("\n").split(";"):
                if "|" in item:
                    toks.append(item.split("|", 1)[1])
            if toks:
                yield " ".join(toks)


def sources():
    for p in glob.glob(os.path.join(DK, "AFRISENT", "original", "kr_*.tsv")):
        with open(p, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                t = re.sub(r"@user", " ", row["tweet"])
                yield "tweet", t
    for p in glob.glob(os.path.join(DK, "NER", "parsed", "*_plain.txt")) + \
            glob.glob(os.path.join(DK, "NER_V2", "parsed", "*_plain.txt")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                yield "news", line
    for p in glob.glob(os.path.join(DK, "GLUE", "*", "rw_translated", "*_rw_translations.txt")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                yield "mt", line
    pos_dir = os.environ.get("MASAKHAPOS_KIN") or os.path.join(ROOT, "data", "raw", "masakhane-pos", "data", "kin")
    for p in glob.glob(os.path.join(pos_dir, "*.txt")):
        sent = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    if sent:
                        yield "pos", " ".join(sent)
                    sent = []
                else:
                    sent.append(line.split()[0])
        if sent:
            yield "pos", " ".join(sent)
    wp = os.path.join(ROOT, "data", "raw", "wiki_rw.parquet")
    if os.path.exists(wp):
        for text in pq.read_table(wp, columns=["text"]).column("text").to_pylist():
            for para in text.split("\n"):
                if len(para.split()) >= 4:
                    yield "wiki", para


def main():
    writers, seen = {}, set()
    freq = collections.defaultdict(collections.Counter)
    n_lines = collections.Counter()
    for src, line in sources():
        line = norm(line)
        if not line or line in seen:
            continue
        seen.add(line)
        if src not in writers:
            writers[src] = open(os.path.join(OUT, f"{src}.txt"), "w", encoding="utf-8")
        writers[src].write(line + "\n")
        n_lines[src] += 1
        for w in WORD_RE.findall(line):
            w = w.split("'")[1] if ("'" in w and w.split("'")[1]) else w.rstrip("'")
            if len(w) >= 2:
                freq[w][src] += 1
    for w in writers.values():
        w.close()
    srcs = ["news", "pos", "wiki", "tweet", "mt"]
    rows = sorted(freq.items(), key=lambda kv: -sum(kv[1].values()))
    with open(os.path.join(ROOT, "data", "word_freq.tsv"), "w", encoding="utf-8") as f:
        f.write("word\ttotal\t" + "\t".join(srcs) + "\n")
        for w, c in rows:
            f.write(f"{w}\t{sum(c.values())}\t" + "\t".join(str(c[s]) for s in srcs) + "\n")
    print("lines per source:", dict(n_lines))
    print("unique words:", len(rows), " tokens:", sum(sum(c.values()) for _, c in rows))


if __name__ == "__main__":
    main()
