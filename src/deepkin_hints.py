"""Read DeepKIN's published analyses (external/DeepKIN/datasets/*/parsed, MIT) and keep, per word type,
DeepKIN's majority word type (verb / nominal / no-morphology). Output: data/deepkin_hints.json

Each parsed word is 'lm_stem,lm_morph,pos_tag,stem,n_extra,[extra..],n_affix,[affix..]|surface'.
The affix ids need DeepKIN's licensed vocabulary to read, but pos_tag and n_affix are plain numbers:
pos_tag maps to DeepKIN's own tag table in language_data.py (V, N, QA, PO, NU, DE, VC, PR, NP ...).
"""
import collections
import glob
import importlib.util
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOMINAL = {"N", "QA", "PO", "NU", "DE", "OT"}


def main():
    spec = importlib.util.spec_from_file_location(
        "ld", os.path.join(ROOT, "external", "DeepKIN", "deepkin", "clib", "libkinlp", "language_data.py"))
    ld = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ld)
    tags = ld.all_pos_tags
    votes = collections.defaultdict(collections.Counter)
    files = glob.glob(os.path.join(ROOT, "external", "DeepKIN", "datasets", "**", "parsed", "*parsed*.txt"), recursive=True)
    for fn in files:
        with open(fn, encoding="utf-8") as f:
            for line in f:
                for item in line.rstrip("\n").split(";"):
                    if "|" not in item:
                        continue
                    nums, surface = item.split("|", 1)
                    w = surface.lower()
                    if not w.isalpha():
                        continue
                    t = nums.split(",")
                    try:
                        pos, n_extra = int(t[2]), int(t[4])
                        n_aff = int(t[5 + n_extra])
                    except (ValueError, IndexError):
                        continue
                    name = tags[pos - 5]["name"] if 5 <= pos < len(tags) + 5 else "?"
                    if n_extra > 0:
                        kind = "UNK"  # DeepKIN fell back to BPE: no analysis
                    elif n_aff == 0:
                        kind = "BARE"
                    elif name == "V":
                        kind = "VERB"
                    elif name in NOMINAL:
                        kind = "NOM"
                    else:
                        kind = "BARE"
                    votes[w][kind] += 1
    hints, unk = {}, 0
    for w, c in votes.items():
        kind, n = c.most_common(1)[0]
        if kind == "UNK":
            unk += 1
            continue
        if n / sum(c.values()) >= 0.6:
            hints[w] = kind
    out = os.path.join(ROOT, "data", "deepkin_hints.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(hints, f)
    print(f"{len(files)} files, {len(votes)} word types analysed by DeepKIN, {len(hints)} confident hints, "
          f"{unk} types where DeepKIN had no analysis (BPE fallback)")
    print(collections.Counter(hints.values()))


if __name__ == "__main__":
    main()
