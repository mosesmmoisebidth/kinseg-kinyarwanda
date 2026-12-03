"""Run a model on the 100 gold words and show, word by word, whether it is right.

Usage:
  python src/run_gold.py                 # KinSeg (the neural net, models/kinseg.bin)
  python src/run_gold.py --model rules   # KinSeg-Rules (the rule engine it was trained from)
  python src/run_gold.py --model both
Writes results/gold100_per_word.tsv and results/per_kind.csv.
"""
import argparse
import collections
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evaluate import boundaries, clean  # noqa: E402

KIND_NAMES = {"verb": "Verbs", "noun": "Nouns", "other": "Other (possessive, adjective, numeral)",
              "slang": "Slang / code-switch"}
SLANG_SUB = {"V": "code-switch verb (English/Swahili root)", "JOIN": "tweet word-join", "SPELL": "tweet spelling",
             "ABBR": "abbreviation", "LOAN": "English loan word"}


def load_gold(path):
    with open(path, encoding="utf-8") as f:
        gold = list(csv.DictReader(f, delimiter="\t"))
    for g in gold:
        fix = (g.get("OK_or_fix") or "").strip()
        if fix and fix.upper() != "OK" and "|" in fix and fix.replace("|", "") == g["word"]:
            g["surface"] = fix
    return gold


def load_models(which):
    which = {"neural": "kinseg", "engine": "rules"}.get(which, which)
    models = {}
    if which in ("kinseg", "both"):
        from kinseg import KinSeg
        models["KinSeg"] = KinSeg.load(with_rules=False).segment
    if which in ("rules", "both"):
        from kinseg_engine import KinSeg as KinSegRules
        models["KinSeg-Rules"] = KinSegRules.load(os.path.join(ROOT, "models", "kinseg_engine.json")).segment
    return models


def kind_of(g):
    if g["group"] == "slang":
        return "slang", SLANG_SUB.get(g["type"], g["type"])
    return g["group"], g["type"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="kinseg", choices=["kinseg", "rules", "both", "neural", "engine"])
    ap.add_argument("--gold", default=os.path.join(ROOT, "gold", "gold100_DRAFT.tsv"))
    args = ap.parse_args()
    gold = load_gold(args.gold)
    models = load_models(args.model)
    rows, per_kind = [], collections.defaultdict(lambda: [0, 0, 0, 0, 0])  # exact, n, tp, fp, fn
    names = list(models)
    head = f"{'#':>3}  {'word':<20} {'kind':<7} {'gold':<26}" + "".join(f" {n:<28}" for n in names)
    print(head)
    print("-" * len(head))
    for i, g in enumerate(gold, 1):
        w, gp = g["word"], g["surface"].split("|")
        group, sub = kind_of(g)
        line = f"{i:>3}  {w:<20} {group:<7} {g['surface']:<26}"
        row = {"id": i, "word": w, "kind": group, "subkind": sub, "gold": g["surface"]}
        for n, fn in models.items():
            pp = clean(fn(w), w) or [w]
            ok = pp == gp
            gb, pb = boundaries(gp), boundaries(pp)
            for key in (f"{n}|{group}", f"{n}|ALL"):
                k = per_kind[key]
                k[0] += ok
                k[1] += 1
                k[2] += len(gb & pb)
                k[3] += len(pb - gb)
                k[4] += len(gb - pb)
            line += f" {('OK ' if ok else 'X  ') + '|'.join(pp):<28}"
            row[n] = "|".join(pp)
            row[f"{n}_correct"] = int(ok)
        print(line)
        rows.append(row)
    print()
    summary = []
    for n in names:
        print(f"== {n}")
        for group in ("verb", "noun", "other", "slang", "ALL"):
            ex, cnt, tp, fp, fn_ = per_kind[f"{n}|{group}"]
            p = tp / (tp + fp) if tp + fp else 0
            r = tp / (tp + fn_) if tp + fn_ else 0
            f1 = 2 * p * r / (p + r) if p + r else 0
            label = KIND_NAMES.get(group, "All 100 words")
            print(f"   {label:<40} {cnt:>3} words   exact {ex:>3}/{cnt:<3} ({100*ex/cnt:5.1f}%)   boundary F1 {100*f1:5.1f}")
            summary.append({"model": n, "kind": label, "words": cnt, "exact": ex, "exact_pct": round(100 * ex / cnt, 1),
                            "boundary_F1": round(100 * f1, 1)})
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "gold100_per_word.tsv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(ROOT, "results", "per_kind.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        wr.writeheader()
        wr.writerows(summary)


if __name__ == "__main__":
    main()
