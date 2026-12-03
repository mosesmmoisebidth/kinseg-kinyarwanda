"""Assemble the Vercel demo: copy the model + code into web/lib and the benchmark into web/assets/results.json.
Run from the repo root after training/evaluating:  python web/build_web.py"""
import csv
import json
import os
import shutil
import tempfile
import hashlib

WEB = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(WEB)
LIB = os.path.join(WEB, "lib")


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(src, dst)


def main():
    copy(os.path.join(ROOT, "src", "kinseg_engine.py"), os.path.join(LIB, "src", "kinseg_engine.py"))
    copy(os.path.join(ROOT, "src", "neural.py"), os.path.join(LIB, "src", "neural.py"))
    copy(os.path.join(ROOT, "src", "kinseg.py"), os.path.join(LIB, "src", "kinseg.py"))
    copy(os.path.join(ROOT, "models", "kinseg_engine.json"), os.path.join(LIB, "models", "kinseg_engine.json"))
    copy(os.path.join(ROOT, "models", "kinseg.npz"), os.path.join(LIB, "models", "kinseg.npz"))
    stale = os.path.join(LIB, "models", "kinseg_neural.npz")
    if os.path.exists(stale):
        os.remove(stale)
    copy(os.path.join(ROOT, "third_party", "deepkin", "language_data.py"),
         os.path.join(LIB, "third_party", "deepkin", "language_data.py"))
    copy(os.path.join(ROOT, "third_party", "deepkin", "LICENSE"), os.path.join(LIB, "third_party", "deepkin", "LICENSE"))
    copy(os.path.join(ROOT, "data", "raw", "english", "words_alpha.txt"),
         os.path.join(LIB, "data", "raw", "english", "words_alpha.txt"))
    url = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
    cached = os.path.join(tempfile.gettempdir(), "data-gym-cache", hashlib.sha1(url.encode()).hexdigest())
    if os.path.exists(cached):  # optional: avoids a download on the first request
        copy(cached, os.path.join(LIB, "o200k_base.tiktoken"))

    with open(os.path.join(ROOT, "results", "benchmark.csv"), encoding="utf-8") as f:
        bench = list(csv.DictReader(f))
    systems = [{"name": r["system"], "f1": round(float(r["all_F1"]), 1), "exact": round(float(r["all_exact"])),
                "f1_standard": round(float(r["standard_F1"]), 1), "f1_slang": round(float(r["slang_F1"]), 1),
                "ours": "ours" in r["system"]} for r in bench]
    with open(os.path.join(ROOT, "results", "gold100_per_word.tsv"), encoding="utf-8") as f:
        per_word = list(csv.DictReader(f, delimiter="\t"))
    gpt = {}
    with open(os.path.join(ROOT, "results", "predictions.tsv"), encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["system"].startswith("GPT-4o"):
                gpt[row["word"]] = row["prediction"]
    gold = []
    for r in per_word:
        gold.append({"word": r["word"], "kind": r["kind"], "subkind": r["subkind"], "gold": r["gold"],
                     "kinseg": r.get("KinSeg", ""), "kinseg_ok": r.get("KinSeg_correct") == "1",
                     "rules": r.get("KinSeg-Rules", ""), "rules_ok": r.get("KinSeg-Rules_correct") == "1",
                     "gpt4o": gpt.get(r["word"], ""), "gpt4o_ok": gpt.get(r["word"], "") == r["gold"]})
    kinds = []
    for key, label in (("verb", "Verbs"), ("noun", "Nouns"), ("other", "Possessives, adjectives, numerals"),
                       ("slang", "Slang and code-switching")):
        rows = [g for g in gold if g["kind"] == key]
        kinds.append({"kind": key, "label": label, "words": len(rows),
                      "kinseg": sum(g["kinseg_ok"] for g in rows), "rules": sum(g["rules_ok"] for g in rows),
                      "gpt4o": sum(g["gpt4o_ok"] for g in rows)})
    os.makedirs(os.path.join(WEB, "assets"), exist_ok=True)
    with open(os.path.join(WEB, "assets", "results.json"), "w", encoding="utf-8") as f:
        json.dump({"systems": systems, "kinds": kinds, "gold": gold}, f, ensure_ascii=False, indent=1)
    print("web/lib and web/assets/results.json ready")


if __name__ == "__main__":
    main()
