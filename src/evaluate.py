"""Benchmark every segmenter/tokenizer on the Gold-100 set.

Metrics (surface segmentation):
  boundary P / R / F1  : split points inside the word, micro-averaged over all words
  exact                : % of words whose whole split equals the gold split
  pieces/word          : average number of pieces (tokenizer "fertility")
Reported for all 100 words and separately for standard words vs slang.
Usage: python src/evaluate.py [gold_tsv]
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def boundaries(pieces):
    out, pos = set(), 0
    for p in pieces[:-1]:
        pos += len(p)
        out.add(pos)
    return out


def clean(pieces, word):
    """Strip tokenizer markers and make sure pieces spell the word."""
    ps = [p.replace("▁", "").replace("##", "").replace("Ġ", "").strip() for p in pieces]
    ps = [p for p in ps if p]
    if "".join(ps) != word:
        return None
    return ps


def load_systems():
    systems = {}
    import sentencepiece as spm
    for kind in ("bpe", "unigram"):
        sp = spm.SentencePieceProcessor(model_file=os.path.join(ROOT, "models", f"spm_{kind}32k.model"))
        systems[f"SentencePiece {kind.upper()} 32k (our corpus)"] = (lambda w, sp=sp: sp.encode(w, out_type=str))
    import morfessor
    mm = morfessor.MorfessorIO().read_binary_model_file(os.path.join(ROOT, "models", "morfessor.bin"))
    systems["Morfessor 2.0 (our corpus)"] = lambda w: mm.viterbi_segment(w)[0]
    try:
        from kin_tokenizer import KinTokenizer
        import kin_tokenizer as kt
        tok = KinTokenizer()
        tok.load(os.path.join(os.path.dirname(kt.__file__), "data", "kin_tokenizer.pkl"))
        voc = tok.vocab
        systems["kin-tokenizer (PyPI)"] = lambda w: [voc[i] for i in tok.encode(w)]
    except Exception as e:  # noqa: BLE001
        print("kin-tokenizer unavailable:", e)
    try:
        from transformers import AutoTokenizer
        for name, repo in (("KinyaBERT-large tokenizer (HF)", "jean-paul/KinyaBERT-large"),
                           ("XLM-R tokenizer (multilingual)", "FacebookAI/xlm-roberta-base")):
            t = AutoTokenizer.from_pretrained(repo)
            systems[name] = (lambda w, t=t: t.tokenize(w))
    except Exception as e:  # noqa: BLE001
        print("HF tokenizers unavailable:", e)
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        systems["GPT-4o tokenizer (o200k)"] = lambda w: [enc.decode_single_token_bytes(i).decode("utf-8", "replace")
                                                         for i in enc.encode(" " + w)]
    except Exception as e:  # noqa: BLE001
        print("tiktoken unavailable:", e)
    from kinseg_engine import KinSeg
    ks = KinSeg.load(os.path.join(ROOT, "models", "kinseg_engine.json"))
    systems["KinSeg (ours: DeepKIN-guided)"] = ks.segment
    neural_path = os.path.join(ROOT, "models", "kinseg_neural.bin")
    if os.path.exists(neural_path):
        from neural import KinSegNeural
        nm = KinSegNeural.from_pretrained(neural_path)
        systems["KinSeg-Neural (ours: BiLSTM .bin)"] = nm.segment
    return systems


def main():
    gold_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "gold", "gold100_DRAFT.tsv")
    with open(gold_path, encoding="utf-8") as f:
        gold = list(csv.DictReader(f, delimiter="\t"))
    for g in gold:  # a reviewer's correction in OK_or_fix overrides the draft split
        fix = (g.get("OK_or_fix") or "").strip()
        if fix and fix.upper() != "OK" and "|" in fix and fix.replace("|", "") == g["word"]:
            g["surface"] = fix
    systems = load_systems()
    rows, preds = [], []
    for name, fn in systems.items():
        stats = {k: [0, 0, 0, 0, 0, 0] for k in ("all", "standard", "slang")}  # tp, fp, fn, exact, n, pieces
        for g in gold:
            w, gp = g["word"], g["surface"].split("|")
            try:
                pp = clean(fn(w), w) or [w]
            except Exception:  # noqa: BLE001
                pp = [w]
            preds.append((name, w, "|".join(pp), g["surface"]))
            gb, pb = boundaries(gp), boundaries(pp)
            for k in ("all", "slang" if g["group"] == "slang" else "standard"):
                s = stats[k]
                s[0] += len(gb & pb)
                s[1] += len(pb - gb)
                s[2] += len(gb - pb)
                s[3] += int(gp == pp)
                s[4] += 1
                s[5] += len(pp)
        row = {"system": name}
        for k, (tp, fp, fn_, ex, n, npc) in stats.items():
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn_) if tp + fn_ else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            row.update({f"{k}_P": 100 * p, f"{k}_R": 100 * r, f"{k}_F1": 100 * f1, f"{k}_exact": 100 * ex / n,
                        f"{k}_pieces": npc / n})
        rows.append(row)
    rows.sort(key=lambda r: -r["all_F1"])
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "benchmark.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(ROOT, "results", "predictions.tsv"), "w", encoding="utf-8") as f:
        f.write("system\tword\tprediction\tgold\n")
        for p in preds:
            f.write("\t".join(p) + "\n")
    md = ["| System | Boundary F1 (all) | Exact match (all) | F1 standard | F1 slang | Exact slang | Pieces/word |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['system']} | {r['all_F1']:.1f} | {r['all_exact']:.0f}% | {r['standard_F1']:.1f} | "
                  f"{r['slang_F1']:.1f} | {r['slang_exact']:.0f}% | {r['all_pieces']:.2f} |")
    with open(os.path.join(ROOT, "results", "benchmark.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
