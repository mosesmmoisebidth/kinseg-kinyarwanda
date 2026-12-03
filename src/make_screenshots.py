"""Presentation screenshots: real command output rendered as terminal images + extra charts.
Output: results/screenshots/*.png  (run from repo root:  python src/make_screenshots.py)"""
import collections
import csv
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "screenshots")
os.makedirs(OUT, exist_ok=True)
PY = sys.executable
INK, MUTED, GRID = "#1f2328", "#57606a", "#e7e7e7"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"  # validated categorical slots
GOOD, BAD = "#0aac23", "#dc3c3d"  # status good / critical (always with an icon + label)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#c2c2c2"})


def run(args):
    r = subprocess.run([PY] + args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    return (r.stdout + r.stderr).rstrip("\n")


def terminal(name, title, blocks, width_chars=None):
    """blocks: list of (command, output). Renders like a dark terminal window."""
    lines = []
    for cmd, out in blocks:
        lines.append((cmd if cmd.startswith(">>>") else "$ " + cmd, "#7ee787"))
        lines += [(ln, "#e6edf3") for ln in out.splitlines()]
        lines.append(("", "#e6edf3"))
    w = width_chars or max(len(t) for t, _ in lines) + 2
    fig_w = max(8, 0.105 * w)
    fig_h = 0.95 + 0.215 * len(lines)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
    fig.patch.set_facecolor("#0d1117")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.add_patch(plt.Rectangle((0, fig_h - 0.5), fig_w, 0.5, color="#161b22"))
    for k, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        ax.add_patch(plt.Circle((0.3 + 0.25 * k, fig_h - 0.25), 0.075, color=c))
    ax.text(fig_w / 2, fig_h - 0.25, title, color="#8b949e", ha="center", va="center", fontsize=10.5)
    for i, (t, col) in enumerate(lines):
        ax.text(0.25, fig_h - 0.8 - 0.215 * i, t, color=col, family="DejaVu Sans Mono", fontsize=10.5, va="top")
    fig.savefig(os.path.join(OUT, name), facecolor=fig.get_facecolor())
    plt.close(fig)


def table(name, title, header, body, widths, mono_cols=(), status_col=None, font=12):
    n = len(body) + 1
    fig, ax = plt.subplots(figsize=(sum(widths) + 0.3, 1.0 + 0.46 * n), dpi=150)
    ax.axis("off")
    ax.set_xlim(0, sum(widths))
    ax.set_ylim(0, n)
    ax.set_title(title, loc="left", fontsize=15, color=INK, pad=10)
    xs = [sum(widths[:i]) for i in range(len(widths))]
    for j, h in enumerate(header):
        ax.text(xs[j] + 0.1, n - 0.5, h, va="center", fontweight="bold", color=INK, fontsize=font)
    ax.axhline(n - 1, color=INK, lw=1.2)
    for i, row in enumerate(body):
        y = n - 1.5 - i
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0, y - 0.5), sum(widths), 1, color="#f6f8fa", zorder=0))
        for j, cell in enumerate(row):
            color = INK
            if status_col is not None and j == status_col:
                color = GOOD if cell.startswith("✓") else BAD
            ax.text(xs[j] + 0.1, y, cell, va="center", color=color, fontsize=font,
                    family="DejaVu Sans Mono" if j in mono_cols else "DejaVu Sans")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


def load():
    with open(os.path.join(ROOT, "results", "gold100_per_word.tsv"), encoding="utf-8") as f:
        per_word = list(csv.DictReader(f, delimiter="\t"))
    preds = collections.defaultdict(dict)
    with open(os.path.join(ROOT, "results", "predictions.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            preds[r["system"]][r["word"]] = r["prediction"]
    with open(os.path.join(ROOT, "gold", "gold100_DRAFT.tsv"), encoding="utf-8") as f:
        gold = {g["word"]: g for g in csv.DictReader(f, delimiter="\t")}
    with open(os.path.join(ROOT, "results", "benchmark.csv"), encoding="utf-8") as f:
        bench = list(csv.DictReader(f))
    return per_word, preds, gold, bench


def terminal_shots():
    sents = ["Twarahamubonye biradutangaza", "Murakoze cyane, abana bagiye kwiga",
             "Ntitwagiye ku ishuri uyu munsi", "Abanyeshuri barakoresha mudasobwa",
             "Bro ndagukunda kdi nzagupostinga", "Yaramubookinze ariko ntiyaje"]
    terminal("01_cli_segment_sentences.png", "KinSeg: segment any sentence",
             [(f'python src/segment.py "{s}"', run(["src/segment.py", s])) for s in sents])
    terminal("02_cli_segment_with_roles.png", "KinSeg: morpheme roles",
             [(f'python src/segment.py --tags "{s}"', run(["src/segment.py", "--tags", s]))
              for s in ("Abana bagiye kwiga", "Twarahamubonye", "Mudufashe gupostinga")])
    out = run(["src/run_gold.py", "--model", "both"]).splitlines()
    head, words = out[:2], out[2:102]
    summary = out[103:]
    cmd = "python src/run_gold.py --model both"
    terminal("03_run_gold_words_1-50.png", "words 1 to 50", [(cmd, chr(10).join(head + words[:50]))])
    terminal("04_run_gold_words_51-100.png", "words 51 to 100", [(cmd, chr(10).join(head + words[50:]))])
    terminal("05_run_gold_summary_per_kind.png", "Accuracy per kind of word",
             [(cmd + "   # summary", chr(10).join(summary))])
    log_path = os.path.join(ROOT, "logs", "neural.log")
    log = [ln for ln in open(log_path, encoding="utf-8").read().splitlines()
           if "batch" not in ln] if os.path.exists(log_path) else ["(run: python src/train_neural.py > logs/neural.log)"]
    terminal("15_kinseg_training_log.png", "Training KinSeg, the neural net (CPU, about 6 minutes)",
             [("python src/train_neural.py", chr(10).join(log))])
    code = ("import sys; sys.path.insert(0, 'src'); from kinseg import KinSeg; "
            "m = KinSeg.load(); "
            "[print(w, '->', '|'.join(m.segment(w))) for w in "
            "['twarahamubonye', 'abanyeshuri', 'barazipostinga', 'ntitwagiye', 'yaramubookinze']]")
    terminal("16_kinseg_python_usage.png", "Use KinSeg (models/kinseg.bin) in Python",
             [(">>> from kinseg import KinSeg", ""),
              (">>> m = KinSeg.load()        # loads models/kinseg.bin", ""),
              (">>> for w in words: print(w, '->', '|'.join(m.segment(w)))", run(["-c", code]))])
    with open(os.path.join(ROOT, "results", "benchmark.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lines = [f"{'System':<40}{'F1 all':>8}{'Exact':>8}{'F1 std':>8}{'F1 slang':>10}{'Pieces':>8}", "-" * 82]
    for r in rows:
        lines.append(f"{r['system']:<40}{float(r['all_F1']):>8.1f}{float(r['all_exact']):>7.0f}%"
                     f"{float(r['standard_F1']):>8.1f}{float(r['slang_F1']):>10.1f}{float(r['all_pieces']):>8.2f}")
    terminal("06_benchmark_table_terminal.png", "python src/evaluate.py",
             [("python src/evaluate.py", chr(10).join(lines))])


def chart_per_kind(per_word, preds):
    kinds = [("verb", "Verbs (41)"), ("noun", "Nouns (29)"), ("other", "Possessive,\nadjective,\nnumeral (9)"),
             ("slang", "Slang and\ncode-switch (21)")]
    series = [("KinSeg (ours)", BLUE, lambda r: r["KinSeg_correct"] == "1"),
              ("KinSeg-Rules (ours, teacher)", VIOLET, lambda r: r.get("KinSeg-Rules_correct") == "1"),
              ("XLM-R tokenizer", AQUA, lambda r: preds["XLM-R tokenizer (multilingual)"][r["word"]] == r["gold"]),
              ("GPT-4o tokenizer", ORANGE, lambda r: preds["GPT-4o tokenizer (o200k)"][r["word"]] == r["gold"])]
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=150)
    wbar = 0.2
    for s, (name, col, ok) in enumerate(series):
        vals = []
        for k, _ in kinds:
            rows = [r for r in per_word if r["kind"] == k]
            vals.append(100 * sum(ok(r) for r in rows) / len(rows))
        xs = [i + (s - 1.5) * (wbar + 0.02) for i in range(len(kinds))]
        bars = ax.bar(xs, vals, width=wbar, color=col, label=name, edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            if s <= 1 or v == 0:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=11 if s <= 1 else 10,
                        color=INK if s <= 1 else MUTED, fontweight="bold" if s <= 1 else "normal")
    ax.set_xticks(range(len(kinds)), [k for _, k in kinds])
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Words split exactly right (%)")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="upper center", ncol=4, fontsize=11.5)
    ax.set_title("Exact-match accuracy by kind of word (Gold-100)", loc="left", fontsize=15, color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "07_accuracy_by_word_kind.png"))
    plt.close(fig)


def chart_composition(gold):
    sub = collections.Counter()
    for g in gold.values():
        if g["group"] == "slang":
            sub[{"V": "Slang: code-switch verbs", "JOIN": "Slang: tweet word-joins", "SPELL": "Slang: tweet spellings",
                 "ABBR": "Slang: abbreviations", "LOAN": "Slang: English loan"}[g["type"]]] += 1
        else:
            sub[{"V": "Verbs", "N": "Nouns", "POSS": "Possessives", "ADJ": "Adjectives", "NUM": "Numerals",
                 "QUANT": "Quantifier"}[g["type"]]] += 1
    order = ["Verbs", "Nouns", "Possessives", "Adjectives", "Numerals", "Quantifier", "Slang: code-switch verbs",
             "Slang: tweet word-joins", "Slang: tweet spellings", "Slang: abbreviations", "Slang: English loan"]
    vals = [sub[o] for o in order]
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    cols = [BLUE if not o.startswith("Slang") else ORANGE for o in order]
    bars = ax.barh(order[::-1], vals[::-1], color=cols[::-1], height=0.62, edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 0.4, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=12, color=INK)
    ax.set_xlabel("Number of words")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
              ["Standard Kinyarwanda (79)", "Slang / code-switch (21)"], frameon=False, loc="lower right")
    ax.set_title("What is in the 100-word test set? (49 words involve sound changes, no proper names)",
                 loc="left", fontsize=14, color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "08_test_set_word_kinds.png"))
    plt.close(fig)


def grid_all100(per_word, key="KinSeg", name="09_all_100_words_right_or_wrong.png", label="KinSeg"):
    fig, ax = plt.subplots(figsize=(16, 9.6), dpi=150)
    ax.axis("off")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 20.8)
    ok_n = sum(r[key + "_correct"] == "1" for r in per_word)
    ax.set_title(f"{label} on all 100 test words: {ok_n} split exactly right (✓), {100-ok_n} with at least one "
                 f"wrong split point (✗)", loc="left", fontsize=14, color=INK)
    for i, r in enumerate(per_word):
        c, row = i // 20, i % 20
        ok = r[key + "_correct"] == "1"
        y = 20 - row - 0.5
        ax.text(c + 0.02, y, "✓" if ok else "✗", color=GOOD if ok else BAD, fontsize=13,
                fontweight="bold", va="center")
        ax.text(c + 0.17, y, r[key], fontsize=10, family="DejaVu Sans Mono", va="center", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


def slang_table(per_word, preds):
    body = []
    for r in per_word:
        if r["kind"] != "slang":
            continue
        body.append([r["word"], r["subkind"], r["gold"], r["KinSeg"],
                     ("✓ right" if r["KinSeg_correct"] == "1" else "✗ wrong"),
                     preds["GPT-4o tokenizer (o200k)"][r["word"]]])
    table("10_slang_words_all_21.png", "All 21 slang / code-switch test words",
          ["Word", "Kind", "Correct split", "KinSeg", "", "GPT-4o"], body, [2.7, 3.9, 3.1, 3.1, 1.2, 3.0],
          mono_cols=(2, 3, 5), status_col=4, font=11)


def sound_table(per_word, gold):
    body = []
    for r in per_word:
        g = gold[r["word"]]
        if g["sound_change"] == "1" and g["group"] != "slang" and g["note"]:
            body.append([r["word"], g["canonical"], r["gold"], r["KinSeg"],
                         "✓ right" if r["KinSeg_correct"] == "1" else "✗ wrong", g["note"]])
    body = body[:20]
    table("11_sound_change_words.png", "Sound changes: underlying morphemes vs written word (first 20 of 49)",
          ["Word", "Underlying", "Correct split", "KinSeg", "", "Sound change"], body,
          [2.4, 2.8, 2.6, 2.6, 1.2, 4.2], mono_cols=(1, 2, 3), status_col=4, font=11)


def chart_std_vs_slang(bench):
    rows = sorted(bench, key=lambda r: -float(r["all_F1"]))
    names = [r["system"].replace(" (our corpus)", "").replace(" (multilingual)", "").replace(" (HF)", "")
             .replace(" (PyPI)", "").replace(" (ours: rule engine, teacher)", " (ours)").replace(" (ours: neural net)", " (ours)") for r in rows]
    fig, ax = plt.subplots(figsize=(13, 6), dpi=150)
    wbar = 0.38
    for s, (key, col, lab) in enumerate((("standard_F1", BLUE, "Standard Kinyarwanda (79 words)"),
                                         ("slang_F1", ORANGE, "Slang / code-switch (21 words)"))):
        xs = [i + (s - 0.5) * (wbar + 0.02) for i in range(len(rows))]
        ax.bar(xs, [float(r[key]) for r in rows], width=wbar, color=col, label=lab, edgecolor="white", linewidth=2)
    ax.set_xticks(range(len(rows)), names, rotation=20, ha="right", fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Boundary F1")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Standard words vs slang, every system", loc="left", fontsize=15, color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "12_standard_vs_slang_all_systems.png"))
    plt.close(fig)


def corpus_shot():
    if not os.path.isdir(os.path.join(ROOT, "data", "corpus")):
        return  # corpus is built by src/build_corpus.py (rebuild section)
    counts = collections.Counter()
    for fn in sorted(os.listdir(os.path.join(ROOT, "data", "corpus"))):
        with open(os.path.join(ROOT, "data", "corpus", fn), encoding="utf-8") as f:
            for line in f:
                counts[fn[:-4]] += 1
    names = {"news": "News (KINLP NER, DeepKIN)", "pos": "MasakhaPOS", "wiki": "Kinyarwanda Wikipedia",
             "tweet": "AfriSenti tweets (slang)", "mt": "GLUE translated to Kinyarwanda"}
    body = [[names[k], f"{v:,}"] for k, v in counts.most_common()]
    body.append(["Total: 4.78M words, 204k different words", f"{sum(counts.values()):,}"])
    table("13_training_corpus.png", "Training corpus (sentences per source)", ["Source", "Sentences"], body, [6.5, 2.2])


def main():
    per_word, preds, gold, bench = load()
    terminal_shots()
    chart_per_kind(per_word, preds)
    chart_composition(gold)
    grid_all100(per_word)
    grid_all100(per_word, "KinSeg-Rules", "14_kinseg_rules_all_100_words.png", "KinSeg-Rules (the rule engine)")
    slang_table(per_word, preds)
    sound_table(per_word, gold)
    chart_std_vs_slang(bench)
    corpus_shot()
    print("\n".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()
