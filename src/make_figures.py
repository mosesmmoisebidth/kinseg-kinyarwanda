"""Presentation figures from results/benchmark.csv and results/predictions.tsv -> results/figures/*.png"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT, exist_ok=True)

INK, MUTED, GRID, SURFACE = "#1f2328", "#57606a", "#d8dee4", "#ffffff"
OURS, BASE = "#2463eb", "#b6bcc6"
ROLE = {"prefix": "#2463eb", "root": "#d9480f", "suffix": "#2b8a3e", "english": "#7b2cbf", "word": "#57606a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})


def short(name):
    return name.replace(" (our corpus)", "").replace(" (multilingual)", "").replace(" (HF)", "").replace(" (PyPI)", "")


def fig_benchmark(rows):
    rows = sorted(rows, key=lambda r: float(r["all_F1"]))
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=160)
    names = [short(r["system"]) for r in rows]
    vals = [float(r["all_F1"]) for r in rows]
    colors = [OURS if "KinSeg" in r["system"] else BASE for r in rows]
    bars = ax.barh(names, vals, color=colors, height=0.62, edgecolor=SURFACE, linewidth=2)
    for b, v, r in zip(bars, vals, rows):
        ax.text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=12,
                color=INK, fontweight="bold" if "KinSeg" in r["system"] else "normal")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Boundary F1 on Gold-100 (higher is better)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title("How often each tokenizer cuts at real morpheme boundaries",
                 loc="left", fontsize=15, color=INK, pad=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_benchmark_f1.png"))
    plt.close(fig)


def table_png(path, header, body, title, col_widths, highlight_col=None, font=12.5, row_h=0.52):
    n = len(body) + 1
    fig_h = 1.1 + row_h * n
    fig, ax = plt.subplots(figsize=(sum(col_widths) + 0.4, fig_h), dpi=160)
    ax.axis("off")
    ax.set_xlim(0, sum(col_widths))
    ax.set_ylim(0, n)
    ax.set_title(title, loc="left", fontsize=15, color=INK, pad=10)
    xs = [sum(col_widths[:i]) for i in range(len(col_widths))]
    for j, h in enumerate(header):
        ax.text(xs[j] + 0.1, n - 0.5, h, va="center", fontsize=font, fontweight="bold", color=INK)
    ax.axhline(n - 1, color=INK, linewidth=1.2)
    for i, row in enumerate(body):
        y = n - 1.5 - i
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0, y - 0.5), sum(col_widths), 1, color="#f6f8fa", zorder=0))
        for j, cell in enumerate(row):
            ax.text(xs[j] + 0.1, y, cell, va="center", fontsize=font, family="DejaVu Sans Mono" if j else "DejaVu Sans",
                    color=OURS if j == highlight_col else INK,
                    fontweight="bold" if j == highlight_col else "normal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_table(rows):
    body = [[short(r["system"]), f"{float(r['all_F1']):.1f}", f"{float(r['all_exact']):.0f}%",
             f"{float(r['standard_F1']):.1f}", f"{float(r['slang_F1']):.1f}", f"{float(r['all_pieces']):.2f}"]
            for r in rows]
    table_png(os.path.join(OUT, "fig2_benchmark_table.png"),
              ["System", "F1 all", "Exact", "F1 standard", "F1 slang", "Pieces/word"], body,
              "Gold-100 benchmark (79 standard words + 21 slang / code-switch words)",
              [4.6, 1.3, 1.3, 1.9, 1.5, 1.8])


def fig_examples(preds):
    words = ["kwiga", "murakoze", "ndagukunda", "twarahamubonye", "biradutangaza", "imbwa", "abanyeshuri",
             "gukoreshwa", "gupostinga", "yaramubookinze", "batamfollowinga", "kdi"]
    by = {}
    for name, w, p, g in preds:
        by[(name, w)] = (p, g)
    systems = [("KinSeg (ours: neural net)", "KinSeg (ours)"), ("GPT-4o tokenizer (o200k)", "GPT-4o"),
               ("KinyaBERT-large tokenizer (HF)", "KinyaBERT tok."), ("SentencePiece BPE 32k (our corpus)", "BPE 32k")]
    body = []
    for w in words:
        g = by[(systems[0][0], w)][1]
        body.append([w, g] + [by[(s, w)][0] for s, _ in systems])
    table_png(os.path.join(OUT, "fig3_examples.png"), ["Input word", "Gold (draft)"] + [n for _, n in systems],
              body, "Input -> output: how each system splits the same words", [2.9, 3.1, 3.1, 2.9, 2.9, 2.9],
              highlight_col=2, font=12)


def fig_demo():
    from segment import model
    sentences = ["Twarahamubonye biradutangaza", "Abana bagiye kwiga", "Murakoze cyane bavandimwe",
                 "Bro ndagukunda kdi nzagupostinga"]
    role_of = {"AUG": "prefix", "CL": "prefix", "SP": "prefix", "NEG": "prefix", "NEG2": "prefix", "TAM": "prefix",
               "TAM2": "prefix", "OM": "prefix", "REFL": "prefix", "ROOT": "root", "STEM": "root",
               "EXT": "suffix", "PASS": "suffix", "FV": "suffix", "POST": "suffix", "FOREIGN": "english",
               "WORD": "word", "PREFIX": "prefix", "SUFFIX": "suffix"}
    fig, ax = plt.subplots(figsize=(13, 1.2 + 1.05 * len(sentences)), dpi=160)
    ax.axis("off")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, len(sentences) + 0.9)
    ax.set_title("KinSeg live output: each word split into morphemes", loc="left", fontsize=15, color=INK)
    for i, s in enumerate(sentences):
        y = len(sentences) - i - 0.1
        ax.text(0.1, y + 0.28, "in:  " + s, fontsize=12, color=MUTED, family="DejaVu Sans Mono")
        x = 0.1
        ax.text(x, y - 0.18, "out:", fontsize=12, color=MUTED, family="DejaVu Sans Mono")
        x += 0.6
        for w in s.split():
            for j, (p, t) in enumerate([(p, t) for p, t in model().analyze(w.lower()) if t != "JOIN"]):
                col = ROLE[role_of.get(t, "word")]
                txt = ax.text(x, y - 0.18, p, fontsize=14, color="white", family="DejaVu Sans Mono", fontweight="bold",
                              bbox=dict(boxstyle="round,pad=0.25", fc=col, ec="none"))
                x += 0.17 * len(p) + 0.32
            x += 0.35
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ROLE.values()]
    ax.legend(handles, ["prefix (subject, tense, object, class)", "root / stem", "suffix (extension, final vowel)",
                        "English part (kept whole)", "unsplit word"], loc="lower center", ncol=5, frameon=False,
              fontsize=10.5, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_live_demo.png"))
    plt.close(fig)


def main():
    with open(os.path.join(ROOT, "results", "benchmark.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(ROOT, "results", "predictions.tsv"), encoding="utf-8") as f:
        next(f)
        preds = [line.rstrip("\n").split("\t") for line in f]
    fig_benchmark(rows)
    fig_table(rows)
    fig_examples(preds)
    fig_demo()
    print("figures in", OUT, sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
