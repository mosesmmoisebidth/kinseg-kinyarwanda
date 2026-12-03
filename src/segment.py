"""Segment Kinyarwanda text with KinSeg.
Usage: python src/segment.py "Twarahamubonye ariko ntibyoroshye kumufollowinga"
       python src/segment.py --tags "..."   (show the morpheme role of every piece)
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kinseg_engine import KinSeg  # noqa: E402

_model = None


def model():
    global _model
    if _model is None:
        _model = KinSeg.load(os.path.join(ROOT, "models", "kinseg_engine.json"))
    return _model


def segment_text(text, tags=False):
    out = []
    for tok in re.findall(r"[A-Za-z]+|[^\sA-Za-z]+", text):
        if tok.isalpha():
            an = [(p, t) for p, t in model().analyze(tok.lower()) if t != "JOIN"]
            out.append(" ".join(f"{p}/{t}" for p, t in an) if tags else "|".join(p for p, _ in an))
        else:
            out.append(tok)
    return "  ".join(out)


if __name__ == "__main__":
    args = sys.argv[1:]
    show = "--tags" in args
    args = [a for a in args if a != "--tags"]
    text = " ".join(args) if args else sys.stdin.read()
    print(segment_text(text, tags=show))
