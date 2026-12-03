"""KinSeg: the neural Kinyarwanda segmenter (models/kinseg.bin, or models/kinseg.npz without torch).

    from kinseg import KinSeg
    m = KinSeg.load()
    m.segment("barazipostinga")    # ['ba', 'ra', 'zi', 'posting', 'a']
    m.analyze("twarahamubonye")    # [('tw', 'SP'), ('ara', 'TAM'), ('ha', 'OM'), ('mu', 'OM'), ('bon', 'ROOT'), ('ye', 'FV')]

The split always comes from the neural net. Fine labels (SP subject, TAM tense, OM object, ROOT, EXT, FV ...)
are borrowed from KinSeg-Rules, the rule engine the net was trained from, when both split the word the same way;
otherwise the net's own labels are used: PREFIX, ROOT, SUFFIX, FOREIGN (English part kept whole), WORD.
"""
import os

from neural import KinSegNeural, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")


class KinSeg:
    def __init__(self, net, rules=None):
        self.net, self.rules = net, rules

    @classmethod
    def load(cls, path=None, rules_path=None, with_rules=True):
        if path is None:
            path = os.path.join(MODELS, "kinseg.bin" if torch is not None else "kinseg.npz")
        net = KinSegNeural.from_pretrained(path)
        rules = None
        if with_rules:
            from kinseg_engine import KinSeg as KinSegRules
            rules = KinSegRules.load(rules_path or os.path.join(MODELS, "kinseg_engine.json"))
        return cls(net, rules)

    def analyze(self, word):
        w = word.lower()
        out = self.net.analyze(w)
        if self.rules is not None:
            fine = [(p, t) for p, t in self.rules.analyze(w) if t != "JOIN"]
            if [p for p, _ in fine] == [p for p, _ in out]:
                out = fine
            out = [(p, "FOREIGN" if t == "ROOT" and len(p) >= 6 and p.endswith(("ing", "inz"))
                    and self.rules.is_english(p) else t) for p, t in out]
        return out

    def segment(self, word):
        return [p for p, _ in self.net.analyze(word.lower())]


if __name__ == "__main__":
    import sys
    m = KinSeg.load()
    for w in (sys.argv[1:] or ["twarahamubonye", "barazipostinga", "igihugu", "abanyeshuri"]):
        print(w, "->", " ".join(f"{p}/{t}" for p, t in m.analyze(w)))
