"""KinSeg-Rules: the rule engine (teacher) built on DeepKIN's morphology tables; KinSeg (src/kinseg.py) is trained from it.

What comes from DeepKIN (third_party/deepkin/language_data.py, copied from DeepKIN, MIT):
  the morpheme inventory of every slot (verb: negation, subject, tense, object markers, reflexive,
  extensions, passive, final vowel, post-final; noun: augment, class prefix) and the slot order.
What we add (disclosed):
  1. sound-change rules that map each morpheme to its written forms
     (ku+iga -> kw|iga, Dahl's law ku -> gu / tu -> du / ki -> gi / ka -> ga, n+b -> mb, n+ra -> nda,
      mu/bu/ru/tu + vowel -> mw/bw/rw/tw, bi/ri/ki/zi + vowel -> by/ry/cy/z, nti + vowel -> nt)
  2. vowel-harmony forms of extensions (ir/er, ish/esh, ik/ek, iz/ez, ur/or, uk/ok)
  3. slang: the borrowed-verb suffix 'ing' (gu-post-ing-a) and its perfective 'inz' (book-inz-e)
  4. tweet word-joins (turikumwe -> turi + kumwe) when the two-word form is more common in the corpus
  5. a cost model trained with hard EM on our corpus (Morfessor-style: frequent roots and affixes get cheap),
     which picks the best analysis among all those the rules allow.
"""
import collections
import importlib.util
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOWELS = set("aeiou")
VOICELESS = set("ptkfsch")
LABIAL = set("bpfv")


def load_deepkin_tables():
    path = os.path.join(ROOT, "third_party", "deepkin", "language_data.py")  # vendored from DeepKIN (MIT)
    spec = importlib.util.spec_from_file_location("deepkin_language_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.all_word_types


# ---------------------------------------------------------------- written forms of a prefix morpheme
# each form: (surface, condition, penalty). conditions are checked on the character that follows.
def prefix_forms(m):
    forms = [(m, "C", 0.0)]
    if m in ("ku", "tu", "ki", "ka"):
        voiced = {"ku": "gu", "tu": "du", "ki": "gi", "ka": "ga"}[m]
        forms = [(m, "C_NOT_VOICELESS", 0.0), (m, "C_VOICELESS", 2.0), (voiced, "C_VOICELESS", 0.0)]
    if m == "n":
        return [("n", "NOT_LABIAL", 0.0), ("m", "LABIAL", 0.0)]
    if m == "ra":
        forms.append(("da", "AFTER_N", 0.0))
    if m == "ara":
        forms = [("ara", "ANY", 0.0)]
    if len(m) >= 2 and m[-1] == "u":
        forms.append((m[:-1] + "w", "V", 0.0))
    elif m == "u":
        forms = [("u", "C", 0.0), ("w", "V", 0.0)]
    elif m in ("bi", "ri", "mi", "yi", "ni"):
        forms.append((m[:-1] + "y", "V", 0.0))
    elif m == "ki":
        forms.append(("cy", "V", 0.0))
    elif m == "zi":
        forms.append(("z", "V", 0.0))
    elif m == "nti":
        forms.append(("nt", "V", 0.0))
    elif m == "i":
        forms = [("i", "C", 0.0), ("y", "V", 0.0)]
    elif m == "a":
        forms = [("a", "C", 0.0), ("y", "V", 0.0)]
    elif m in ("ba", "ma", "ka", "ha", "ya"):
        forms.append((m[:-1], "V", 0.0))
    return forms


def cond_ok(cond, word, end, prev_surface):
    nxt = word[end] if end < len(word) else ""
    if cond == "ANY":
        return nxt != ""
    if not nxt:
        return False
    if cond == "V":
        return nxt in VOWELS
    if cond == "C":
        return nxt not in VOWELS
    if cond == "C_VOICELESS":
        return nxt in VOICELESS
    if cond == "C_NOT_VOICELESS":
        return nxt not in VOWELS and nxt not in VOICELESS
    if cond == "LABIAL":
        return nxt in LABIAL
    if cond == "NOT_LABIAL":
        return nxt not in LABIAL
    if cond == "AFTER_N":
        return prev_surface.endswith("n") and nxt not in VOWELS
    return False


def harmony_forms(ext):
    alt = {"ir": "er", "ish": "esh", "ik": "ek", "iz": "ez", "ur": "or", "uk": "ok"}.get(ext)
    return [ext] + ([alt] if alt else [])


class Inventory:
    """Slot tables built from DeepKIN; each slot: list of (surface, cond, penalty, underlying)."""

    def __init__(self):
        W = load_deepkin_tables()
        V, N = W[0]["morpheme_sets"], W[1]["morpheme_sets"]

        def slot(morphs, tag):
            seen, out = set(), []
            for m in morphs:
                for s, c, p in prefix_forms(m):
                    if (s, c) not in seen:
                        seen.add((s, c))
                        out.append((s, c, p, m, tag))
            return out

        om = []
        for k in (6, 7, 8):
            om += V[k]
        self.verb_prefix_slots = [
            slot(V[1], "NEG"),
            slot(V[2], "SP"),
            slot(V[3], "NEG2"),
            slot([t for t in V[4] if t != "i"], "TAM"),
            slot(V[5], "TAM2"),
            slot(om, "OM"),
            slot(om, "OM"),
            [("i", "ANY", 0.5, "ii", "REFL")],
        ]
        exts = []
        for k in (13, 14, 15):
            exts += V[k]
        ext_forms = sorted({f for e in exts for f in harmony_forms(e)})  # 'ing'/'inz' only via code_switch()
        self.verb_suffix_slots = [  # in left-to-right order
            [(f, "EXT") for f in ext_forms],
            [(f, "EXT") for f in ext_forms],
            [("w", "PASS")],
            [(f, "FV") for f in ("a", "e", "ye", "aga")],
            [(f, "POST") for f in V[19]],
        ]
        aug = [x for x in slot(N[0], "AUG") if x[0] == x[3]]  # augment is written as itself
        cls = slot(N[1] + ["zi", "u", "i", "a"], "CL")  # class prefixes + concord forms (zi, u, i, a) of
        # DeepKIN's possessive/qualitative/numeral templates
        self.aug_slot, self.cls_slot = aug, cls
        aug_ok = {"u": {"mu", "ru", "tu", "bu", "ku"}, "a": {"ba", "ma", "ka", "ha"},
                  "i": {"mi", "ri", "ki", "bi", "n", "zi"}}
        self.aug_class_ok = aug_ok


def consonant_runs(w):
    runs, cur = [], ""
    for ch in w:
        if ch in VOWELS:
            if cur:
                runs.append(cur)
            cur = ""
        else:
            cur += ch
    if cur:
        runs.append(cur)
    return runs


def load_english(path=None):
    path = path or os.path.join(ROOT, "data", "raw", "english", "words_alpha.txt")
    if not os.path.exists(path):  # fetch the public-domain English word list once (dwyl/english-words)
        import urllib.request
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt", path)
    with open(path, encoding="utf-8") as f:
        return {w.strip() for w in f if len(w.strip()) >= 3}


def char_logprobs(words):
    c = collections.Counter()
    for w in words:
        c.update(w)
    tot = sum(c.values())
    return {ch: math.log(n / tot) for ch, n in c.items()}


class KinSeg:
    def __init__(self, alpha=20.0, end_p=0.25, boundary_cost=0.5):
        self.inv = Inventory()
        self.alpha, self.end_p, self.boundary_cost = alpha, end_p, boundary_cost
        self.stem_counts = collections.Counter()
        self.affix_counts = collections.Counter()
        self.tag_totals = collections.Counter()
        self.n_stems = 0
        self.charlp = {}
        self.word_freq = {}
        self.joins = {}
        self.kind_counts = collections.Counter()
        self.native_clusters = set()
        self.english = None
        self.hints = {}  # word -> DeepKIN word type (VERB / NOM / BARE), from DeepKIN's published analyses
        # number of distinct written forms per affix tag (uniform prior before any training)
        self.tag_sizes = collections.Counter()
        for slot_list in self.inv.verb_prefix_slots + [self.inv.aug_slot, self.inv.cls_slot]:
            for s, c, p, u, t in slot_list:
                self.tag_sizes[t] += 1
        for slot_list in self.inv.verb_suffix_slots:
            for s, t in slot_list:
                self.tag_sizes[t] += 1

    # ---------------------------------------------------------- candidate generation
    def _prefix_paths(self, word, slots):
        """All ways to read prefixes left-to-right through the slot list (each slot at most once)."""
        out = [((), 0)]
        stack = [(0, 0, (), "")]
        while stack:
            pos, si, pieces, prev = stack.pop()
            for k in range(si, len(slots)):
                for s, cond, pen, under, tag in slots[k]:
                    end = pos + len(s)
                    if not pieces and tag in ("TAM", "TAM2", "NEG2", "REFL"):
                        continue
                    if not pieces and tag == "OM":
                        pen = pen + 2.5  # object-first verbs (imperatives like m|bwir|a) are rare
                    if word.startswith(s, pos) and end < len(word) and cond_ok(cond, word, end, prev):
                        np = pieces + ((s, tag, pen),)
                        out.append((np, end))
                        if len(np) < 6:
                            stack.append((end, k + 1, np, s))
        return out

    def _suffix_paths(self, word, min_start):
        """Read suffixes right-to-left: [POST]? FV (required), then [PASS]?, then up to two EXT."""
        ext_forms = [s for s, _ in self.inv.verb_suffix_slots[0]]
        fv_forms = [s for s, _ in self.inv.verb_suffix_slots[3]]
        post_forms = [s for s, _ in self.inv.verb_suffix_slots[4]]

        def ends_at(s, end):
            st = end - len(s)
            return st > min_start and word[st:end] == s

        out = []
        starts = [(len(word), ())]
        for s in post_forms:
            if ends_at(s, len(word)):
                starts.append((len(word) - len(s), ((s, "POST", 0.0),)))
        for end, post in starts:
            for fv in fv_forms:
                if not ends_at(fv, end):
                    continue
                base = ((fv, "FV", 0.0),) + post
                layer = [(end - len(fv), base)]
                if ends_at("w", end - len(fv)):
                    layer.append((end - len(fv) - 1, (("w", "PASS", 0.0),) + base))
                out.extend((p, e) for e, p in layer)
                for _ in range(2):  # up to two extensions
                    nxt = []
                    for e, p in layer:
                        for x in ext_forms:
                            if ends_at(x, e):
                                nxt.append((e - len(x), ((x, "EXT", 0.0),) + p))
                    out.extend((p, e) for e, p in nxt)
                    layer = nxt
        return out

    def candidates(self, word):
        cands = [(("BARE",), (), word, ())]
        if not any(ch in VOWELS for ch in word):
            return cands
        # nominal: [augment] [class/concord prefix] stem
        for a in [None] + [x for x in self.inv.aug_slot if word.startswith(x[0])]:
            start = 0
            pre = ()
            if a is not None:
                s, cond, pen, under, tag = a
                if not cond_ok("ANY", word, len(s), ""):
                    continue
                pre = ((s, "AUG", pen),)
                start = len(s)
                if len(word) - start >= 2 and word[start] not in VOWELS and under == "i" and not any(
                        u2 in self.inv.aug_class_ok["i"] and word.startswith(s2, start) and start + len(s2) < len(word)
                        and cond_ok(c2, word, start + len(s2), "i") for s2, c2, _, u2, _ in self.inv.cls_slot):
                    cands.append((("NOM",), pre, word[start:], ()))  # class 5: i + stem (ri dropped)
            for s, cond, pen, under, tag in self.inv.cls_slot:
                if a is not None and under not in self.inv.aug_class_ok.get(a[3], ()):
                    continue
                end = start + len(s)
                if word.startswith(s, start) and end < len(word) and cond_ok(cond, word, end, pre[-1][0] if pre else ""):
                    stem = word[end:]
                    if len(stem) >= 2 and stem[-1] in VOWELS and any(c in VOWELS for c in stem):
                        cands.append((("NOM",), pre + ((s, "CL", pen),), stem, ()))
        # verbal: prefixes + stem + suffixes (final vowel required)
        pre_paths = self._prefix_paths(word, self.inv.verb_prefix_slots)
        suf_paths = self._suffix_paths(word, 0)
        for sp, sstart in suf_paths:
            fv = [p for p in sp if p[1] == "FV"][0][0]
            for pp, pend in pre_paths:
                if pend >= sstart:
                    continue
                stem = word[pend:sstart]
                last = stem[-1]
                if last in VOWELS and fv != "ye":
                    continue
                cands.append((("VERB",), pp, stem, sp))
        return cands

    # ---------------------------------------------------------- scoring
    def stem_cost(self, stem, kind="NOM", own_stem=None):
        lp0 = (len(stem) - 1) * math.log(1 - self.end_p) + math.log(self.end_p)
        lp0 += sum(self.charlp.get(ch, -12.0) for ch in stem)
        n = self.stem_counts.get(stem, 0) - (1 if stem == own_stem else 0)  # leave-one-out
        p = (max(n, 0) + self.alpha * math.exp(lp0)) / (self.n_stems + self.alpha)
        c = -math.log(p)
        if not any(ch in VOWELS for ch in stem):
            c += 1.0 if kind == "VERB" else 4.0
        if len(stem) == 1:
            c += 1.5
        return c

    def affix_cost(self, surface, tag):
        n = self.affix_counts.get((surface, tag), 0)
        k = self.tag_sizes.get(tag, 10)
        return -math.log((n + 1.0) / (self.tag_totals.get(tag, 0) + k)) + self.boundary_cost

    def kind_cost(self, kind):
        tot = sum(self.kind_counts.values())
        return -math.log((self.kind_counts.get(kind, 0) + 1.0) / (tot + 3.0))

    NOUN_PAIRS = {("u", "mu"), ("a", "ba"), ("i", "mi"), ("a", "ma"), ("i", "bi"), ("i", "by"), ("i", "ki"),
                  ("i", "cy"), ("i", "gi"), ("u", "ru"), ("a", "ka"), ("u", "tu"), ("u", "bu"), ("u", "ku"),
                  ("a", "ha"), ("i", "n"), ("i", "m"), ("u", "mw"), ("u", "bw"), ("u", "rw"), ("u", "kw")}

    def score(self, cand, own_stem=None):
        kind, pre, stem, suf = cand
        c = self.stem_cost(stem, kind[0], own_stem) + self.kind_cost(kind[0])
        if kind[0] == "VERB":
            exts = [x for x in suf if x[1] == "EXT"]
            if exts and not any(ch in VOWELS for ch in stem):
                c += 4.0
            c += 1.5 * sum(1 for x in exts if x[0] in ("ur", "uk", "or", "ok"))
            if not pre:
                c += 3.0  # bare imperatives are a small class
            elif len(pre) >= 2 and (pre[0][0], pre[1][0]) in self.NOUN_PAIRS and pre[1][1] == "OM":
                c += 3.0  # augment+class pattern (u-mu, a-ba, i-bi ...) is far more often a noun
        for s, tag, pen in pre + suf:
            c += self.affix_cost(s, tag) + pen
        return c

    def hint_pen(self, word, cand, weight=6.0):
        h = self.hints.get(word)
        if h is None:
            return 5.0 if (cand[0][0] == "BARE" and len(word) >= 5) else 0.0
        return 0.0 if cand[0][0] == h else weight

    def best(self, word):
        cands = self.candidates(word)
        return min(cands, key=lambda c: self.score(c) + self.hint_pen(word, c))

    # ---------------------------------------------------------- training (hard EM over word types)
    def train(self, word_freq, iters=4, max_types=80000, log=print):
        self.word_freq = word_freq
        types = [w for w, _ in sorted(word_freq.items(), key=lambda kv: -kv[1]) if w.isalpha()][:max_types]
        self.charlp = char_logprobs(types)
        cache = {w: self.candidates(w) for w in types}
        log(f"candidates built for {len(types)} types, avg {sum(map(len, cache.values()))/len(types):.1f}")
        prev = {}
        for it in range(iters):
            sc, ac, tt, kc = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
            changed = 0
            for w in types:
                own = prev.get(w)
                kind, pre, stem, suf = min(cache[w], key=lambda c: self.score(c, own) + self.hint_pen(w, c))
                prev[w] = stem
                sc[stem] += 1
                kc[kind[0]] += 1
                for s, tag, _ in pre + suf:
                    ac[(s, tag)] += 1
                    tt[tag] += 1
            if it:
                changed = sum(abs(sc[k] - self.stem_counts.get(k, 0)) for k in sc)
            self.stem_counts, self.affix_counts, self.tag_totals, self.kind_counts = sc, ac, tt, kc
            self.n_stems = sum(sc.values())
            log(f"EM iter {it}: {len(sc)} distinct stems, stem-count change {changed}, kinds {dict(kc)}")

    def find_joins(self, corpus_files, min_count=3):
        vocab = self.word_freq
        bigram = collections.Counter()
        for fn in corpus_files:
            with open(fn, encoding="utf-8") as f:
                for line in f:
                    toks = [t for t in line.split() if t.isalpha()]
                    for a, b in zip(toks, toks[1:]):
                        if (a + b) in vocab:
                            bigram[(a, b)] += 1
        best = {}
        for (a, b), n in bigram.items():
            w = a + b
            if n >= min_count and n >= vocab.get(w, 0) and len(a) >= 2 and len(b) >= 2:
                if w not in best or n > best[w][2]:
                    best[w] = (a, b, n)
        self.joins = {w: (a, b) for w, (a, b, n) in best.items()}

    # ---------------------------------------------------------- code-switching (slang)
    def learn_phonotactics(self, word_freq, min_freq=20, min_types=30):
        """Consonant clusters that occur in at least `min_types` frequent corpus words count as native."""
        cl = collections.Counter()
        for w, n in word_freq.items():
            if n >= min_freq and w.isalpha():
                cl.update(set(consonant_runs(w)))
        self.native_clusters = {c for c, n in cl.items() if n >= min_types}

    def is_native(self, chunk, whole_word=True):
        if whole_word and chunk[-1] not in VOWELS:
            return False
        return all(c in self.native_clusters for c in consonant_runs(chunk))

    def is_english(self, chunk):
        e = self.english
        if chunk in e:
            return True
        if chunk.endswith("inz") and chunk[:-3] + "ing" in e:
            return True
        for suf in ("ing", "inz"):
            if chunk.endswith(suf) and len(chunk) - 3 >= 3:
                base = chunk[:-3]
                if base in e or base + "e" in e or (len(base) > 3 and base[-1] == base[-2] and base[:-1] in e):
                    return True
        return False

    def code_switch(self, word):
        """Kinyarwanda prefixes + English/foreign chunk (kept whole) + Kinyarwanda final vowel."""
        best, best_key = None, None
        for pp, pend in self._prefix_paths(word, self.inv.verb_prefix_slots):
            for fv in ("a", "e"):
                for post in ("", "yo", "ho", "mo"):
                    tail = fv + post
                    if not word.endswith(tail):
                        continue
                    chunk = word[pend:len(word) - len(tail)]
                    if len(chunk) < 4:
                        continue
                    eng = self.is_english(chunk)
                    foreign = not self.is_native(chunk, whole_word=False)
                    if not (chunk.endswith(("ing", "inz")) and (eng or foreign)) and not (eng and foreign):
                        continue
                    if any(t == "REFL" for _, t, _ in pp):
                        continue
                    cost = sum(self.affix_cost(s, t) + pen for s, t, pen in pp)
                    key = (1, 0, -cost) if eng else (0, len(pp), -cost)
                    if best_key is None or key > best_key:
                        suf = [(fv, "FV")] + ([(post, "POST")] if post else [])
                        best_key, best = key, [(s, t) for s, t, _ in pp] + [(chunk, "FOREIGN")] + suf
        return best

    # ---------------------------------------------------------- inference
    def analyze(self, word):
        """Return list of (piece, tag) for one lowercase alphabetic word."""
        if word in self.joins:
            a, b = self.joins[word]
            return self.analyze(a) + [("+", "JOIN")] + self.analyze(b)
        if self.english is not None and not self.is_native(word):
            cs = self.code_switch(word)
            return cs if cs else [(word, "FOREIGN")]  # loans / abbreviations stay whole
        kind, pre, stem, suf = self.best(word)
        stem_tag = {"VERB": "ROOT", "NOM": "STEM", "BARE": "WORD"}[kind[0]]
        return [(s, t) for s, t, _ in pre] + [(stem, stem_tag)] + [(s, t) for s, t, _ in suf]

    def segment(self, word):
        return [p for p, t in self.analyze(word) if t != "JOIN"]

    # ---------------------------------------------------------- persistence
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"stem_counts": self.stem_counts, "affix_counts": [[s, t, n] for (s, t), n in self.affix_counts.items()],
                       "charlp": self.charlp, "joins": self.joins, "kind_counts": self.kind_counts,
                       "native_clusters": sorted(self.native_clusters), "hints": self.hints,
                       "params": [self.alpha, self.end_p, self.boundary_cost]}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        m = cls(*d["params"])
        m.stem_counts = collections.Counter(d["stem_counts"])
        m.affix_counts = collections.Counter({(s, t): n for s, t, n in d["affix_counts"]})
        m.tag_totals = collections.Counter()
        for (s, t), n in m.affix_counts.items():
            m.tag_totals[t] += n
        m.n_stems = sum(m.stem_counts.values())
        m.charlp = d["charlp"]
        m.joins = {w: tuple(v) for w, v in d["joins"].items()}
        m.kind_counts = collections.Counter(d.get("kind_counts", {}))
        m.native_clusters = set(d.get("native_clusters", []))
        m.hints = d.get("hints", {})
        m.english = load_english()
        return m
