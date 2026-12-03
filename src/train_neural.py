"""Train KinSeg-Neural (char BiLSTM) by distillation from the KinSeg engine.

Training data (no gold labels used, and the 100 gold words are removed):
  - corpus word types (freq >= 2) labelled by the KinSeg engine (teacher)
  - synthetic code-switch words: real Kinyarwanda prefix chains taken from teacher analyses
    + an English verb + ing/inz + final vowel (e.g. ba|ra|uploading|a), labelled by construction
Outputs: models/kinseg_neural.bin (PyTorch), models/kinseg_neural.npz (NumPy), logs on stdout.
"""
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kinseg_engine import KinSeg  # noqa: E402
from neural import BiLSTMSegmenter, ROLES, PAD, UNK  # noqa: E402

ROLE_OF = {"AUG": "PREFIX", "CL": "PREFIX", "SP": "PREFIX", "NEG": "PREFIX", "NEG2": "PREFIX", "TAM": "PREFIX",
           "TAM2": "PREFIX", "OM": "PREFIX", "REFL": "PREFIX", "ROOT": "ROOT", "STEM": "ROOT", "EXT": "SUFFIX",
           "PASS": "SUFFIX", "FV": "SUFFIX", "POST": "SUFFIX", "FOREIGN": "FOREIGN", "WORD": "WORD"}
EN_VERBS = """accept add allow answer apply approve ask attack block book boost bring browse buy call cancel change
charge chat check click code comment confirm connect copy count crash create dance delete deliver design download
drive drop edit email enjoy fix follow forward google hack help host invite join jump kick like link load lock login
mark match message mention open order pack park pass pay pick pin play post print push rate react record repost
reply report retweet ring save scam scan scroll search send share shop sign skip sleep snap stream subscribe support
swipe tag tap test text track train trend tweet type unfollow update upload vote walk watch win zoom""".split()


EPOCHS = 6


def ing_form(root, perfective):
    stem = root[:-1] if root.endswith("e") and not root.endswith("ee") else root
    if len(root) <= 4 and root[-1] in "bdgklmnprt" and root[-2] in "aeiou" and root[-3:-2] not in "aeiou":
        stem = root + root[-1]
    return stem + ("inz" if perfective else "ing")


def labels_for(pieces):
    word = "".join(p for p, _ in pieces)
    b = [0] * len(word)
    r = [0] * len(word)
    pos = 0
    for k, (p, role) in enumerate(pieces):
        if k > 0:
            b[pos] = 1
        for i in range(pos, pos + len(p)):
            r[i] = ROLES.index(role)
        pos += len(p)
    return word, b, r


def build_data(engine, gold_words, max_types=110000, n_synth=15000, seed=0):
    rnd = random.Random(seed)
    words = []
    with open(os.path.join(ROOT, "data", "word_freq.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            w, tot = line.split("\t")[:2]
            if int(tot) >= 2 and w.isalpha() and 2 <= len(w) <= 30 and w not in gold_words:
                words.append(w)
    words = words[:max_types]
    data, prefix_chains = [], []
    for w in words:
        an = [(p, ROLE_OF.get(t, "WORD")) for p, t in engine.analyze(w) if t != "JOIN"]
        if "".join(p for p, _ in an) != w:
            continue
        data.append(labels_for(an))
        roles = [r for _, r in an]
        if "ROOT" in roles and an[-1][1] == "SUFFIX":
            chain = [p for p, r in an[:roles.index("ROOT")]]
            if chain:
                prefix_chains.append(chain)
    synth = 0
    while synth < n_synth:
        chain = rnd.choice(prefix_chains)
        perf = rnd.random() < 0.3
        root = ing_form(rnd.choice(EN_VERBS), perf)
        pieces = [(p, "PREFIX") for p in chain] + [(root, "FOREIGN"), ("e" if perf else "a", "SUFFIX")]
        w = "".join(p for p, _ in pieces)
        if w in gold_words:
            continue
        data.append(labels_for(pieces))
        synth += 1
    return data


def batches(data, vocab, bs, shuffle=True):
    # bucket by length so a batch has little padding, then shuffle the batch order
    idx = sorted(range(len(data)), key=lambda i: (len(data[i][0]), random.random() if shuffle else 0))
    starts = list(range(0, len(idx), bs))
    if shuffle:
        random.shuffle(starts)
    for s in starts:
        chunk = [data[i] for i in idx[s:s + bs]]
        L = max(len(w) for w, _, _ in chunk)
        x = torch.zeros(len(chunk), L, dtype=torch.long)
        yb = torch.full((len(chunk), L), -100, dtype=torch.long)
        yr = torch.full((len(chunk), L), -100, dtype=torch.long)
        for j, (w, b, r) in enumerate(chunk):
            x[j, :len(w)] = torch.tensor([vocab.get(c, UNK) for c in w])
            yb[j, :len(w)] = torch.tensor(b)
            yr[j, :len(w)] = torch.tensor(r)
        yield x, yb, yr


def main():
    torch.manual_seed(0)
    random.seed(0)
    t0 = time.time()
    with open(os.path.join(ROOT, "gold", "gold100_DRAFT.tsv"), encoding="utf-8") as f:
        gold_words = {g["word"] for g in csv.DictReader(f, delimiter="\t")}
    engine = KinSeg.load(os.path.join(ROOT, "models", "kinseg_engine.json"))
    data = build_data(engine, gold_words)
    random.shuffle(data)
    n_dev = 3000
    dev, train = data[:n_dev], data[n_dev:]
    chars = sorted({c for w, _, _ in data for c in w})
    vocab = {c: i + 2 for i, c in enumerate(chars)}
    print(f"[{time.time()-t0:4.0f}s] {len(train)} train / {len(dev)} dev words, {len(vocab)} chars", flush=True)
    net = BiLSTMSegmenter(len(vocab) + 2)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    ce = nn.CrossEntropyLoss(ignore_index=-100)
    best, best_state, start = -1, None, 0
    ckpt_path = os.path.join(ROOT, "models", "kinseg_neural_ckpt.pt")
    if os.path.exists(ckpt_path) and "--fresh" not in sys.argv:  # resume where the last run stopped
        ck = torch.load(ckpt_path, weights_only=False)
        if ck["vocab"] == vocab:
            net.load_state_dict(ck["net"])
            opt.load_state_dict(ck["opt"])
            best, best_state, start = ck["best"], ck["best_state"], ck["epoch"]
            print(f"resumed after epoch {start} (best dev so far {best:.2f}%)", flush=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    for ep in range(start, EPOCHS):
        net.train()
        tot = 0.0
        for bi, (x, yb, yr) in enumerate(batches(train, vocab, 512)):
            if bi % 50 == 0:
                print(f"[{time.time()-t0:4.0f}s]   epoch {ep+1} batch {bi}", flush=True)
            lb, lr_ = net(x)
            loss = ce(lb.reshape(-1, 2), yb.reshape(-1)) + 0.5 * ce(lr_.reshape(-1, len(ROLES)), yr.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        net.eval()
        exact = n = 0
        with torch.no_grad():
            for x, yb, yr in batches(dev, vocab, 512, shuffle=False):
                pb = net(x)[0].argmax(-1)
                mask = yb != -100
                exact += int(((pb == yb) | ~mask).all(dim=1).sum())
                n += x.shape[0]
        acc = 100 * exact / n
        print(f"[{time.time()-t0:4.0f}s] epoch {ep+1}: loss {tot:.1f}, dev words split exactly like teacher {acc:.2f}%",
              flush=True)
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in net.state_dict().items()}
            export(best_state, net.cfg, vocab, best)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "best": best, "best_state": best_state,
                    "epoch": ep + 1, "vocab": vocab}, ckpt_path)
    print(f"done, best dev {best:.2f}%")


def export(state, cfg, vocab, best):
    """Write the downloadable model files (called whenever the dev score improves)."""
    net = BiLSTMSegmenter(len(vocab) + 2)
    net.load_state_dict(state)
    torch.save({"state_dict": net.state_dict(), "cfg": net.cfg, "vocab": vocab, "roles": ROLES},
               os.path.join(ROOT, "models", "kinseg_neural.bin"))
    arrays = {k: v.numpy() for k, v in net.state_dict().items()}
    arrays["__meta__"] = np.array(json.dumps({"vocab": vocab, "cfg": net.cfg, "roles": ROLES}))
    np.savez_compressed(os.path.join(ROOT, "models", "kinseg_neural.npz"), **arrays)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"  saved models/kinseg_neural.bin + .npz ({n_params/1e6:.2f}M parameters), dev {best:.2f}%", flush=True)


if __name__ == "__main__":
    main()
