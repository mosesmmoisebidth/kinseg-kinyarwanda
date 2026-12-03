"""KinSeg-Neural: a character-level BiLSTM that splits Kinyarwanda words into morphemes.

For every character it predicts (1) does a new piece start here? and (2) the role of the piece
(prefix / root / suffix / English part / whole word). Trained by distillation from the KinSeg engine
(src/train_neural.py). Weights: models/kinseg_neural.bin (PyTorch state_dict + config) and
models/kinseg_neural.npz (same weights for NumPy-only inference, used by the web demo).

    from neural import KinSegNeural
    m = KinSegNeural.from_pretrained("models/kinseg_neural.bin")
    m.segment("twarahamubonye")   # ['tw', 'ara', 'ha', 'mu', 'bon', 'ye']
"""
import json
import os

import numpy as np

ROLES = ["PREFIX", "ROOT", "SUFFIX", "FOREIGN", "WORD"]
PAD, UNK = 0, 1

try:
    import torch
    import torch.nn as nn

    class BiLSTMSegmenter(nn.Module):
        def __init__(self, n_chars, emb=64, hidden=128, layers=2, dropout=0.2):
            super().__init__()
            self.cfg = dict(n_chars=n_chars, emb=emb, hidden=hidden, layers=layers, dropout=dropout)
            self.emb = nn.Embedding(n_chars, emb, padding_idx=PAD)
            self.lstm = nn.LSTM(emb, hidden, num_layers=layers, bidirectional=True, batch_first=True,
                                dropout=dropout if layers > 1 else 0.0)
            self.drop = nn.Dropout(dropout)
            self.boundary = nn.Linear(2 * hidden, 2)
            self.role = nn.Linear(2 * hidden, len(ROLES))

        def forward(self, x):
            h, _ = self.lstm(self.emb(x))
            h = self.drop(h)
            return self.boundary(h), self.role(h)
except ImportError:  # NumPy-only environments (e.g. the web demo)
    torch = None


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyBiLSTM:
    """Forward pass of the trained BiLSTM using NumPy only (no PyTorch needed)."""

    def __init__(self, weights, cfg):
        self.w, self.cfg = weights, cfg

    def _lstm_dir(self, x, layer, suffix):
        w_ih = self.w[f"lstm.weight_ih_l{layer}{suffix}"]
        w_hh = self.w[f"lstm.weight_hh_l{layer}{suffix}"]
        b = self.w[f"lstm.bias_ih_l{layer}{suffix}"] + self.w[f"lstm.bias_hh_l{layer}{suffix}"]
        H = w_hh.shape[1]
        h, c = np.zeros(H, dtype=np.float32), np.zeros(H, dtype=np.float32)
        xs = x @ w_ih.T + b
        out = np.zeros((x.shape[0], H), dtype=np.float32)
        for t in range(x.shape[0]):
            g = xs[t] + h @ w_hh.T
            i, f, gg, o = np.split(g, 4)
            c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(gg)
            h = _sigmoid(o) * np.tanh(c)
            out[t] = h
        return out

    def __call__(self, ids):
        x = self.w["emb.weight"][ids]
        for layer in range(self.cfg["layers"]):
            fwd = self._lstm_dir(x, layer, "")
            bwd = self._lstm_dir(x[::-1], layer, "_reverse")[::-1]
            x = np.concatenate([fwd, bwd], axis=1)
        b = x @ self.w["boundary.weight"].T + self.w["boundary.bias"]
        r = x @ self.w["role.weight"].T + self.w["role.bias"]
        return b, r


class KinSegNeural:
    def __init__(self, vocab, net, numpy_mode=False):
        self.vocab, self.net, self.numpy_mode = vocab, net, numpy_mode

    @classmethod
    def from_pretrained(cls, path):
        if path.endswith(".npz"):
            d = np.load(path, allow_pickle=False)
            meta = json.loads(str(d["__meta__"]))
            weights = {k: d[k] for k in d.files if k != "__meta__"}
            return cls(meta["vocab"], NumpyBiLSTM(weights, meta["cfg"]), numpy_mode=True)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        net = BiLSTMSegmenter(**ckpt["cfg"])
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        return cls(ckpt["vocab"], net)

    def encode(self, word):
        return [self.vocab.get(ch, UNK) for ch in word]

    def analyze(self, word):
        """Return list of (piece, role)."""
        word = word.lower()
        if not word:
            return []
        ids = self.encode(word)
        if self.numpy_mode:
            b, r = self.net(np.array(ids))
        else:
            with torch.no_grad():
                b, r = self.net(torch.tensor([ids]))
            b, r = b[0].numpy(), r[0].numpy()
        starts = [0] + [i for i in range(1, len(word)) if b[i, 1] > b[i, 0]]
        pieces = []
        for k, s in enumerate(starts):
            e = starts[k + 1] if k + 1 < len(starts) else len(word)
            role = ROLES[int(np.argmax(r[s:e].mean(axis=0)))]
            pieces.append((word[s:e], role))
        return pieces

    def segment(self, word):
        return [p for p, _ in self.analyze(word)]


if __name__ == "__main__":
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    m = KinSegNeural.from_pretrained(os.path.join(root, "models", "kinseg_neural.bin"))
    for w in (sys.argv[1:] or ["twarahamubonye", "gupostinga", "abanyeshuri"]):
        print(w, "->", "|".join(m.segment(w)))
