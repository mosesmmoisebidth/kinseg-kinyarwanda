"""Vercel serverless function: GET /api/segment?text=...  or POST {"text": "..."}.
Returns, for every word, the KinSeg engine split, the KinSeg-Neural split and the GPT-4o tokenizer split."""
import hashlib
import json
import os
import re
import shutil
import sys
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(os.path.dirname(HERE), "lib")
sys.path.insert(0, os.path.join(LIB, "src"))

ROLE_INFO = {
    "AUG": ("prefix", "augment (initial vowel)"), "CL": ("prefix", "noun class prefix"),
    "SP": ("prefix", "subject marker"), "NEG": ("prefix", "negation"), "NEG2": ("prefix", "negation"),
    "TAM": ("prefix", "tense / aspect"), "TAM2": ("prefix", "aspect"), "OM": ("prefix", "object marker"),
    "REFL": ("prefix", "reflexive"), "ROOT": ("root", "verb root"), "STEM": ("root", "noun stem"),
    "EXT": ("suffix", "verb extension"), "PASS": ("suffix", "passive"), "FV": ("suffix", "final vowel"),
    "POST": ("suffix", "locative clitic"), "FOREIGN": ("foreign", "English / loan part, kept whole"),
    "WORD": ("word", "whole word, no affixes"),
}
SHORT = {"AUG": "augment", "CL": "class", "SP": "subject", "NEG": "negation", "NEG2": "negation", "TAM": "tense",
         "TAM2": "aspect", "OM": "object", "REFL": "reflexive", "ROOT": "root", "STEM": "stem", "EXT": "extension",
         "PASS": "passive", "FV": "final vowel", "POST": "locative", "FOREIGN": "English", "WORD": "word"}
NEURAL_ROLE = {"PREFIX": "prefix", "ROOT": "root", "SUFFIX": "suffix", "FOREIGN": "foreign", "WORD": "word"}
_state = {}


def models():
    if not _state:
        from kinseg_engine import KinSeg
        from neural import KinSegNeural
        _state["engine"] = KinSeg.load(os.path.join(LIB, "models", "kinseg_engine.json"))
        npz = os.path.join(LIB, "models", "kinseg_neural.npz")
        _state["neural"] = KinSegNeural.from_pretrained(npz) if os.path.exists(npz) else None
        try:
            url = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
            cache = "/tmp/tiktoken-cache" if os.path.isdir("/tmp") else os.path.join(LIB, ".tiktoken-cache")
            os.makedirs(cache, exist_ok=True)
            bundled = os.path.join(LIB, "o200k_base.tiktoken")
            target = os.path.join(cache, hashlib.sha1(url.encode()).hexdigest())
            if os.path.exists(bundled) and not os.path.exists(target):
                shutil.copy(bundled, target)
            os.environ["TIKTOKEN_CACHE_DIR"] = cache
            import tiktoken
            _state["gpt"] = tiktoken.get_encoding("o200k_base")
        except Exception:  # noqa: BLE001  comparison is optional
            _state["gpt"] = None
    return _state


def gpt_pieces(enc, word):
    if enc is None:
        return []
    out = [enc.decode_single_token_bytes(t).decode("utf-8", "replace") for t in enc.encode(" " + word)]
    out[0] = out[0].lstrip(" ")
    return [p for p in out if p]


def recase(pieces, tok):
    """Give the pieces back the capitals the user typed (the models work in lowercase)."""
    if "".join(pieces).lower() != tok.lower():
        return pieces
    out, i = [], 0
    for p in pieces:
        out.append(tok[i:i + len(p)])
        i += len(p)
    return out


def run(text):
    st = models()
    words = []
    for tok in re.findall(r"[A-Za-z]+|[^\sA-Za-z]+", text)[:80]:
        if not tok.isalpha():
            words.append({"word": tok, "punct": True})
            continue
        w = tok.lower()
        eng = [(p, t) for p, t in st["engine"].analyze(w) if t != "JOIN"]
        # an English verb inside slang (posting, bookinz) is the root; show it as the English part
        eng = [(p, "FOREIGN" if t == "ROOT" and len(p) >= 6 and p.endswith(("ing", "inz"))
                and st["engine"].is_english(p) else t) for p, t in eng]
        eng = list(zip(recase([p for p, _ in eng], tok), [t for _, t in eng]))
        nn = st["neural"].analyze(w) if st["neural"] else []
        nn = list(zip(recase([p for p, _ in nn], tok), [r for _, r in nn]))
        words.append({
            "word": tok,
            "engine": [{"piece": p, "role": ROLE_INFO.get(t, ("word", t))[0], "label": ROLE_INFO.get(t, ("word", t))[1], "short": SHORT.get(t, "")}
                       for p, t in eng],
            "neural": [{"piece": p, "role": NEURAL_ROLE.get(r, "word")} for p, r in nn],
            "gpt4o": recase(gpt_pieces(st["gpt"], w), tok),
        })
    return {"text": text, "words": words}


class handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        q = parse_qs(urlparse(self.path).query)
        text = (q.get("text") or [""])[0][:500]
        if not text.strip():
            return self._send(400, {"error": "Add some Kinyarwanda text with ?text=..."})
        self._send(200, run(text))

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            text = json.loads(self.rfile.read(min(n, 4000)) or b"{}").get("text", "")[:500]
        except ValueError:
            return self._send(400, {"error": "Send JSON like {\"text\": \"Murakoze cyane\"}"})
        if not text.strip():
            return self._send(400, {"error": "Type some Kinyarwanda text first."})
        self._send(200, run(text))

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
