"""Train the statistical baselines on our corpus: SentencePiece BPE, SentencePiece Unigram, Morfessor 2.0.

Gold words are raw text in the corpus like any other word; no gold segmentation is used anywhere here.
"""
import glob
import math
import os
import sys
import time

import sentencepiece as spm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
os.makedirs(MODELS, exist_ok=True)


def train_spm():
    corpus = ",".join(sorted(glob.glob(os.path.join(ROOT, "data", "corpus", "*.txt"))))
    for kind in ("bpe", "unigram"):
        t0 = time.time()
        spm.SentencePieceTrainer.train(
            input=corpus, model_prefix=os.path.join(MODELS, f"spm_{kind}32k"), vocab_size=32000,
            model_type=kind, character_coverage=1.0, input_sentence_size=2000000,
            shuffle_input_sentence=True, num_threads=8, minloglevel=2)
        print(f"spm {kind}: {time.time()-t0:.0f}s", flush=True)


def train_morfessor(min_freq=2):
    import morfessor
    data = []
    with open(os.path.join(ROOT, "data", "word_freq.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            w, tot = line.split("\t")[:2]
            tot = int(tot)
            if tot >= min_freq and w.isalpha():
                data.append((int(round(1 + math.log(tot))), w))  # log-dampened counts
    t0 = time.time()
    model = morfessor.BaselineModel()
    model.load_data(data)
    model.train_batch()
    morfessor.MorfessorIO().write_binary_model_file(os.path.join(MODELS, "morfessor.bin"), model)
    print(f"morfessor: {len(data)} types, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("spm", "all"):
        train_spm()
    if what in ("morfessor", "all"):
        train_morfessor()
