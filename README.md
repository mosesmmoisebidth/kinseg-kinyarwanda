# KinSeg: Morphology-Guided Subword Tokenization for Kinyarwanda

FRS final project (Justin, Aidan, Moses).

KinSeg splits Kinyarwanda words at real morpheme boundaries (subject, tense, object, root, extensions, final vowel)
instead of at arbitrary statistical points the way BPE / WordPiece do. It is built on the morphology tables
of [DeepKIN](https://github.com/anzeyimana/DeepKIN) (the toolkit behind KinyaBERT) and handles
**slang and code-switching**: English parts stay whole and only the Kinyarwanda affixes are split off.

**Try it live: https://kinseg-kinyarwanda.vercel.app** (type any Kinyarwanda, slang welcome)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mosesmmoisebidth/kinseg-kinyarwanda/blob/main/KinSeg_Colab.ipynb)

Two models, both included:

- **KinSeg engine** (`models/kinseg_engine.json`): DeepKIN morphology tables + sound-change rules + a cost model
  trained on 4.8M words. Gives each piece its role (subject, tense, object, root, ...).
- **KinSeg-Neural** (`models/kinseg_neural.bin`, 2.4 MB, 0.6M parameters): a character BiLSTM trained from the
  engine's output on 117k corpus words plus 15k synthetic code-switch words. The 100 test words were left out
  of its training. Runs on CPU, also as plain NumPy (`models/kinseg_neural.npz`).

```
in:  Twarahamubonye biradutangaza
out: tw|ara|ha|mu|bon|ye  bi|ra|du|tangaz|a

in:  Bro ndagukunda kdi nzagupostinga
out: bro  n|da|gu|kund|a  kdi  n|za|gu|posting|a
```

## Results (Gold-100 benchmark)

100 hand-segmented words: 41 verbs, 29 nouns, 9 other word types, 21 slang / code-switch / tweet words
(49 of the 100 involve sound changes such as ku + iga -> kwiga). No proper names.

**Boundary F1** = how accurately a system finds the cut points inside a word (0 to 100). Precision asks
"of the cuts it made, how many are real?", recall asks "of the real cuts, how many did it find?", F1 combines both.
Example: `ndagukunda`, correct `n|da|gu|kund|a`. GPT-4o's tokenizer cuts `nd|ag|uk|unda`: none of its cuts are
real, F1 = 0. **Exact match** = the whole word split exactly right.

| System | Boundary F1 (all) | Exact match (all) | F1 standard | F1 slang | Exact slang | Pieces/word |
|---|---|---|---|---|---|---|
| **KinSeg-Neural (ours: BiLSTM .bin)** | **89.5** | **71%** | **90.3** | 86.3 | **71%** | 3.33 |
| **KinSeg engine (ours: DeepKIN-guided)** | 85.7 | 61% | 85.2 | **87.5** | 67% | 3.17 |
| XLM-R tokenizer (multilingual) | 37.7 | 9% | 37.7 | 37.8 | 14% | 2.97 |
| kin-tokenizer (PyPI) | 34.0 | 5% | 34.1 | 33.6 | 19% | 2.69 |
| SentencePiece Unigram 32k (our corpus) | 29.2 | 5% | 17.0 | 58.7 | 24% | 1.72 |
| SentencePiece BPE 32k (our corpus) | 23.4 | 4% | 21.4 | 28.3 | 19% | 1.73 |
| KinyaBERT-large tokenizer (HF) | 19.7 | 3% | 15.0 | 32.1 | 14% | 1.52 |
| Morfessor 2.0 (our corpus) | 18.3 | 3% | 5.7 | 48.8 | 14% | 1.52 |
| GPT-4o tokenizer (o200k) | 12.7 | 7% | 14.1 | 8.2 | 10% | 2.81 |

![benchmark](results/figures/fig1_benchmark_f1.png)
![examples](results/figures/fig3_examples.png)
![demo](results/figures/fig4_live_demo.png)

Per-word predictions of every system: [`results/predictions.tsv`](results/predictions.tsv).

### By kind of word (words split exactly right)

| Kind | Words | KinSeg engine | KinSeg-Neural | GPT-4o tokenizer |
|---|---|---|---|---|
| Verbs | 41 | 24 | 24 | 0 |
| Nouns | 29 | 15 | 25 | 0 |
| Possessives, adjectives, numerals, quantifier | 9 | 8 | 7 | 5 |
| Slang: 12 code-switch verbs, 4 tweet word-joins, 2 tweet spellings, 2 abbreviations, 1 loan | 21 | 14 | 15 | 2 |
| **All** | **100** | **61** | **71** | **7** |

### Run a model on the 100 test words

```bash
python src/run_gold.py                 # KinSeg engine, word by word with OK / X
python src/run_gold.py --model neural  # the neural net (.bin)
python src/run_gold.py --model both    # side by side
```

It prints every word (gold split, model split, OK or X), then the score per kind of word, and writes
`results/gold100_per_word.tsv` and `results/per_kind.csv`.

### Use the neural net in your own code

Download `kinseg_neural.bin` from [Releases](https://github.com/mosesmmoisebidth/kinseg-kinyarwanda/releases/latest)
(or use `models/kinseg_neural.bin` in this repo) together with `src/neural.py`:

```python
from neural import KinSegNeural
m = KinSegNeural.from_pretrained("models/kinseg_neural.bin")   # needs torch; the .npz needs only numpy
m.segment("barazipostinga")   # ['ba', 'ra', 'zi', 'posting', 'a']
m.analyze("twarahamubonye")   # pieces with roles PREFIX / ROOT / SUFFIX / FOREIGN / WORD
```

Retrain it (CPU, about 6 minutes, resumes from `models/kinseg_neural_ckpt.pt` if stopped):
`python src/train_neural.py`.

### Screenshots for slides

`results/screenshots/` (made by `python src/make_screenshots.py`): command-line inputs and outputs, all 100
words right or wrong for both models, accuracy by kind of word, all 21 slang words, sound-change words,
standard vs slang for every system, the training corpus, the neural net training log and usage.

## How it works

1. **DeepKIN morphology tables** (`third_party/deepkin/language_data.py`, copied from DeepKIN, MIT license):
   the inventory of every morpheme slot. Verb: negation, subject, tense, 3 object markers, reflexive, root,
   extensions, passive, final vowel, post-final. Noun: augment, class prefix, stem.
2. **Sound-change rules** (ours): each morpheme maps to its written forms, e.g. ku + iga -> kw|ig|a,
   Dahl's law ku -> gu / tu -> du / ki -> gi, n + b -> mb, n + ra -> nda, bi + vowel -> by, nti + vowel -> nt,
   and vowel harmony of extensions (ir/er, ish/esh, ...).
3. **DeepKIN teacher signal**: the DeepKIN repo ships its analyzer's output for about 300k sentences
   (news, AfriSenti tweets, translated GLUE). For each word we read DeepKIN's word type (verb / noun / no affixes)
   and use it as a hint for 73.5k word types.
4. **Corpus-trained cost model** (Morfessor-style hard EM, 80k word types, 4.8M-token corpus): roots and affixes that
   occur often become cheap, so the best analysis among all those the rules allow is chosen.
5. **Slang / code-switching**: if a word contains letter patterns that never occur in native Kinyarwanda
   (learned from the corpus) it is treated as foreign: English words and abbreviations (`bro`, `kdi`) stay whole,
   and code-switched verbs are split only between the Kinyarwanda affixes and the English part
   (`gu|posting|a`, `y|ara|mu|bookinz|e`). Tweet word-joins (`turikumwe` = `turi kumwe`) are split at the join
   when the two-word spelling is more common in the corpus.

## Data

| Source | Use |
|---|---|
| Kinyarwanda Wikipedia (wikimedia/wikipedia 20231101.rw) | corpus |
| MasakhaPOS Kinyarwanda (CC-BY-NC-4.0) | corpus |
| DeepKIN datasets: KINLP NER news, AfriSenti Kinyarwanda tweets, GLUE translated to Kinyarwanda | corpus + DeepKIN hints |
| dwyl/english-words (public domain) | detecting English parts in code-switched words |

Total: 293k lines, 4.78M tokens, 204k unique words. No open copy of the Bibiliya Yera was found, so it is not used.
Corpora are downloaded by the scripts, not stored in this repo.

## Run it

Colab: click the badge above and run all cells (about 10 minutes, CPU only). The last cell downloads a zip of the results.

Local (Python 3.10+):

```bash
pip install -r requirements.txt
python src/segment.py "Twarahamubonye biradutangaza"        # uses the trained model in models/
python src/segment.py --tags "Abana bagiye kwiga"            # with morpheme roles

# full rebuild from scratch
git clone --depth 1 https://github.com/anzeyimana/DeepKIN external/DeepKIN
git clone --depth 1 https://github.com/masakhane-io/masakhane-pos data/raw/masakhane-pos
curl -L -o data/raw/wiki_rw.parquet https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.rw/train-00000-of-00001.parquet
python src/build_corpus.py      # corpus + word frequencies
python src/deepkin_hints.py     # DeepKIN word-type hints
python src/train_baselines.py   # SentencePiece BPE / Unigram, Morfessor
python src/train_kinseg.py      # KinSeg cost model
python src/train_neural.py      # KinSeg-Neural (.bin / .npz), distilled from the engine
python src/evaluate.py          # benchmark on gold/gold100_DRAFT.tsv
python src/run_gold.py --model both   # per-word results on the 100 test words
python src/make_figures.py      # results/figures/*.png
python src/make_screenshots.py  # results/screenshots/*.png
```

Web demo (`web/`, deployed on Vercel as a static page + one Python function):

```bash
python web/build_web.py         # copies the models into web/lib and the benchmark into web/assets
python web/dev_server.py        # local preview at http://localhost:8790
cd web && vercel deploy --prod  # publish
```

## Repository layout

```
src/kinseg_engine.py     the segmenter (rules + DeepKIN tables + cost model + slang handling)
src/neural.py            KinSeg-Neural: BiLSTM model, loads .bin (torch) or .npz (numpy only)
src/train_neural.py      trains the neural net from the engine's output
src/segment.py           command line: segment any text
src/evaluate.py          benchmark of all systems on the gold set
src/run_gold.py          run a model on the 100 test words, word by word
gold/gold100_DRAFT.tsv   Gold-100: word, surface split, underlying morphemes, notes
models/                  trained KinSeg engine, neural net (.bin/.npz) + baselines
results/                 benchmark table, per-word predictions, figures, screenshots
web/                     the live demo (static page + Python API for Vercel)
KinSeg_Colab.ipynb       one-click run in Google Colab
```

## Honest limitations

- **Gold-100 is a draft** pending a full native-speaker check (column `OK_or_fix`; `evaluate.py` applies any
  corrections typed there automatically). Annotation conventions are listed at the top of `src/make_gold_draft.py`.
- The engine was adjusted once after looking at its errors on this draft gold set
  (general rules only: class-5 nouns, unsplit long words, extensions after vowel-less roots, code-switch prefix choice).
  Before that change KinSeg scored 81.2 F1 / 45% exact (`results/benchmark_v1_before_fixes.md`). A fresh held-out
  word set is needed for a fully clean number.
- The neural net never saw the 100 test words. Its best epoch was picked by agreement with the engine on
  3,000 other corpus words, not by the gold score. It beats the engine mostly on nouns, where it smooths out
  the engine's habit of leaving rare nouns whole.
- DeepKIN's own morphological analyzer (MorphoKIN) needs a license, Linux and 40 GB RAM, so it was not run here;
  we use its open morphology tables and its published analyses instead.
- Remaining error types: some perfective verb forms (`y|atsinz|e` vs gold `y|a|tsinz|e`), nouns with
  `nya-` stems, and tweet spellings such as `nange` (= nanjye).

## Credits

DeepKIN / KinyaBERT: Nzeyimana and Niyongabo Rubungo (ACL 2022), MIT license.
MasakhaPOS (Dione et al., 2023). AfriSenti (Muhammad et al., 2023). Morfessor 2.0 (Virpioja et al., 2013).
