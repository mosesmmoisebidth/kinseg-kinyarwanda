# KinSeg: Morphology-Guided Subword Tokenization for Kinyarwanda

FRS final project (Justin, Aidan, Moses).

KinSeg splits Kinyarwanda words at real morpheme boundaries (subject, tense, object, root, extensions, final vowel)
instead of at arbitrary statistical points the way BPE / WordPiece do. It is built on the morphology tables
of [DeepKIN](https://github.com/anzeyimana/DeepKIN) (the toolkit behind KinyaBERT) and handles
**slang and code-switching**: English parts stay whole and only the Kinyarwanda affixes are split off.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mosesmmoisebidth/kinseg-kinyarwanda/blob/main/KinSeg_Colab.ipynb)

```
in:  Twarahamubonye biradutangaza
out: tw|ara|ha|mu|bon|ye  bi|ra|du|tangaz|a

in:  Bro ndagukunda kdi nzagupostinga
out: bro  n|da|gu|kund|a  kdi  n|za|gu|posting|a
```

## Results (Gold-100 benchmark)

100 hand-segmented words: 41 verbs, 29 nouns, 9 other word types, 21 slang / code-switch / tweet words
(49 of the 100 involve sound changes such as ku + iga -> kwiga). Metric = boundary F1 on split points.

| System | Boundary F1 (all) | Exact match (all) | F1 standard | F1 slang | Exact slang | Pieces/word |
|---|---|---|---|---|---|---|
| **KinSeg (ours: DeepKIN-guided)** | **85.7** | **61%** | **85.2** | **87.5** | **67%** | 3.17 |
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
python src/evaluate.py          # benchmark on gold/gold100_DRAFT.tsv
python src/make_figures.py      # results/figures/*.png
```

## Repository layout

```
src/kinseg_engine.py     the segmenter (rules + DeepKIN tables + cost model + slang handling)
src/segment.py           command line: segment any text
src/evaluate.py          benchmark of all systems on the gold set
gold/gold100_DRAFT.tsv   Gold-100: word, surface split, underlying morphemes, notes
models/                  trained KinSeg model + baselines
results/                 benchmark table, per-word predictions, figures
KinSeg_Colab.ipynb       one-click run in Google Colab
```

## Honest limitations

- **Gold-100 is a draft** pending a full native-speaker check (column `OK_or_fix`; `evaluate.py` applies any
  corrections typed there automatically). Annotation conventions are listed at the top of `src/make_gold_draft.py`.
- The engine was adjusted once after looking at its errors on this draft gold set
  (general rules only: class-5 nouns, unsplit long words, extensions after vowel-less roots, code-switch prefix choice).
  Before that change KinSeg scored 81.2 F1 / 45% exact (`results/benchmark_v1_before_fixes.md`). A fresh held-out
  word set is needed for a fully clean number.
- DeepKIN's own morphological analyzer (MorphoKIN) needs a license, Linux and 40 GB RAM, so it was not run here;
  we use its open morphology tables and its published analyses instead.
- Remaining error types: some perfective verb forms (`y|atsinz|e` vs gold `y|a|tsinz|e`), nouns with
  `nya-` stems, and tweet spellings such as `nange` (= nanjye).

## Credits

DeepKIN / KinyaBERT: Nzeyimana and Niyongabo Rubungo (ACL 2022), MIT license.
MasakhaPOS (Dione et al., 2023). AfriSenti (Muhammad et al., 2023). Morfessor 2.0 (Virpioja et al., 2013).
