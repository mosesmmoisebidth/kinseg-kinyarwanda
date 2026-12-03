"""Write gold/gold100_DRAFT.tsv: the 100-word benchmark, drafted for native-speaker review.

surface   = the written word split into morpheme pieces with '|'
canonical = underlying morphemes (DeepKIN morpheme inventory) with '-'
Conventions:
  - nouns: augment | class prefix | stem (noun stems are not split further, as in DeepKIN's noun template)
  - verbs: DeepKIN verb slots (neg, subject, tense incl. 'ara', objects, root, extensions, passive, final vowel)
  - sound changes keep the glide/consonant with the morpheme it came from: ku+iga -> kw|ig|a
  - perfective: split before 'ye' when it is written literally (bon|ye); otherwise the changed consonant
    stays on the root and only the final vowel splits (kor+ye -> koz|e)
  - tweet joins ("turi kumwe" -> turikumwe) are split at the word join and inside each word
  - abbreviations / loans with no Kinyarwanda morphology are one piece (kdi, bro)
  - code-switched words: only split where English meets Kinyarwanda; the English part stays whole
    (gu|posting|a, y|ara|mu|bookinz|e)  [team decision 12-02]
"""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (word, type, group, sound_change, surface, canonical, note)
G = [
    # ---- nouns ----
    ("umuntu", "N", "noun", 0, "u|mu|ntu", "u-mu-ntu", "class 1"),
    ("abantu", "N", "noun", 0, "a|ba|ntu", "a-ba-ntu", "class 2"),
    ("umwana", "N", "noun", 1, "u|mw|ana", "u-mu-ana", "mu+a -> mwa"),
    ("abana", "N", "noun", 1, "a|b|ana", "a-ba-ana", "ba+a -> ba"),
    ("igihugu", "N", "noun", 1, "i|gi|hugu", "i-ki-hugu", "Dahl's law ki -> gi"),
    ("ibihugu", "N", "noun", 0, "i|bi|hugu", "i-bi-hugu", "class 8"),
    ("inka", "N", "noun", 0, "i|n|ka", "i-n-ka", "class 9"),
    ("imbwa", "N", "noun", 1, "i|m|bwa", "i-n-bwa", "n+b -> mb"),
    ("amazi", "N", "noun", 0, "a|ma|zi", "a-ma-zi", "class 6"),
    ("ijambo", "N", "noun", 1, "i|jambo", "i-ri-jambo", "class 5, ri dropped"),
    ("amagambo", "N", "noun", 0, "a|ma|gambo", "a-ma-gambo", "class 6"),
    ("urugendo", "N", "noun", 0, "u|ru|gendo", "u-ru-gendo", "class 11"),
    ("akazi", "N", "noun", 0, "a|ka|zi", "a-ka-zi", "class 12"),
    ("ubuzima", "N", "noun", 0, "u|bu|zima", "u-bu-zima", "class 14"),
    ("ukuboko", "N", "noun", 0, "u|ku|boko", "u-ku-boko", "class 15"),
    ("ahantu", "N", "noun", 0, "a|ha|ntu", "a-ha-ntu", "class 16"),
    ("imisozi", "N", "noun", 0, "i|mi|sozi", "i-mi-sozi", "class 4"),
    ("icyumba", "N", "noun", 1, "i|cy|umba", "i-ki-umba", "ki+u -> cyu"),
    ("ibyumba", "N", "noun", 1, "i|by|umba", "i-bi-umba", "bi+u -> byu"),
    ("abanyeshuri", "N", "noun", 0, "a|ba|nyeshuri", "a-ba-nyeshuri", ""),
    ("amafaranga", "N", "noun", 0, "a|ma|faranga", "a-ma-faranga", ""),
    ("uburenganzira", "N", "noun", 0, "u|bu|renganzira", "u-bu-renganzira", ""),
    ("urubyiruko", "N", "noun", 0, "u|ru|byiruko", "u-ru-byiruko", ""),
    ("impamyabumenyi", "N", "noun", 1, "i|m|pamyabumenyi", "i-n-pamyabumenyi", "n+p -> mp"),
    ("ubushakashatsi", "N", "noun", 0, "u|bu|shakashatsi", "u-bu-shakashatsi", ""),
    ("ibitekerezo", "N", "noun", 0, "i|bi|tekerezo", "i-bi-tekerezo", ""),
    ("abanyarwanda", "N", "noun", 0, "a|ba|nyarwanda", "a-ba-nyarwanda", ""),
    ("utuntu", "N", "noun", 0, "u|tu|ntu", "u-tu-ntu", "class 13"),
    ("abanyamakuru", "N", "noun", 0, "a|ba|nyamakuru", "a-ba-nyamakuru", ""),
    # ---- verbs ----
    ("murakoze", "V", "verb", 1, "mu|ra|koz|e", "mu-ra-kor-ye", "kor+ye -> koze"),
    ("mwaramutse", "V", "verb", 1, "mw|a|ramuts|e", "mu-a-ramuk-ye", "ramuk+ye -> ramutse"),
    ("ndagukunda", "V", "verb", 1, "n|da|gu|kund|a", "n-ra-ku-kund-a", "n+r -> nd, Dahl ku -> gu"),
    ("ndabakunda", "V", "verb", 1, "n|da|ba|kund|a", "n-ra-ba-kund-a", "n+r -> nd"),
    ("kwiga", "V", "verb", 1, "kw|ig|a", "ku-ig-a", "slide example ku+iga -> kwiga"),
    ("gukora", "V", "verb", 1, "gu|kor|a", "ku-kor-a", "Dahl ku -> gu"),
    ("kuvuga", "V", "verb", 0, "ku|vug|a", "ku-vug-a", ""),
    ("gutekereza", "V", "verb", 1, "gu|tekerez|a", "ku-tekerez-a", "Dahl ku -> gu"),
    ("yagize", "V", "verb", 1, "y|a|giz|e", "a-a-gir-ye", "a+a -> ya, gir+ye -> gize"),
    ("twagiye", "V", "verb", 1, "tw|a|gi|ye", "tu-a-gi-ye", "tu+a -> twa"),
    ("ntitwagiye", "V", "verb", 1, "nti|tw|a|gi|ye", "nti-tu-a-gi-ye", "negation"),
    ("sinumva", "V", "verb", 0, "si|n|umv|a", "si-n-umv-a", "1sg negation"),
    ("turakora", "V", "verb", 0, "tu|ra|kor|a", "tu-ra-kor-a", ""),
    ("barabikoze", "V", "verb", 1, "ba|ra|bi|koz|e", "ba-ra-bi-kor-ye", "object marker"),
    ("twarahamubonye", "V", "verb", 1, "tw|ara|ha|mu|bon|ye", "tu-ara-ha-mu-bon-ye", "KinyaBERT paper example"),
    ("biradutangaza", "V", "verb", 1, "bi|ra|du|tangaz|a", "bi-ra-tu-tangar-y-a", "KinyaBERT paper example"),
    ("barakoresha", "V", "verb", 0, "ba|ra|kor|esh|a", "ba-ra-kor-ish-a", "causative ish -> esh"),
    ("gukoreshwa", "V", "verb", 1, "gu|kor|esh|w|a", "ku-kor-ish-w-a", "causative + passive"),
    ("gukorera", "V", "verb", 1, "gu|kor|er|a", "ku-kor-ir-a", "applicative ir -> er"),
    ("bakorana", "V", "verb", 0, "ba|kor|an|a", "ba-kor-an-a", "reciprocal"),
    ("kubwira", "V", "verb", 0, "ku|bwir|a", "ku-bwir-a", ""),
    ("nkubwire", "V", "verb", 0, "n|ku|bwir|e", "n-ku-bwir-e", "subjunctive"),
    ("ntimucikwe", "V", "verb", 0, "nti|mu|cik|w|e", "nti-mu-cik-w-e", "tweet: don't miss it"),
    ("mudufashe", "V", "verb", 1, "mu|du|fash|e", "mu-tu-fash-e", "Dahl tu -> du"),
    ("ndabona", "V", "verb", 1, "n|da|bon|a", "n-ra-bon-a", "n+r -> nd"),
    ("wasanga", "V", "verb", 1, "w|a|sang|a", "u-a-sang-a", "u+a -> wa"),
    ("umbwire", "V", "verb", 1, "u|m|bwir|e", "u-n-bwir-e", "n+b -> mb"),
    ("uravuze", "V", "verb", 1, "u|ra|vuz|e", "u-ra-vug-ye", "vug+ye -> vuze"),
    ("ndakurahiye", "V", "verb", 1, "n|da|ku|rahiy|e", "n-ra-ku-rahir-ye", "rahir+ye -> rahiye"),
    ("dutegereze", "V", "verb", 1, "du|tegerez|e", "tu-tegerez-e", "Dahl tu -> du"),
    ("tuzatsinda", "V", "verb", 0, "tu|za|tsind|a", "tu-za-tsind-a", "future za"),
    ("ntucikwe", "V", "verb", 1, "nt|u|cik|w|e", "nti-u-cik-w-e", "nti+u -> ntu"),
    ("kugaragara", "V", "verb", 0, "ku|garagar|a", "ku-garagar-a", ""),
    ("byagaragaye", "V", "verb", 1, "by|a|garagay|e", "bi-a-garagar-ye", "bi+a -> bya"),
    ("bitandukanye", "V", "verb", 0, "bi|tanduk|an|ye", "bi-tanduk-an-ye", "reciprocal + perfective"),
    ("yatsinze", "V", "verb", 1, "y|a|tsinz|e", "a-a-tsind-ye", "tsind+ye -> tsinze"),
    ("sindohoka", "V", "verb", 0, "si|n|dohok|a", "si-n-dohok-a", "tweet"),
    ("mbifurije", "V", "verb", 1, "m|bi|furij|e", "n-bi-fur-ir-ye", "n+b -> mb"),
    ("ndakwinginze", "V", "verb", 1, "n|da|kw|inginz|e", "n-ra-ku-ingin-ye", "ku+i -> kwi"),
    ("yashinzwe", "V", "verb", 1, "y|a|shinz|w|e", "a-a-shing-w-ye", "shing+w+ye -> shinzwe"),
    ("bazakomeza", "V", "verb", 0, "ba|za|komez|a", "ba-za-komez-a", "future za"),
    # ---- other word types ----
    ("wacu", "POSS", "other", 1, "w|acu", "u-acu", "possessive"),
    ("byanjye", "POSS", "other", 1, "by|anjye", "bi-anjye", "possessive"),
    ("zanyu", "POSS", "other", 1, "z|anyu", "zi-anyu", "possessive"),
    ("byiza", "ADJ", "other", 1, "by|iza", "bi-iza", "qualitative"),
    ("mwiza", "ADJ", "other", 1, "mw|iza", "mu-iza", "qualitative"),
    ("kinini", "ADJ", "other", 0, "ki|nini", "ki-nini", "qualitative"),
    ("babiri", "NUM", "other", 0, "ba|biri", "ba-biri", "numeral"),
    ("bitatu", "NUM", "other", 0, "bi|tatu", "bi-tatu", "numeral"),
    ("mwese", "QUANT", "other", 1, "mw|ese", "mu-ese", "quantifier"),
    # ---- slang / code-switch / tweet spellings ----
    ("gupostinga", "V", "slang", 1, "gu|posting|a", "ku-posting-a", "English part kept whole"),
    ("kubafollowinga", "V", "slang", 0, "ku|ba|following|a", "ku-ba-following-a", "English part kept whole"),
    ("wagufollowinga", "V", "slang", 1, "w|a|gu|following|a", "u-a-ku-following-a", "English part kept whole"),
    ("batamfollowinga", "V", "slang", 1, "ba|ta|m|following|a", "ba-ta-n-following-a", "English part kept whole"),
    ("yaramubookinze", "V", "slang", 1, "y|ara|mu|bookinz|e", "a-ara-mu-booking-ye", "English part kept whole; ing+ye -> inze"),
    ("baraziprintinga", "V", "slang", 0, "ba|ra|zi|printing|a", "ba-ra-zi-printing-a", "English part kept whole"),
    ("barazidowniloadinga", "V", "slang", 0, "ba|ra|zi|downiloading|a", "ba-ra-zi-downloading-a", "English part kept whole"),
    ("kumarkinga", "V", "slang", 0, "ku|marking|a", "ku-marking-a", "English part kept whole"),
    ("gutappinga", "V", "slang", 1, "gu|tapping|a", "ku-tapping-a", "English part kept whole"),
    ("bascamminga", "V", "slang", 0, "ba|scamming|a", "ba-scamming-a", "English part kept whole"),
    ("urankotinze", "V", "slang", 1, "u|ra|n|kotinz|e", "u-ra-n-quoting-ye", "English part kept whole (quote -> kot)"),
    ("wasafarinze", "V", "slang", 1, "w|a|safarinz|e", "u-a-safari-ing-ye", "Swahili loan part kept whole"),
    ("turikumwe", "JOIN", "slang", 0, "tu|ri|kumwe", "tu-ri-kumwe", "tweet join of: turi kumwe"),
    ("uziko", "JOIN", "slang", 0, "u|zi|ko", "u-zi-ko", "tweet join of: uzi ko"),
    ("ntakuntu", "JOIN", "slang", 0, "nta|ku|ntu", "nta-ku-ntu", "tweet join of: nta kuntu"),
    ("ubuse", "JOIN", "slang", 0, "ubu|se", "ubu-se", "tweet join of: ubu se"),
    ("nange", "SPELL", "slang", 0, "na|nge", "na-njye", "tweet spelling of nanjye"),
    ("ngewe", "SPELL", "slang", 0, "nge|we", "njye-we", "tweet spelling of njyewe"),
    ("kdi", "ABBR", "slang", 0, "kdi", "kandi", "abbreviation, no split"),
    ("kbs", "ABBR", "slang", 0, "kbs", "kabisa", "abbreviation, no split"),
    ("bro", "LOAN", "slang", 0, "bro", "bro", "English loan, no split"),
]


def main():
    freq = {}
    with open(os.path.join(ROOT, "data", "word_freq.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            freq[p[0]] = (int(p[1]), int(p[5]))
    assert len(G) == 100, len(G)
    assert len({g[0] for g in G}) == 100, "duplicate word"
    for w, *_rest in G:
        surf = _rest[3]
        assert surf.replace("|", "") == w, (w, surf)
    os.makedirs(os.path.join(ROOT, "gold"), exist_ok=True)
    out = os.path.join(ROOT, "gold", "gold100_DRAFT.tsv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter="\t")
        wr.writerow(["id", "word", "type", "group", "sound_change", "surface", "canonical", "note",
                     "corpus_freq", "tweet_freq", "OK_or_fix"])
        for i, (w, t, g, s, surf, can, note) in enumerate(G, 1):
            fr, tw = freq.get(w, (0, 0))
            wr.writerow([i, w, t, g, s, surf, can, note, fr, tw, ""])
    from collections import Counter
    print(Counter(g[2] for g in G), "sound-change:", sum(g[3] for g in G))
    print("not in corpus:", [g[0] for g in G if g[0] not in freq])
    print("wrote", out)


if __name__ == "__main__":
    main()
