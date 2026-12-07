# unsa ni?

guesses if a short text is **bisaya**, **tagalog**, or **english**. if two of them score close it says "mixed?" (like taglish)

runs fully in the browser, no server. type and the bars update live

## how it works (simple version)

- it doesnt look at whole words, it looks at tiny chunks of letters (1 to 4 letters long). like "kaayo" turns into `k`, `ka`, `kaa`, `aay`, `ayo` etc
- each language has chunks it uses a lot. bisaya has stuff like `kaay`, `nga`, `ug`. tagalog has `ng `, `mga`, `yung`. english has `th`, `ing`
- the model (logistic regression) learned a score for each chunk per language. add up the scores, the biggest one wins
- scores get turned into percents (softmax) so the bars add up to 100%
- "mixed?" = the top 2 languages are less than 35% apart

trained in python with scikit-learn, then i dumped the chunks + scores into `web/model.json` and rewrote the guessing part in plain js (`web/guess.js`). checked that js and python give the exact same answers on 2053 test texts (they do, 2053/2053)

## data

- [tatoeba](https://tatoeba.org) sentences for ceb / tgl / eng (CC BY 2.0 FR). thank u tatoeba
- tatoeba only has like 1.9k bisaya sentences so i also grabbed short sentences from wikipedia (CC BY-SA 4.0), same ~120 topics in all 3 languages so it cant just learn "wikipedia style = bisaya"
- english + tagalog capped at 8k tatoeba sentences each

| | tatoeba | wikipedia |
|---|---|---|
| bisaya | 1892 | 993 |
| tagalog | 7998 | 2624 |
| english | 8000 | 4775 |

bisaya still has way less so the model weights it extra (`class_weight="balanced"`)

## how good is it

**held-out test set** (5257 sentences it never saw, 20% split):

| | accuracy |
|---|---|
| bisaya | 92.4% |
| tagalog | 97.6% |
| english | 100% |
| overall | 98.2% |

```
confusion (rows = real, cols = guessed)
           bisaya  tagalog  english
bisaya        533       34       10
tagalog        47     2074        4
english         0        0     2555
```

**casual texts** i wrote myself (`casual.tsv`, texting style, slang, super short). this is the real test cuz tatoeba + wikipedia are formal:

| | accuracy |
|---|---|
| bisaya | 81% (13/16) |
| tagalog | 100% (15/15) |
| english | 86% (12/14) |
| overall | 89% (40/45) |

some it gets:
- "asa ka?" → bisaya 95%
- "saan ka na" → tagalog 99%
- "kapoy kaayo ko karon bai" → bisaya 100%
- "omw na" → mixed? (tagalog 54 / bisaya 45)

some it misses:
- "asa naka dong" → tagalog 79% (should be bisaya)
- "nakakaon na ka?" → tagalog 61% (bisaya, but "naka-" looks tagalog lol)
- "brb gonna grab food" → bisaya 65% (slang isnt in the training data)

## honest limits

- bisaya and tagalog share a lot of words (ang, na, ka, wala) so short texts get mixed up the most
- the "mixed?" thing is weak. it only caught 3 of my 8 taglish / bisaya+english texts, and flagged 5 of 45 normal texts as mixed by mistake. it only looks at the whole text, not word by word
- trained on formal sentences so slang + abbreviations (brb, rn, omw) are basically guesses
- only 3 languages. hiligaynon, waray, ilocano etc will get forced into one of the 3
- the casual test set is small (45 texts) and i wrote it myself so take the 89% with salt

## run it

```bash
python3 -m venv .venv
.venv/bin/pip install scikit-learn
.venv/bin/python get_data.py     # downloads data into data/ (wikipedia part is slow, it rate limits)
.venv/bin/python train.py        # trains, prints accuracy, writes web/model.json
node check_js.mjs                # checks js gives same answers as python
cd web && python3 -m http.server 8000   # open localhost:8000
```

## files

- `get_data.py` downloads tatoeba + wikipedia sentences
- `train.py` trains + tests + exports the model
- `casual.tsv` my hand-written casual test texts
- `web/` the demo (index.html, guess.js, model.json)
- `check_js.mjs` js vs python check
