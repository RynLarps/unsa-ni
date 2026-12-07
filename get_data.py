"""downloads the training data into data/

1. tatoeba sentences for ceb / tgl / eng (CC BY 2.0 FR)
2. extra sentences from wikipedia (CC BY-SA 4.0), because tatoeba only has
   ~1.9k cebuano sentences. we grab the same topics in all 3 languages so the
   model can't cheat by learning "wikipedia style = bisaya".

output: data/sentences.tsv  (lang \t source \t text)
"""
import bz2
import hashlib
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA = Path(__file__).parent / "data"
UA = {"User-Agent": "unsa-ni-lang-guesser/0.1 (student ML project)"}
LANGS = {"ceb": "ceb", "tgl": "tl", "eng": "en"}  # tatoeba code -> wiki code
TATOEBA = "https://downloads.tatoeba.org/exports/per_language/{0}/{0}_sentences.tsv.bz2"
MAX_TATOEBA = 8000  # english + tagalog have way more than cebuano, so cap them
PER_ARTICLE = 40

# general topics that usually have human-written articles in all 3 wikis
TOPICS = """Philippines Cebu Cebu_City Manila Mindanao Visayas Bohol Davao_City Luzon Leyte
Negros Iloilo_City Cebuano_language Tagalog_language English_language Filipino_language
Jose_Rizal Andres_Bonifacio Emilio_Aguinaldo Lapu-Lapu Ferdinand_Magellan Sto._Niño_de_Cebu
Christmas Easter Jesus Bible Catholic_Church Islam Rice Coconut Mango Banana Fish Dog Cat
Chicken Water Sun Moon Earth Rain Typhoon Earthquake Volcano Mayon_Volcano Taal_Volcano
Ocean Pacific_Ocean Asia Europe Japan China United_States Spain Mathematics Science
Language Music Basketball Boxing Manny_Pacquiao School University Teacher Family Mother
Father Love Book Computer Internet Television Radio Telephone Money Food Bread Coffee
Water_buffalo Carabao Jeepney Sinulog Festival Fiesta Dance Song Poetry History War
World_War_II Philippine_Revolution Democracy President_of_the_Philippines Government
Hospital Medicine Disease Health Heart Brain Human Woman Man Child Tree Flower Forest
Mountain River Lake Island Beach Sea Animal Bird Insect Snake Horse Cow Pig Goat""".split()


def get(url):
    """download with a cache in data/cache, and slow retries (wikipedia rate-limits)"""
    cache = DATA / "cache" / (hashlib.md5(url.encode()).hexdigest() + ".bin")
    if cache.exists():
        return cache.read_bytes()
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                body = r.read()
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(body)
            time.sleep(1)  # be polite
            return body
        except Exception as e:
            wait = 10 * 2 ** attempt
            print(f"  retry {attempt + 1} in {wait}s ({e})")
            time.sleep(wait)
    raise RuntimeError("failed: " + url)


def tatoeba(lang):
    """stream the bz2 file and stop early (english is huge)"""
    cache = DATA / "cache" / f"tatoeba_{lang}.txt"
    if cache.exists():
        return cache.read_text().split("\n")
    out = _tatoeba(lang)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(out))
    return out


def _tatoeba(lang):
    url = TATOEBA.format(lang)
    req = urllib.request.Request(url, headers=UA)
    dec, buf, out = bz2.BZ2Decompressor(), b"", []
    with urllib.request.urlopen(req, timeout=120) as r:
        while len(out) < MAX_TATOEBA * 4:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            buf += dec.decompress(chunk)
            *lines, buf = buf.split(b"\n")
            for ln in lines:
                parts = ln.decode("utf-8", "ignore").split("\t")
                if len(parts) == 3:
                    out.append(parts[2].strip())
    random.Random(0).shuffle(out)
    return out[:MAX_TATOEBA]


def wiki_api(wiki, **params):
    params.update(format="json", formatversion="2")
    url = f"https://{wiki}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    return json.loads(get(url))


def wiki_titles():
    """english titles -> matching ceb / tl titles via interlanguage links"""
    titles = {"en": list(TOPICS), "ceb": [], "tl": []}
    for i in range(0, len(TOPICS), 50):
        batch = TOPICS[i:i + 50]
        for code in ("ceb", "tl"):
            d = wiki_api("en", action="query", prop="langlinks", lllang=code,
                         lllimit="max", redirects="1", titles="|".join(batch))
            for p in d["query"]["pages"]:
                for ll in p.get("langlinks", []):
                    titles[code].append(ll["title"])
    return titles


def split_sentences(text):
    text = re.sub(r"==+[^=]+==+", "\n", text)  # drop section headings
    for para in text.split("\n"):
        for s in re.split(r"(?<=[.!?])\s+", para.strip()):
            s = s.strip()
            words = s.split()
            if not (4 <= len(words) <= 25):
                continue
            if sum(c.isdigit() for c in s) > 4 or re.search(r"[()\[\]{}=|/<>]", s):
                continue
            if not s[0].isupper():
                continue
            yield s


def wiki_sentences(wiki, titles):
    out = []
    for t in titles:
        d = wiki_api(wiki, action="query", prop="extracts", explaintext="1",
                     redirects="1", titles=t)
        page = d["query"]["pages"][0]
        sents = list(dict.fromkeys(split_sentences(page.get("extract", ""))))
        out += sents[:PER_ARTICLE]
    return out


def main():
    DATA.mkdir(exist_ok=True)
    rows = []
    for lang in LANGS:
        sents = tatoeba(lang)
        print(f"tatoeba {lang}: {len(sents)}")
        rows += [(lang, "tatoeba", s) for s in sents]

    titles = wiki_titles()
    for lang, code in LANGS.items():
        sents = wiki_sentences(code, titles[code])
        print(f"wikipedia {lang}: {len(titles[code])} articles -> {len(sents)} sentences")
        rows += [(lang, "wikipedia", s) for s in sents]

    seen, clean = set(), []
    for lang, src, s in rows:
        s = s.replace("\t", " ")
        if s.lower() not in seen:
            seen.add(s.lower())
            clean.append((lang, src, s))
    with open(DATA / "sentences.tsv", "w") as f:
        for r in clean:
            f.write("\t".join(r) + "\n")
    print("saved", len(clean), "rows to data/sentences.tsv")


if __name__ == "__main__":
    main()
