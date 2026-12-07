"""trains the language guesser and exports it for the browser

model = char n-grams (1-4 letters) -> tf-idf -> logistic regression
writes: web/model.json, data/test_preds.json (for checking the js matches)
"""
import json
import random
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
LANGS = ["ceb", "tgl", "eng"]
NAMES = {"ceb": "bisaya", "tgl": "tagalog", "eng": "english"}
MIXED_GAP = 0.35  # if top two languages are closer than this -> "mixed?"


def load():
    rows = [ln.rstrip("\n").split("\t") for ln in open(ROOT / "data/sentences.tsv")]
    return [r[2] for r in rows], [r[0] for r in rows], [r[1] for r in rows]


def is_mixed(p):
    a, b = sorted(p)[-2:][::-1]
    return a - b < MIXED_GAP and b > 0.2


def report(title, y_true, y_pred):
    print(f"\n== {title} ==")
    for lang in LANGS:
        idx = [i for i, y in enumerate(y_true) if y == lang]
        if idx:
            acc = np.mean([y_pred[i] == lang for i in idx])
            print(f"  {NAMES[lang]:8s} {acc:6.1%}  ({len(idx)} texts)")
    print(f"  overall  {np.mean(np.array(y_true) == np.array(y_pred)):6.1%}")
    cm = confusion_matrix(y_true, y_pred, labels=LANGS)
    print("  confusion (rows = real, cols = guessed):")
    print("           " + " ".join(f"{NAMES[l]:>8s}" for l in LANGS))
    for lang, row in zip(LANGS, cm):
        print(f"  {NAMES[lang]:8s} " + " ".join(f"{v:8d}" for v in row))


def main():
    X, y, src = load()
    Xtr, Xte, ytr, yte, str_, ste = train_test_split(
        X, y, src, test_size=0.2, random_state=42, stratify=[a + b for a, b in zip(y, src)])

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), lowercase=True,
                          sublinear_tf=True, min_df=3, max_features=30000)
    clf = LogisticRegression(C=10, max_iter=2000, class_weight="balanced")
    clf.fit(vec.fit_transform(Xtr), ytr)
    classes = list(clf.classes_)

    pred = clf.predict(vec.transform(Xte))
    report(f"held-out test set ({len(Xte)} sentences)", yte, list(pred))
    for s in ("tatoeba", "wikipedia"):
        idx = [i for i, v in enumerate(ste) if v == s]
        print(f"  {s}: {np.mean([pred[i] == yte[i] for i in idx]):.1%}")

    casual = [ln.rstrip("\n").split("\t") for ln in open(ROOT / "casual.tsv") if ln.strip()]
    single = [(l, t) for l, t in casual if l != "mix"]
    cp = clf.predict(vec.transform([t for _, t in single]))
    report(f"hand-written casual texts ({len(single)})", [l for l, _ in single], list(cp))
    probs = clf.predict_proba(vec.transform([t for _, t in casual]))
    print("\n  each casual text:")
    for (l, t), p in zip(casual, probs):
        top = classes[int(np.argmax(p))]
        flag = " MIXED?" if is_mixed(p) else ""
        ok = "" if l == "mix" else (" ok" if top == l else " WRONG")
        ps = " ".join(f"{NAMES[c][:3]} {v:.2f}" for c, v in zip(classes, p))
        print(f"   [{l}] {t:40s} -> {ps}{flag}{ok}")
    mixed = [p for (l, _), p in zip(casual, probs) if l == "mix"]
    print(f"\n  mixed texts flagged as mixed: {sum(map(is_mixed, mixed))}/{len(mixed)}")
    singles = [p for (l, _), p in zip(casual, probs) if l != "mix"]
    print(f"  single-language texts wrongly flagged mixed: {sum(map(is_mixed, singles))}/{len(singles)}")

    # export for the browser: vocab, idf, weights (rounded to keep the file small)
    vocab = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
    model = {
        "classes": classes,
        "ngram": [1, 4],
        "mixedGap": MIXED_GAP,
        "vocab": vocab,
        "idf": [round(float(v), 4) for v in vec.idf_],
        "coef": [[round(float(v), 4) for v in row] for row in clf.coef_],
        "intercept": [round(float(v), 4) for v in clf.intercept_],
    }
    (ROOT / "web").mkdir(exist_ok=True)
    with open(ROOT / "web/model.json", "w") as f:
        json.dump(model, f, separators=(",", ":"), ensure_ascii=False)

    # save python predictions on a test sample so check_js.mjs can compare
    sample = random.Random(0).sample(range(len(Xte)), min(2000, len(Xte)))
    texts = [Xte[i] for i in sample] + [t for _, t in casual]
    pp = clf.predict_proba(vec.transform(texts))
    with open(ROOT / "data/test_preds.json", "w") as f:
        json.dump([{"text": t, "probs": p.tolist()} for t, p in zip(texts, pp)], f, ensure_ascii=False)
    print(f"\nsaved web/model.json ({(ROOT / 'web/model.json').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
