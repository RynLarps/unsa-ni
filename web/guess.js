// plain js version of the python model (same steps as sklearn's
// TfidfVectorizer(analyzer="char_wb", sublinear_tf=True) + LogisticRegression)

export function makeGuesser(model) {
  const index = new Map(model.vocab.map((g, i) => [g, i]));
  const [minN, maxN] = model.ngram;

  // char_wb: pad each word with spaces, take every 1..4 letter chunk inside it
  function ngrams(text) {
    const out = [];
    const words = text.toLowerCase().replace(/\s\s+/g, " ").split(/\s+/).filter(Boolean);
    for (const word of words) {
      const w = Array.from(" " + word + " "); // Array.from = count emoji as 1 char like python
      for (let n = minN; n <= maxN; n++) {
        let offset = 0;
        out.push(w.slice(offset, offset + n).join(""));
        while (offset + n < w.length) {
          offset += 1;
          out.push(w.slice(offset, offset + n).join(""));
        }
        if (offset === 0) break; // word shorter than n
      }
    }
    return out;
  }

  return function guess(text) {
    // count n-grams we know
    const counts = new Map();
    for (const g of ngrams(text)) {
      const i = index.get(g);
      if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
    }
    // tf-idf: (1 + log(count)) * idf, then scale to length 1
    const feats = [];
    let norm = 0;
    for (const [i, c] of counts) {
      const v = (1 + Math.log(c)) * model.idf[i];
      feats.push([i, v]);
      norm += v * v;
    }
    norm = Math.sqrt(norm) || 1;
    // score per language, then softmax -> probabilities
    const scores = model.classes.map((_, k) => {
      let s = model.intercept[k];
      for (const [i, v] of feats) s += model.coef[k][i] * (v / norm);
      return s;
    });
    const max = Math.max(...scores);
    const exps = scores.map((s) => Math.exp(s - max));
    const total = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / total);

    const sorted = [...probs].sort((a, b) => b - a);
    const mixed = sorted[0] - sorted[1] < model.mixedGap && sorted[1] > 0.2;
    return { classes: model.classes, probs, known: feats.length, mixed };
  };
}
