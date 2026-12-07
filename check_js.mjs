// checks that the js model in web/ gives the same answers as python
// run after train.py:  node check_js.mjs
import { readFileSync } from "node:fs";
import { makeGuesser } from "./web/guess.js";

const model = JSON.parse(readFileSync("web/model.json", "utf8"));
const cases = JSON.parse(readFileSync("data/test_preds.json", "utf8"));
const guess = makeGuesser(model);
const argmax = (a) => a.indexOf(Math.max(...a));

let same = 0, maxDiff = 0;
for (const { text, probs } of cases) {
  const js = guess(text).probs;
  if (argmax(js) === argmax(probs)) same++;
  else console.log("different:", text, probs, js);
  for (let k = 0; k < js.length; k++) maxDiff = Math.max(maxDiff, Math.abs(js[k] - probs[k]));
}
console.log(`same top guess: ${same}/${cases.length}, biggest probability difference: ${maxDiff.toFixed(4)}`);
process.exit(same === cases.length ? 0 : 1);
