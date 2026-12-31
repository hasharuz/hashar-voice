// topic texts on stdin -> sentences for the voice; line: the sentence ends a line. The workflow copies this file to the repository root
// parts of a sentence: {ids, stress} for Ovoz TTS, {ru} for words in Russian letters, which the Russian voice reads
import { readFileSync } from "node:fs";
import { phonemize, splitSentences, spoken } from "./ovoz/uz-frontend.mjs";
const uz = (s) => {
  const { ids, stress, unknown } = phonemize(s);
  if (unknown.length) throw Error("unknown letters in " + s);
  return { ids, stress };
};
// an Uzbek ending on a Russian word is said by the Russian voice too: винительныйda
const END = { ning: "нинг", ni: "ни", ga: "га", gacha: "гача", da: "да", dagi: "даги", dan: "дан", lar: "лар", li: "ли", si: "си" };
const RU = /[А-Яа-яЁё]+(?:(?:[,;:?!]? |-| — )[А-Яа-яЁё]+)*(?:(?:ning|gacha|dagi|dan|lar|ni|ga|da|li|si)(?![a-zʻʼ]))?[?!]?/gu;
const parts = (s) => {
  const out = []; let at = 0;
  const add = (t) => { t = t.replace(/^[\s,;:.—-]+/u, ""); if (/[\p{L}\d]/u.test(t)) out.push(uz(t)); };
  for (const m of s.matchAll(RU)) {
    add(s.slice(at, m.index)); at = m.index + m[0].length;
    out.push({ ru: m[0].replace(/[a-z]+(?=[?!]?$)/, (e) => END[e]) });
  }
  add(s.slice(at));
  return out;
};
const topics = JSON.parse(readFileSync(0, "utf8"));
console.log(JSON.stringify(topics.map((t) => t.split("\n").flatMap((l) => splitSentences(l).map((s, i, a) => ({ line: i === a.length - 1, text: spoken(s), parts: parts(s) }))))));
