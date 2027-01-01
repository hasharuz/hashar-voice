# python voice/listenen.py : Whisper hears the pieces ttsen.py left in check/ and counts the words it hears differently
# Both texts go through Whisper's own normaliser, so "twenty" and "20" are the same word; letters of abbreviations may still differ
import re, librosa
from itertools import groupby
from pathlib import Path
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline
NAME = 'openai/whisper-small.en'
p = WhisperProcessor.from_pretrained(NAME)
asr = pipeline('automatic-speech-recognition', model=WhisperForConditionalGeneration.from_pretrained(NAME), tokenizer=p.tokenizer, feature_extractor=p.feature_extractor, device='cpu')
# G.D.P = GDP, per cent = %, a line longer than 30 s is cut by the recogniser, so its end may count as wrong
words = lambda s: re.sub(r'%', ' percent ', p.tokenizer.normalize(re.sub(r'\b(?:[A-Z]\.)+[A-Z]\b', lambda m: m[0].replace('.', ''), s).replace('per cent', 'percent'))).split()
def wrong(a, b):
    a, b = words(a), words(b); d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q, d[0] = d[0], i
        for j, y in enumerate(b, 1): q, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, q + (x != y))
    return d[-1], len(a)
for note, files in groupby(sorted(Path('check').glob('*.wav')), lambda f: f.stem.rsplit('-', 1)[0]):
  bad = of_all = 0; slips = []
  for f in files:
    text = f.with_suffix('.txt').read_text(encoding='utf8'); h = asr({'raw': librosa.load(f, sr=16000)[0], 'sampling_rate': 16000})['text'].strip()
    n, of = wrong(text, h); bad += n; of_all += of; slips += [f'{text} > {h}'] if n else []
  print(f'HEARD {note} wrong {bad} of {of_all} | ' + ' | '.join(slips), flush=True)
