# python voice/listenen.py : Whisper hears the pieces ttsen.py left in check/ and counts the words it hears differently
# Both texts go through Whisper's own normaliser, so "twenty" and "20" are the same word; letters of abbreviations may still differ
import librosa
from pathlib import Path
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline
NAME = 'openai/whisper-small.en'
p = WhisperProcessor.from_pretrained(NAME)
asr = pipeline('automatic-speech-recognition', model=WhisperForConditionalGeneration.from_pretrained(NAME), tokenizer=p.tokenizer, feature_extractor=p.feature_extractor, chunk_length_s=30, device='cpu')
words = lambda s: p.tokenizer.normalize(s).split()
def wrong(a, b):
    a, b = words(a), words(b); d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q, d[0] = d[0], i
        for j, y in enumerate(b, 1): q, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, q + (x != y))
    return d[-1], len(a)
for f in sorted(Path('check').glob('*.wav')):
    text = f.with_suffix('.txt').read_text(encoding='utf8'); h = asr({'raw': librosa.load(f, sr=16000)[0], 'sampling_rate': 16000})['text'].strip()
    n, of = wrong(text, h); print(f'HEARD {f.stem} wrong {n} of {of}' + (f' | {text} | {h}' if n else ''), flush=True)
