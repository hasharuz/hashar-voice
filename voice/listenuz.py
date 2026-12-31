# python voice/listenuz.py : another program hears the pieces ttsuz.py left in check/ and counts the words it hears differently
# Letters of abbreviations and formulas read as words count as wrong here, so only plain text shows a real mistake
import re, librosa
from pathlib import Path
from transformers import pipeline
asr = pipeline('automatic-speech-recognition', model='islomov/rubaistt_v2_medium', revision='af4601176140501f8ffbced420f6e2e23c9bb071', device='cpu')
words = lambda s: re.sub(r'[^a-z ]+', ' ', re.sub("[ʻʼ‘’`´']", '', s.lower())).split()
def wrong(a, b):
    a, b = words(a), words(b); d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1], len(a)
for f in sorted(Path('check').glob('*.wav')):
    text = f.with_suffix('.txt').read_text(encoding='utf8')
    h = asr({'raw': librosa.load(f, sr=16000)[0], 'sampling_rate': 16000}, generate_kwargs={'language': 'uz', 'task': 'transcribe'})['text'].strip()
    n, of = wrong(text, h); print(f'HEARD {f.stem} wrong {n} of {of}' + (f' | {text} | {h}' if n > of * .15 else ''), flush=True)