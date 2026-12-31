# Hashar: Uzbek speech text -> mp3 + topic start times in the voice of the live Russian recordings (see voiceuz.yml)
# Words in Russian letters are read by GigaEdge, the voice of the Russian recordings
# Ovoz TTS reads the text, Chatterbox turns the recording into our voice (the owner approved this on 2026-12-30)
# usage: python voice/ttsuz.py <say.zip> <out folder> <female|male> <shard> <shards> <fast|full> <seconds in one piece> [note ...]
import glob, hashlib, json, re, resource, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np, soundfile as sf

src, out, voice, shard, shards, way, piece, only = zipfile.ZipFile(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], float(sys.argv[7]), sys.argv[8:]
SR = 24000
hush = lambda s: np.zeros(int(SR * s), np.float32)
notes = (only or sorted(n[:-5] for n in src.namelist() if n.endswith('.json')))[shard::shards]
topics = {n: json.loads(src.read(n + '.json').decode('utf-8-sig')) for n in notes}
ids = {n: json.loads(subprocess.run(['node', 'idsuz.mjs'], input=json.dumps([t['t'] for t in topics[n]]), capture_output=True, text=True, check=True, encoding='utf8').stdout) for n in notes}

# Russian words first, before the big models take the memory. Same voices and tone as tts2.py
VID, TONE = {'female': ('voice_1', 'rubberband=pitch=1.0780:formant=shifted:pitchq=quality:window=long,treble=g=1.5:f=5000'),
             'male': ('voice_2', 'rubberband=pitch=0.9330:formant=shifted:pitchq=quality:window=long,bass=g=1.5:f=140')}[voice]
# the voice takes the stress from a plus before the vowel: звонИт -> звон+ит
stress = lambda t: re.sub(r'(?<=[а-яё])[АЕИОУЫЭЮЯ](?![А-ЯЁ])', lambda m: '+' + m[0].lower(), t).replace('Ё', 'ё')
rus = lambda t: Path('ru') / (hashlib.md5(t.encode()).hexdigest() + '.wav')
Path('ru').mkdir(exist_ok=True); t0 = time.time()
words = sorted({p['ru'] for n in notes for t in ids[n] for s in t for p in s['parts'] if 'ru' in p})
for t in words:
    r = subprocess.run([glob.glob('bin/**/audiocpp_cli', recursive=True)[0], '--task', 'tts', '--family', 'gigaedge_tts', '--model', 'm.gguf', '--backend', 'cpu', '--threads', '4', '--request-option', 'voice_id=' + VID,
                        '--session-option', 'gigaedge_tts.text_data_path=text', '--text', stress(t if t[-1] in '?!' else t + '.'), '--out', 'tmp.wav'], capture_output=True, text=True)
    if r.returncode: sys.exit('Russian voice: ' + r.stderr[-600:])
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', 'tmp.wav', '-af', f'aresample=48000,{TONE}', '-ar', str(SR), '-ac', '1', str(rus(t))], check=True)
if words: print(f'{len(words)} Russian pieces in {time.time() - t0:.0f}s', flush=True)

import torch, librosa, onnxruntime as ort
sys.path.insert(0, 'kit')
from src.chatterbox_.vc import ChatterboxVC

subprocess.run(['curl', '-sSfL', '--retry', '3', '-o', 'v.mp3', f'https://kfu-work-api.kfu-work-api.workers.dev/audio/{voice}/ecointro.mp3'], check=True)
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', '7', '-t', '12', '-i', 'v.mp3', '-ar', str(SR), '-ac', '1', 'ref.wav'], check=True)
if way == 'fast':
    from safetensors.torch import load_file
    from src.chatterbox_.models.s3gen import S3Gen
    g = S3Gen(meanflow=True); g.load_state_dict(load_file('base/s3gen_meanflow.safetensors'), strict=False)
    vc = ChatterboxVC(g.eval(), 'cpu')
else: vc = ChatterboxVC.from_local('base', 'cpu')
vc.set_target_voice('ref.wav')

# GitHub gives 8 GB: without this the memory grows with every new sentence length
so = ort.SessionOptions(); so.enable_cpu_mem_arena = False; so.enable_mem_pattern = False
reader, one = ort.InferenceSession('ovoz/ovoz-tts-v1.onnx', so, providers=['CPUExecutionProvider']), lambda x: np.array([x], np.float32)
def read(p):
    a = reader.run(['audio'], {'tokens': np.array([p['ids']], np.int64), 'stress': np.array([p['stress']], np.int64), 'voice': np.zeros(1, np.int64),
                               'speed': one(1), 'pitch_shift': one(0), 'pitch_range': one(1)})[0].squeeze()
    return librosa.effects.trim(a, top_db=40)[0]
def turn(w):
    sf.write('s.wav', w, SR); torch.manual_seed(42)
    r = vc.generate('s.wav').numpy().squeeze()
    # a cut or endless piece shows as another length, a failed one as silence
    if abs(len(r) - len(w)) > .4 * SR or np.abs(r).max() < .05: print(f'::warning::piece {len(w) / SR:.1f}s became {len(r) / SR:.1f}s, peak {np.abs(r).max():.2f}', flush=True)
    return r
level = lambda w: np.sqrt(np.mean(w[np.abs(w) > .01] ** 2)) if (np.abs(w) > .01).any() else 1
def say(sentences):
    """-> the sound and where each sentence ends in it"""
    seq = []  # [sound, pause after it, Russian?, ends a sentence?]
    for s in sentences:
        for i, p in enumerate(s['parts']):
            last = i == len(s['parts']) - 1
            w = librosa.effects.trim(sf.read(rus(p['ru']), dtype='float32')[0], top_db=40)[0] if 'ru' in p else read(p)
            seq.append([w, (.5 if s['line'] else .35) if last else .16, 'ru' in p, last])
    # Uzbek pieces go through our voice together, up to `piece` seconds; Russian ones are in our voice already
    def flush(batch):
        if not batch: return
        gap = [hush(max(x[1], .3)) for x in batch]
        r = turn(np.concatenate([y for x, g in zip(batch, gap) for y in (x[0], g)][:-1])); at = 0
        for k, (x, g) in enumerate(zip(batch, gap)):
            # the tail of a sound rings a little into the pause
            a0, a1 = max(0, at - int(.04 * SR)), min(len(r), at + len(x[0]) + (int(.1 * SR) if k < len(batch) - 1 else SR))
            at += len(x[0]) + len(g); w = r[a0:a1].copy(); n = int(.01 * SR); w[:n] *= np.linspace(0, 1, n); w[-n:] *= np.linspace(1, 0, n); x[0] = w
    batch = []
    for x in seq:
        if x[2]: continue
        if batch and sum(len(b[0]) / SR + max(b[1], .3) for b in batch) + len(x[0]) / SR > piece: flush(batch); batch = []
        batch.append(x)
    flush(batch)
    loud = [level(x[0]) for x in seq if not x[2]]; loud = float(np.median(loud)) if loud else .08
    done, ends, at = [], [], 0
    for w, pause, ru, last in seq:
        if ru: w = np.clip(w * loud / level(w), -.99, .99).astype(np.float32)
        done += [w, hush(pause)]; at += len(w)
        if last: ends.append(at)
        at += len(done[-1])
    return np.concatenate(done[:-1]), ends

out.mkdir(parents=True, exist_ok=True); Path('check').mkdir(exist_ok=True); bad = []
for note in notes:
    t0, pcm, at, marks, ends = time.time(), [], 0, [], []
    try:
        for topic, sentences in zip(topics[note], ids[note], strict=True):
            if pcm: pcm.append(hush(.9)); at += len(pcm[-1])
            marks.append([topic['id'], round(at / SR, 1)]); w, e = say(sentences); pcm.append(w); ends.append(e); at += len(w)
        sf.write('note.wav', np.concatenate(pcm), SR)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', 'note.wav', '-af', 'loudnorm=I=-17:TP=-1.5:LRA=11', '-ar', str(SR), '-ac', '1', '-c:a', 'libmp3lame', '-b:a', '32k', str(out / f'{note}.mp3')], check=True)
        (out / f'{note}.json').write_text(json.dumps(marks))
        # the first 25 s of the middle topic, whole sentences: listenuz.py hears them later
        i = len(ends) // 2; k = sum(e <= 25 * SR for e in ends[i])
        if k: sf.write(f'check/{note}.wav', pcm[2 * i][:ends[i][k - 1]], SR); Path(f'check/{note}.txt').write_text(' '.join(s['text'] for s in ids[note][i][:k]), encoding='utf8')
        print(f'{voice} {note} {at / SR:.0f}s audio in {time.time() - t0:.0f}s, memory at most {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB', flush=True)
    except Exception as e: bad.append(note); print(f'::error::{note} {e!r} {getattr(e, "stderr", "")}', flush=True)
sys.exit(f'failed: {bad}' if bad else 0)
