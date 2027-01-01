# The lines read by readen.py -> mp3 + topic start times (see voiceen.yml)
# usage: python voice/ttsen.py <out folder> <female|male> <own|plain>; own = in the voice of the Russian recordings (Chatterbox), plain = as it was read
import json, resource, subprocess, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
out, voice, own = Path(sys.argv[1]), sys.argv[2], sys.argv[3] == 'own'
SR, PIECE = 24000, 12
hush = lambda s: np.zeros(int(SR * s), np.float32)
if own:
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, 'kit')
    from src.chatterbox_.vc import ChatterboxVC
    from src.chatterbox_.models.s3gen import S3Gen
    subprocess.run(['curl', '-sSfL', '--retry', '3', '-o', 'v.mp3', f'https://kfu-work-api.kfu-work-api.workers.dev/audio/{voice}/ecointro.mp3'], check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', '7', '-t', '12', '-i', 'v.mp3', '-ar', str(SR), '-ac', '1', 'ref.wav'], check=True)
    g = S3Gen(meanflow=True); g.load_state_dict(load_file('base/s3gen_meanflow.safetensors'), strict=False)
    vc = ChatterboxVC(g.eval(), 'cpu'); vc.set_target_voice('ref.wav')
def turn(w):
    sf.write('s.wav', w, SR); torch.manual_seed(42); r = vc.generate('s.wav').numpy().squeeze()
    # a cut or endless piece shows as another length, a failed one as silence
    if abs(len(r) - len(w)) > .4 * SR or np.abs(r).max() < .05: print(f'::warning::piece {len(w) / SR:.1f}s became {len(r) / SR:.1f}s, peak {np.abs(r).max():.2f}', flush=True)
    return r
GAP = .5
def say(waves):
    """-> the sound of a topic and where each line ends in it"""
    done, batch = [], []
    def flush():
        if not batch: return
        r, at = turn(np.concatenate([x for w in batch for x in (w, hush(GAP))][:-1])), 0
        for k, w in enumerate(batch):
            # the tail of a sound rings a little into the pause
            a0, a1 = max(0, at - int(.04 * SR)), min(len(r), at + len(w) + (int(.12 * SR) if k < len(batch) - 1 else SR)); at += len(w) + len(hush(GAP))
            x = r[a0:a1].copy(); n = int(.01 * SR); x[:n] *= np.linspace(0, 1, n); x[-n:] *= np.linspace(1, 0, n); done.append(x)
        batch.clear()
    for w in waves:
        if not own: done.append(w); continue
        if batch and sum(len(b) / SR + GAP for b in batch) + len(w) / SR > PIECE: flush()
        batch.append(w)
    flush()
    ends, at = [], 0
    for w in done: ends.append(at + len(w)); at += len(w) + len(hush(GAP))
    return np.concatenate([x for w in done for x in (w, hush(GAP))][:-1]), ends
out.mkdir(parents=True, exist_ok=True); Path('check').mkdir(exist_ok=True); bad = []
for d in sorted(Path('lines').iterdir()):
    note, t0, pcm, at, marks, ends = d.name, time.time(), [], 0, [], []
    try:
        plan = json.loads((d / 'plan.json').read_text(encoding='utf8'))
        for t in plan:
            if pcm: pcm.append(hush(.9)); at += len(pcm[-1])
            marks.append([t['id'], round(at / SR, 1)]); w, e = say([sf.read(d / x['f'], dtype='float32')[0] for x in t['lines']]); pcm.append(w); ends.append(e); at += len(w)
        sf.write('note.wav', np.concatenate(pcm), SR)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', 'note.wav', '-af', 'loudnorm=I=-17:TP=-1.5:LRA=11', '-ar', str(SR), '-ac', '1', '-c:a', 'libmp3lame', '-b:a', '32k', str(out / f'{note}.mp3')], check=True)
        (out / f'{note}.json').write_text(json.dumps(marks))
        # about 40 s of the middle topic, whole lines: listenen.py hears them later
        i = len(ends) // 2; k = max(1, sum(e <= 40 * SR for e in ends[i]))
        for j in range(k):
            a = ends[i][j - 1] + len(hush(GAP)) if j else 0
            sf.write(f'check/{note}-{j:02d}.wav', np.concatenate([hush(.3), pcm[2 * i][a:ends[i][j]], hush(.3)]), SR); Path(f'check/{note}-{j:02d}.txt').write_text(plan[i]['lines'][j]['text'], encoding='utf8')
        print(f'{voice} {note} {at / SR:.0f}s audio in {time.time() - t0:.0f}s, memory at most {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB', flush=True)
    except Exception as e: bad.append(note); print(f'::error::{note} {e!r} {getattr(e, "stderr", "")}', flush=True)
sys.exit(f'failed: {bad}' if bad else 0)
