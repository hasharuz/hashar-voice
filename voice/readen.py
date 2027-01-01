# English text -> sound, line by line, with Kokoro (Apache 2.0). Runs in its own Python environment, before ttsen.py (see voiceen.yml)
# usage: python voice/readen.py <say.zip> <kokoro voice> <shard> <shards> <first topics only, 0 = all> [note ...]
import json, sys, time, zipfile
from pathlib import Path
import numpy as np, soundfile as sf, torch
from kokoro import KModel, KPipeline

src, voice, shard, shards, first, only = zipfile.ZipFile(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6:]
SR, REPO = 24000, 'hexgrad/Kokoro-82M'
notes = (only or sorted(n[:-5] for n in src.namelist() if n.endswith('.json')))[shard::shards]
model = KModel(repo_id=REPO, config='k/config.json', model='k/kokoro-v1_0.pth').eval()
pipe = KPipeline(lang_code=voice[0], repo_id=REPO, model=model)

def trim(w):
    on = np.flatnonzero(np.abs(w) > .004)
    return w[max(0, on[0] - 240):on[-1] + 1200] if len(on) else w
for note in notes:
    t0, sec, topics = time.time(), 0, json.loads(src.read(note + '.json').decode('utf-8-sig'))
    out = Path('lines') / note; out.mkdir(parents=True, exist_ok=True); plan = []
    for i, t in enumerate(topics[:first or None]):
        lines = []
        for j, line in enumerate(x for x in t['t'].split('\n') if x.strip()):
            with torch.no_grad(): parts = [(r.phonemes, trim(r.audio.numpy())) for r in pipe(line, voice=f'k/{voice}.pt', speed=1, split_pattern=None)]
            # ❓ stands for a word the voice has no sounds for
            if not parts or any('❓' in p for p, _ in parts): print(f'::warning::no sounds {note} {line[:80]}', flush=True)
            w = np.concatenate([x for _, a in parts for x in (a, np.zeros(int(.25 * SR), np.float32))][:-1]); sec += len(w) / SR
            sf.write(out / f'{i}-{j}.wav', w, SR); lines.append({'f': f'{i}-{j}.wav', 'text': line})
        plan.append({'id': t['id'], 'lines': lines})
    (out / 'plan.json').write_text(json.dumps(plan), encoding='utf8')
    print(f'read {note} {sec:.0f}s in {time.time() - t0:.0f}s', flush=True)
