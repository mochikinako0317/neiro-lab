"""Listening examples: {pentatonic, measured-slendro mean} x {harmonic, bonang} -> results/audio/*.mp3"""
import sys, os, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, wave
from model import load_scales, ROOT
SR = 22050
d = load_scales(); S = np.stack(d[d.set == "S"].steps_n.values)
# rotate each slendro so its steps best align, then average (positions)
ref = S[0]; al = []
for s in S:
    r = min(range(5), key=lambda r: np.abs(np.roll(s, -r) - ref).sum()); al.append(np.roll(s, -r))
slen = np.mean(al, 0)
SCALES = {"penta": np.array([200., 200, 300, 200, 300]), "slendro": slen}
def tone(f0, kind, dur=0.55):
    t = np.arange(int(SR * dur)) / SR
    if kind == "harmonic":
        n = np.arange(1, 11); fr, a = f0 * n, 10 ** (-3 * np.log2(n) / 20); env = np.minimum(t / 0.02, 1) * np.exp(-t * 3)
        return sum(ai * np.sin(2 * np.pi * fi * t) for fi, ai in zip(fr, a)) * env / a.sum()
    fr = f0 * np.array([1, 1.52, 3.46, 3.92]); dec = np.array([2.5, 4, 7, 8])
    return sum(np.sin(2 * np.pi * fi * t) * np.exp(-di * t) for fi, di in zip(fr, dec)) * np.minimum(t / 0.003, 1) / 4
def render(steps, kind, f0=262.):
    pos = np.concatenate([[0], np.cumsum(steps)])            # 6 notes incl. octave
    seq = list(range(6)) + list(range(4, -1, -1)) + [0, 2, 1, 3, 2, 4, 3, 5]
    out = np.concatenate([tone(f0 * 2 ** (pos[i] / 1200), kind) for i in seq])
    # dyad chord at the end: notes 0+2 then 0+1+3
    ch = sum(tone(f0 * 2 ** (pos[i] / 1200), kind, 1.6) for i in (0, 1, 3)) / 2
    return np.concatenate([out, ch])
os.makedirs(os.path.join(ROOT, "results/audio"), exist_ok=True)
for sn, st in SCALES.items():
    for kind in ("harmonic", "bonang"):
        x = render(st, kind); x = 0.8 * x / np.abs(x).max()
        w = os.path.join(ROOT, f"results/audio/{sn}_{kind}.wav")
        with wave.open(w, "wb") as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR); f.writeframes((x * 32767).astype(np.int16).tobytes())
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", w, "-b:a", "64k", w[:-4] + ".mp3"], check=True); os.remove(w)
print("slendro mean steps:", slen.round(0), "positions:", np.cumsum(np.r_[0, slen])[:-1].round(0))
