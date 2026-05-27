"""Synthesize the soundtrack: A minor, 120 BPM, 22 s, cuts on beats."""
import numpy as np, wave, sys
SR = 48000; DUR = 22.0; BPM = 120; BEAT = 60 / BPM
N = int(SR * DUR); t = np.arange(N) / SR
mix = np.zeros((N, 2))
CUTS = [3.5, 8.0, 12.0, 16.0, 19.5]
f = lambda n: 440 * 2 ** ((n - 69) / 12)  # midi -> Hz

def env(n, a, d, s, r, hold):
    A = int(a * SR); D = int(d * SR); H = max(int(hold * SR), A + D); R = int(r * SR)
    e = np.zeros(H + R)
    e[:A] = np.linspace(0, 1, A, endpoint=False)
    e[A:A + D] = np.linspace(1, s, D, endpoint=False)
    e[A + D:H] = s
    e[H:] = np.linspace(s, 0, R)
    return e[:n] if n < len(e) else np.pad(e, (0, n - len(e)))

def add(sig, start, gain=1.0, pan=0.0):
    i = int(start * SR); j = min(N, i + len(sig))
    if j <= i: return
    l, r = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    mix[i:j, 0] += sig[: j - i] * gain * l
    mix[i:j, 1] += sig[: j - i] * gain * r

def tone(freq, dur, harm=(1, .5, .25), detune=0.0):
    tt = np.arange(int(dur * SR)) / SR
    s = sum(a * np.sin(2 * np.pi * freq * (k + 1) * tt * (1 + detune)) for k, a in enumerate(harm))
    return s / sum(harm)

def lowpass(x, alpha):
    y = np.zeros_like(x); acc = 0.0
    for i in range(len(x)):
        acc += alpha * (x[i] - acc); y[i] = acc
    return y

# chords: Am F C G per 2-second bar (two beats... 4 beats per bar = 2 s)
CH = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]]
for bar in range(11):
    st = bar * 2.0; notes = CH[bar % 4] if bar < 10 else CH[0]
    dur = 2.0 if bar < 10 else 2.0
    for n in notes:
        for det, pan in ((0.002, -0.5), (-0.002, 0.5)):
            s = tone(f(n), dur + 0.6, (1, .35, .15, .08), det) * env(int((dur + .6) * SR), .35, .3, .7, .6, dur)
            add(s, st, 0.07, pan)
# bass: root 8ths from 3.5 s, rests in outro
for k in range(int(3.5 / (BEAT / 2)), int(19.5 / (BEAT / 2))):
    st = k * BEAT / 2; root = CH[int(st // 2) % 4][0] - 12
    s = tone(f(root), 0.22, (1, .3, .1)) * env(int(.22 * SR), .005, .08, .5, .1, .12)
    add(np.tanh(2 * s), st, 0.16 if k % 2 == 0 else 0.11)
# kick on beats from 3.5 s; four-on-the-floor from 12 s
def kick():
    tt = np.arange(int(.3 * SR)) / SR
    fr = 50 + 70 * np.exp(-tt * 30)
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-tt * 9)
for b in range(int(3.5 / BEAT), int(19.5 / BEAT)):
    st = b * BEAT
    if st < 12 and b % 2: continue
    add(kick(), st, 0.42)
# hats: offbeat from 8 s, soft
rng = np.random.default_rng(0)
hat = np.diff(rng.standard_normal(int(.06 * SR)), prepend=0) * np.exp(-np.arange(int(.06 * SR)) / SR * 70)
for b in range(int(8 / BEAT), int(19.5 / BEAT)):
    add(hat, b * BEAT + BEAT / 2, 0.035, 0.4)
# pluck arpeggio from 12 s (A minor pentatonic, in key)
ARP = [69, 72, 76, 79, 76, 72, 74, 72]
for k in range(int(12 / (BEAT / 2)), int(19.5 / (BEAT / 2))):
    st = k * BEAT / 2; n = ARP[k % len(ARP)]
    s = tone(f(n), .35, (1, .4, .15)) * np.exp(-np.arange(int(.35 * SR)) / SR * 9)
    add(s, st, 0.06, 0.3 if k % 2 else -0.3)
# transitions: soft filtered noise swell into each cut, in time with the grid
for c in CUTS:
    L = int(BEAT * SR)
    sw = lowpass(rng.standard_normal(L), 0.05) * np.linspace(0, 1, L) ** 2
    add(sw, c - BEAT, 0.08)
# outro: low A + high A chime on the downbeat
add(tone(f(45), 2.5, (1, .2)) * env(int(2.5 * SR), .01, .5, .5, 1.5, .8), 19.5, 0.22)
add(tone(f(81), 2.0, (1, .1)) * np.exp(-np.arange(int(2.0 * SR)) / SR * 2.5), 19.5, 0.05)
# master: gentle fade-out and soft limiter
mix[-int(1.2 * SR):] *= np.linspace(1, 0, int(1.2 * SR))[:, None]
mix = np.tanh(mix * 1.4)
mix /= np.abs(mix).max() / 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype("<i2").tobytes())
print("audio written")
