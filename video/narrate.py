"""Synthesize the voiceover line by line and derive the video timeline from it.

Usage: python narrate.py MODEL OUT_DIR [VOICE]
  MODEL is either a Kokoro model directory (holding kokoro-v1.0.onnx and voices-v1.0.bin,
  default voice "af_heart") or a Piper .onnx voice file.
Writes OUT_DIR/voice.wav (48 kHz mono) and OUT_DIR/timeline.json.
Scene boundaries are snapped up to the music's beat grid (0.5 s at 120 BPM).
"""
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np

SR = 48000
BEAT = 0.5
GAP = 0.35        # pause between lines
LEAD = 0.6        # silence at the start of each scene
TAIL = 0.8        # hold after the last line of a scene

# (scene id, [(spoken text, subtitle text)])
SCENES = [
    ("problem", [
        ("AI reasoning models think before they answer. The problem is, they don't know when to stop.",
         "AI reasoning models think before they answer. The problem: they don't know when to stop."),
        ("This model found the answer at token five hundred and eighty-six. Then it kept thinking, until token two thousand, one hundred and eighty-three.",
         "This model found the answer at token 586. Then it kept thinking, until token 2,183."),
        ("Seventy-three percent of its thinking came after it already knew.",
         "73% of its thinking came after it already knew."),
    ]),
    ("context", [
        ("We measured this across eight thousand, four hundred and eighty reasoning traces from four open models.",
         "We measured this across 8,480 reasoning traces from four open models."),
        ("Half to seventy percent of all thinking happens after the answer has settled.",
         "50–70% of all thinking happens after the answer has settled."),
        ("But stopping early is risky. In about one trace in three, the model agrees with itself on an answer it later drops.",
         "But stopping early is risky. In about 1 trace in 3, the model agrees with itself on an answer it later drops."),
    ]),
    ("solution", [
        ("Meet Enough. Every hundred and twenty-eight tokens, it asks the model for its current answer.",
         "Meet Enough. Every 128 tokens, it asks the model for its current answer."),
        ("If the answer holds steady, it stops. If the model keeps changing its mind, Enough asks for more agreement before stopping.",
         "If the answer holds steady, it stops. If the model keeps changing its mind, Enough asks for more agreement first."),
    ]),
    ("results", [
        ("On easy problems, Enough saves more than the best simple rule.",
         "On easy problems, Enough saves more than the best simple rule."),
        ("On the hardest ones, it keeps thinking, and saves less.",
         "On the hardest ones, it keeps thinking, and saves less."),
        ("Overall, it cuts eight to thirty-two percent of tokens, with accuracy within two points. The paper shows exactly where it wins, and where it doesn't.",
         "Overall: 8–32% fewer tokens, accuracy within 2 points. The paper shows exactly where it wins, and where it doesn't."),
    ]),
    ("outro", [
        ("Enough. Stop thinking once the answer has settled. Paper, code and Colab are open source.",
         "Enough. Stop thinking once the answer has settled. Paper, code and Colab are open source."),
    ]),
]


_KOKORO = None


def synth(model, text, path, voice=None):
    global _KOKORO
    if os.path.isdir(model):  # Kokoro (Apache-2.0): natural prosody
        if _KOKORO is None:
            from kokoro_onnx import Kokoro
            _KOKORO = Kokoro(os.path.join(model, "kokoro-v1.0.onnx"), os.path.join(model, "voices-v1.0.bin"))
        x, sr = _KOKORO.create(text, voice=voice or "af_heart", speed=1.0, lang="en-us")
        x = np.asarray(x, dtype=float)
    else:  # Piper
        subprocess.run([sys.executable, "-m", "piper", "-m", model, "-f", path, "--length-scale", "1.02"],
                       input=text.encode(), check=True, capture_output=True)
        with wave.open(path) as w:
            sr, n = w.getframerate(), w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype="<i2").astype(float) / 32768
    # resample to 48 kHz (linear interpolation is fine for speech at this ratio)
    t_new = np.arange(int(len(x) * SR / sr)) / SR
    y = np.interp(t_new, np.arange(len(x)) / sr, x)
    # trim leading/trailing silence
    idx = np.flatnonzero(np.abs(y) > 0.01)
    return y[max(0, idx[0] - 480): idx[-1] + 2400] if len(idx) else y


def main():
    model, out = sys.argv[1], sys.argv[2]
    voice = sys.argv[3] if len(sys.argv) > 3 else None
    pieces, scenes, subs = [], [], []
    t = 0.0
    for sid, lines in SCENES:
        start = t
        t += LEAD
        cues = []
        for k, (spoken, shown) in enumerate(lines):
            y = synth(model, spoken, f"{out}/line-{sid}-{k}.wav", voice)
            cues.append(round(t, 3))
            pieces.append((t, y))
            subs.append({"t0": round(t, 3), "t1": round(t + len(y) / SR, 3), "text": shown})
            t += len(y) / SR + GAP
        t += TAIL - GAP
        end = math.ceil(t / BEAT) * BEAT
        scenes.append({"id": sid, "start": start, "end": end, "cues": cues})
        t = end
    total = t + 0.5
    voice = np.zeros(int(total * SR))
    for t0, y in pieces:
        i = int(t0 * SR)
        voice[i:i + len(y)] += y
    voice /= max(1e-9, np.abs(voice).max()) / 0.9
    with wave.open(f"{out}/voice.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((voice * 32767).astype("<i2").tobytes())
    json.dump({"duration": total, "scenes": scenes, "subs": subs}, open(f"{out}/timeline.json", "w"), indent=1)
    print(f"voice: {total:.1f} s, scenes: " + ", ".join(f"{s['id']} {s['start']:.1f}-{s['end']:.1f}" for s in scenes))


if __name__ == "__main__":
    main()
