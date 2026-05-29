# Videos

| File | What it is |
|---|---|
| `../assets/enough-explainer.mp4` | 85-second narrated explainer: problem → context → solution → results |
| `../assets/enough-launch.mp4` | 22-second teaser, music only |

## Narrated explainer
* `script.md`: the script, scene by scene, with on-screen content and voiceover.
* `narrate.py`: synthesizes each line with [Kokoro-82M](https://github.com/hexgrad/kokoro) (via [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx); Piper also supported) and turns the line timings into `timeline.json`.
* `narrated.html`: every scene, drawn as a pure function of time and synced to the voice cues.
* `render_narrated.js`: renders 30 fps frames with Playwright.
* `mix_narrated.py`: synthesizes the music bed (A minor, 120 BPM) and ducks it under the voice.

```bash
python narrate.py KOKORO_DIR WORK am_michael       # voice.wav + timeline.json (KOKORO_DIR holds kokoro-v1.0.onnx, voices-v1.0.bin)
node render_narrated.js WORK                      # frames
python mix_narrated.py WORK                       # mix.wav
ffmpeg -framerate 30 -i WORK/frames/f%05d.png -i WORK/mix.wav -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest explainer.mp4
```

Voice: Kokoro-82M, voice "am_michael" (Apache-2.0), synthesized offline.

## Teaser
`video.html`, `music.py` and `render.js` build the 22-second teaser, made with the [/brag](https://github.com/latent-spaces/brag) workflow (`brag-plan.md`).

Every number on screen comes from `results/results.json` or the public trace files. The two probe sequences in the solution scene are labelled examples that illustrate the rule.
