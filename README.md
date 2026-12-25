# Cam ASR

**Real-time Khmer speech recognition that runs on your own machine (CPU, offline-ready).**
**កម្មវិធីបំប្លែងសំឡេងខ្មែរទៅជាអត្ថបទដោយផ្ទាល់ (Real-time) ដំណើរការលើ CPU និងអាចប្រើ Offline បាន។**

Cam ASR provides a clean Python library, CLI (`cam-asr`), and bilingual (Khmer/English) browser UI for streaming Khmer speech-to-text. By default it uses the community model [`mrrtmob/kiri-asr-small`](https://huggingface.co/mrrtmob/kiri-asr-small) from Hugging Face, adapted from [`mrrtmob/kiri-asr`](https://github.com/mrrtmob/kiri-asr) under Apache-2.0.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/cam-asr/blob/main/notebooks/CamASR_Demo_Colab.ipynb) *(Try Speech → Text on phone or desktop)*  
[![Voice Cloning in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/cam-asr/blob/main/notebooks/CamASR_VoiceClone_Colab.ipynb) *(Text → Your Voice using VoxPocket-TTS-Khmer + CamASR)*  
[![API Server in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/cam-asr/blob/main/server.ipynb) *(FastAPI Server for KhmerVoice Studio APK: VoxCPM + Cam ASR/SRT)*

```python
from cam_asr import CamASR

asr = CamASR()
print(asr.transcribe("hello.wav").text)
```

## Features · មុខងារពិសេសៗ

- **Live / streaming transcripts:** text updates as speech arrives (files, arrays, microphone, or WebSocket).
- **CPU only & offline-ready:** no GPU or cloud API required; model weights download once and cache locally.
- **Word timestamps & Khmer word splitting:** built-in Khmer word segmenter (`cam_asr.split_words`).
- **Endpointing & hotwords:** pause-based segment splitting plus hotword biasing with `modified_beam_search`.
- **Batteries included:** Python package, `cam-asr` CLI, and local web UI (`cam-asr ui`).
- **Open source:** Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

## Install · ការដំឡើង

Requires Python 3.9 or newer.

```bash
pip install .
```

To include the local web UI (`fastapi` + `uvicorn`):

```bash
pip install '.[ui]'
```

For development and tests:

```bash
pip install -e '.[dev,ui]'
```

## Quick start

### Transcribe a file

```python
from cam_asr import CamASR

asr = CamASR()                          # downloads mrrtmob/kiri-asr-small once, then caches it

result = asr.transcribe("meeting.wav")  # wav, flac, ogg or mp3, any sample rate
print(result.text)
print(f"{result.duration:.1f} s of audio, {result.rtf:.2f}x real time")
```

### Stream a file or live audio

```python
for partial in asr.stream_file("meeting.wav"):
    print(partial)

# Or feed raw audio chunks (float32 in [-1, 1] or int16 PCM):
stream = asr.create_stream()
for chunk in audio_chunks:
    print(stream.feed(chunk, sample_rate=16000))
final_text = stream.finish()
```

### Word timestamps & long recordings

```python
asr = CamASR(endpointing=True)
result = asr.transcribe("lecture.mp3")

for seg in result.segments:
    print(f"[{seg.start:6.1f} - {seg.end:6.1f}]  {seg.text}")

for w in result.words:
    print(f"{w.start:6.2f} {w.end:6.2f}  {w.text}")
```

### Better accuracy & hotwords

```python
asr = CamASR(
    decoding_method="modified_beam_search",
    blank_penalty=1.5,
    hotwords=["ភ្នំពេញ", "CamTube", "សៀមរាប"],
)
```

## Command line · CLI

```bash
cam-asr --version
cam-asr transcribe clip.wav
cam-asr transcribe --live clip.wav
cam-asr transcribe --json --segments --words lecture.mp3
cam-asr transcribe --decoding-method modified_beam_search --blank-penalty 1.5 clip.wav
```

| Flag | Description |
|---|---|
| `--live` | print the transcript as it grows |
| `--segments` | split at pauses, one line per segment |
| `--words` | one line per word with start/end time (with `--json`: includes `words`) |
| `--json` | output one JSON object per file |
| `--precision` | `fp32` (default) or `int8` |
| `--threads N` | CPU threads to use |
| `--model DIR` | load a local model folder instead of downloading |
| `--hub user/repo` | download the model from another Hugging Face repo |

## Web UI

```bash
cam-asr ui
```

Opens `http://localhost:8790` with:
- **Upload a file** (drag & drop wav, mp3, m4a, flac, ogg)
- **Realtime microphone** streaming over WebSocket with a live audio level meter
- Decoding method selector (`modified_beam_search` / `greedy_search`) and hotwords box

Use `--port`, `--host 0.0.0.0`, or `--no-browser` as needed.

## Model configuration

By default, Cam ASR downloads [`mrrtmob/kiri-asr-small`](https://huggingface.co/mrrtmob/kiri-asr-small) from Hugging Face. You can override it with:

- `CamASR("path/to/model")` — local directory with `encoder.onnx`, `decoder.onnx`, `joiner.onnx`, `tokens.txt` (and optional `bpe.model`)
- `CamASR("user/repo")` — another Hugging Face Hub repository
- `CAM_ASR_REPO` environment variable

## Architecture

![Figure 1. Architecture of Cam ASR: log-mel features, a streaming Zipformer encoder of six stacks, a stateless decoder, a joiner and a search step that feeds each token back](docs/architecture.svg)

Core modules inside `src/cam_asr/`:

| File | Job |
|---|---|
| `recognizer.py` | public `CamASR`, `Stream`, `Result`, `Segment` API |
| `model/resample.py` | resamples any input sample rate to 16 kHz |
| `model/features.py` | computes 80-band log-mel features |
| `model/engine.py` | runs the streaming Zipformer ONNX transducer |
| `model/hotwords.py` | tokenizes hotwords and runs context-graph biasing |
| `khmer_words.py` | built-in Khmer word splitter (`split_words`) |
| `words.py` | token-to-word timestamp alignment |
| `cli.py` | `cam-asr` command-line tool |
| `ui.py` / `ui.html` | FastAPI + WebSocket local web interface |

## Tests

```bash
pytest
```

To also run end-to-end model tests:

```bash
CAM_ASR_MODEL=path/to/model CAM_ASR_WAV=clip.wav pytest
```

## Train your own model · បង្កើតម៉ូដែលថ្មី

See [`training/README.md`](training/README.md) for the full streaming Zipformer transducer training, ONNX export, evaluation, and Hugging Face upload pipeline, or open [`training/CamASR_Train_Colab.ipynb`](training/CamASR_Train_Colab.ipynb) on Google Colab / Kaggle GPU.

## Credits & License

- License: **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Adapted from [mrrtmob/kiri-asr](https://github.com/mrrtmob/kiri-asr).
- Default model: [mrrtmob/kiri-asr-small](https://huggingface.co/mrrtmob/kiri-asr-small) on Hugging Face (governed by its model card terms).
- Maintained by [mrryoutchengdev](https://github.com/mrryoutchengdev).
