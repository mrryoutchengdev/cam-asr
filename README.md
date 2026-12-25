# Cam ASR

**Automatic Speech Recognition (ASR) — ការស្គាល់សំឡេងដោយស្វ័យប្រវត្តិ / Speech-to-Text (STT)**  
**កម្មវិធីបំប្លែងសំឡេងខ្មែរទៅជាអត្ថបទដោយផ្ទាល់ (Real-time) ដំណើរការលើ CPU និងអាចប្រើ Offline បាន។**  
**Real-time Khmer speech recognition that runs on your own machine (CPU, offline-ready).**

Cam ASR ផ្តល់ជូននូវ Python library, CLI (`cam-asr`), និង Web UI ២ ភាសា (ខ្មែរ/English) សម្រាប់ការស្គាល់សំឡេងដោយស្វ័យប្រវត្តិ (ASR / Speech-to-Text - STT)។ តាមលំនាំដើម វាប្រើម៉ូដែល [`mrrtmob/kiri-asr-small`](https://huggingface.co/mrrtmob/kiri-asr-small) ពី Hugging Face ដែលកែសម្រួលពី [`mrrtmob/kiri-asr`](https://github.com/mrrtmob/kiri-asr) ក្រោមអាជ្ញាប័ណ្ណ Apache-2.0។

Cam ASR provides a clean Python library, CLI (`cam-asr`), and bilingual (Khmer/English) browser UI for streaming Khmer Automatic Speech Recognition (ASR / Speech-to-Text - STT). By default it uses the community model [`mrrtmob/kiri-asr-small`](https://huggingface.co/mrrtmob/kiri-asr-small) from Hugging Face, adapted from [`mrrtmob/kiri-asr`](https://github.com/mrrtmob/kiri-asr) under Apache-2.0.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/cam-asr/blob/main/notebooks/CamASR_Demo_Colab.ipynb) *(សាកល្បងសំឡេង → អត្ថបទ លើទូរសព្ទ ឬកុំព្យូទ័រ · Try Speech → Text on phone or desktop)*

```python
from cam_asr import CamASR

asr = CamASR()
print(asr.transcribe("hello.wav").text)
```

## មុខងារពិសេសៗ · Features

- **បំប្លែងផ្ទាល់ (Live / Streaming):** អត្ថបទលោតឡើងភ្លាមៗពេលសំឡេងចូល (ឯកសារ, arrays, មីក្រូហ្វូន ឬ WebSocket)។  
  *Text updates as speech arrives (files, arrays, microphone, or WebSocket).*
- **ប្រើលើ CPU និង Offline:** មិនបាច់មាន GPU ឬ Cloud API ទេ — ទាញយកម៉ូដែលតែម្តង ហើយរក្សាទុកក្នុងម៉ាស៊ីន។  
  *No GPU or cloud API required; model weights download once and cache locally.*
- **ម៉ោងតាមពាក្យ & កាត់ពាក្យខ្មែរ (Word Timestamps):** មានឧបករណ៍កាត់ពាក្យខ្មែរស្រាប់ (`cam_asr.split_words`)។  
  *Built-in Khmer word segmenter (`cam_asr.split_words`) with word-level start/end times.*
- **កាត់ប្រយោគ & Hotwords:** កាត់ប្រយោគពេលឈប់និយាយ (Endpointing) និងបន្ថែមពាក្យចាំបាច់ (`modified_beam_search`)។  
  *Pause-based segment splitting plus hotword biasing with `modified_beam_search`.*
- **ឧបករណ៍គ្រប់ជ្រុងជ្រោយ:** Python package, `cam-asr` CLI, និង Web UI (`cam-asr ui`)។  
  *Python package, `cam-asr` CLI, and local bilingual web UI (`cam-asr ui`).*
- **Open source:** អាជ្ញាប័ណ្ណ Apache License 2.0 (មើល [LICENSE](LICENSE) និង [NOTICE](NOTICE))។

## ការដំឡើង · Install

ត្រូវការ Python 3.9 ឬថ្មីជាងនេះ · Requires Python 3.9 or newer.

```bash
pip install .
```

ដំឡើងបន្ថែមសម្រាប់ Web UI (`fastapi` + `uvicorn`) · To include the local web UI:

```bash
pip install '.[ui]'
```

សម្រាប់ការអភិវឌ្ឍ និងតេស្ត · For development and tests:

```bash
pip install -e '.[dev,ui]'
```

## ចាប់ផ្តើមរហ័ស · Quick start

### បំប្លែងឯកសារសំឡេង · Transcribe a file

```python
from cam_asr import CamASR

asr = CamASR()                          # downloads mrrtmob/kiri-asr-small once, then caches it

result = asr.transcribe("meeting.wav")  # wav, flac, ogg or mp3, any sample rate
print(result.text)
print(f"{result.duration:.1f} s of audio, {result.rtf:.2f}x real time")
```

### បំប្លែងផ្ទាល់ (Streaming) · Stream a file or live audio

```python
for partial in asr.stream_file("meeting.wav"):
    print(partial)

# Or feed raw audio chunks (float32 in [-1, 1] or int16 PCM):
stream = asr.create_stream()
for chunk in audio_chunks:
    print(stream.feed(chunk, sample_rate=16000))
final_text = stream.finish()
```

### ម៉ោងតាមពាក្យ & សំឡេងវែង · Word timestamps & long recordings

```python
asr = CamASR(endpointing=True)
result = asr.transcribe("lecture.mp3")

for seg in result.segments:
    print(f"[{seg.start:6.1f} - {seg.end:6.1f}]  {seg.text}")

for w in result.words:
    print(f"{w.start:6.2f} {w.end:6.2f}  {w.text}")
```

### បង្កើនភាពត្រឹមត្រូវ & Hotwords · Better accuracy & hotwords

```python
asr = CamASR(
    decoding_method="modified_beam_search",
    blank_penalty=1.5,
    hotwords=["ភ្នំពេញ", "CamTube", "សៀមរាប"],
)
```

## ពាក្យបញ្ជា CLI · Command line

```bash
cam-asr --version
cam-asr transcribe clip.wav
cam-asr transcribe --live clip.wav
cam-asr transcribe --json --segments --words lecture.mp3
cam-asr transcribe --decoding-method modified_beam_search --blank-penalty 1.5 clip.wav
```

| Flag | ការពិពណ៌នា · Description |
|---|---|
| `--live` | បង្ហាញអត្ថបទលោតឡើងបន្តិចម្តងៗ · print the transcript as it grows |
| `--segments` | កាត់ប្រយោគពេលឈប់និយាយ · split at pauses, one line per segment |
| `--words` | បង្ហាញម៉ោងតាមពាក្យនីមួយៗ · one line per word with start/end time |
| `--json` | បញ្ចេញលទ្ធផលជា JSON · output one JSON object per file |
| `--precision` | `fp32` (លំនាំដើម · default) ឬ `int8` |
| `--threads N` | ចំនួន CPU threads · CPU threads to use |
| `--model DIR` | ប្រើម៉ូដែលក្នុងម៉ាស៊ីន · load a local model folder instead of downloading |
| `--hub user/repo` | ទាញយកម៉ូដែលពី Hugging Face repo ផ្សេង · download from another HF repo |

## Web UI

```bash
cam-asr ui
```

បើក `http://localhost:8790` ដែលមាន · Opens `http://localhost:8790` with:
- **Upload ឯកសារ** (ទាញដាក់ wav, mp3, m4a, flac, ogg) · *drag & drop audio files*
- **មីក្រូហ្វូនផ្ទាល់ (Realtime)** តាម WebSocket ជាមួយរង្វាស់កម្រិតសំឡេង · *streaming over WebSocket with live audio meter*
- ជ្រើសរើស `modified_beam_search` / `greedy_search` និងប្រអប់ `hotwords` · *decoding selector & hotwords box*

អាចប្រើ `--port`, `--host 0.0.0.0`, ឬ `--no-browser` តាមតម្រូវការ · *Use flags as needed.*

## ការកំណត់ម៉ូដែល · Model configuration

តាមលំនាំដើម Cam ASR ទាញយក [`mrrtmob/kiri-asr-small`](https://huggingface.co/mrrtmob/kiri-asr-small) ពី Hugging Face។ អាចប្តូរបានដោយ៖  
*By default, Cam ASR downloads [`mrrtmob/kiri-asr-small`](https://huggingface.co/mrrtmob/kiri-asr-small). Override it with:*

- `CamASR("path/to/model")` — folder ក្នុងម៉ាស៊ីនដែលមាន `encoder.onnx`, `decoder.onnx`, `joiner.onnx`, `tokens.txt` (និង `bpe.model`)
- `CamASR("user/repo")` — Hugging Face Hub repository ផ្សេង
- អថេរបរិស្ថាន `CAM_ASR_REPO` · *environment variable*

## រចនាសម្ព័ន្ធ · Architecture

![Figure 1. Architecture of Cam ASR: log-mel features, a streaming Zipformer encoder of six stacks, a stateless decoder, a joiner and a search step that feeds each token back](docs/architecture.svg)

Modules សំខាន់ៗក្នុង `src/cam_asr/` · Core modules inside `src/cam_asr/`:

| ឯកសារ · File | តួនាទី · Job |
|---|---|
| `recognizer.py` | Public API: `CamASR`, `Stream`, `Result`, `Segment` |
| `model/resample.py` | បំប្លែង sample rate ណាមួយទៅ 16 kHz · *resample audio to 16 kHz* |
| `model/features.py` | គណនា 80-band log-mel features · *compute log-mel features* |
| `model/engine.py` | ដំណើរការ Zipformer ONNX transducer · *run streaming ONNX engine* |
| `model/hotwords.py` | Tokenize hotwords & context-graph biasing |
| `khmer_words.py` | ឧបករណ៍កាត់ពាក្យខ្មែរ (`split_words`) · *Khmer word splitter* |
| `words.py` | តម្រឹមម៉ោង token → ពាក្យ · *word timestamp alignment* |
| `cli.py` | ឧបករណ៍បញ្ជា `cam-asr` · *command-line tool* |
| `ui.py` / `ui.html` | FastAPI + WebSocket Web UI ២ ភាសា · *local bilingual web UI* |

## ការធ្វើតេស្ត · Tests

```bash
pytest
```

ដើម្បីតេស្តផ្ទាល់ជាមួយម៉ូដែល (End-to-end) · To also run end-to-end model tests:

```bash
CAM_ASR_MODEL=path/to/model CAM_ASR_WAV=clip.wav pytest
```

## បង្កើតម៉ូដែលថ្មី · Train your own model

មើល [`training/README.md`](training/README.md) សម្រាប់ដំណាក់កាលបណ្តុះបណ្តាល Zipformer transducer, បំប្លែង ONNX, វាយតម្លៃ និង upload ទៅ Hugging Face ឬបើក [`training/CamASR_Train_Colab.ipynb`](training/CamASR_Train_Colab.ipynb) លើ Google Colab / Kaggle GPU។

*See [`training/README.md`](training/README.md) for the full streaming Zipformer transducer training, ONNX export, evaluation, and Hugging Face upload pipeline, or open [`training/CamASR_Train_Colab.ipynb`](training/CamASR_Train_Colab.ipynb) on Google Colab / Kaggle GPU.*

## ប្រភព & អាជ្ញាប័ណ្ណ · Credits & License

- អាជ្ញាប័ណ្ណ / License: **Apache License 2.0** — មើល [LICENSE](LICENSE) និង [NOTICE](NOTICE)។
- កែសម្រួលពី / Adapted from: [mrrtmob/kiri-asr](https://github.com/mrrtmob/kiri-asr)។
- ម៉ូដែលលំនាំដើម / Default model: [mrrtmob/kiri-asr-small](https://huggingface.co/mrrtmob/kiri-asr-small) លើ Hugging Face (អនុលោមតាមលក្ខខណ្ឌ model card)។
- ថែទាំដោយ / Maintained by: [mrryoutchengdev](https://github.com/mrryoutchengdev)។
