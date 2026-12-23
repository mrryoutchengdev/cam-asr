# Training a New Cam ASR Model · ការបង្កើតម៉ូដែលថ្មី

This folder contains the complete end-to-end pipeline to train, evaluate, export, and publish a **streaming Khmer Zipformer-style transducer model** that is 100% compatible with `CamASR` (`encoder.onnx`, `decoder.onnx`, `joiner.onnx`, `tokens.txt`, `bpe.model`).

> **Hardware note:** Training a real-world `small` model from scratch requires a GPU (e.g., Google Colab T4/L4/A100 or Kaggle T4). Use the included notebook **[`CamASR_Train_Colab.ipynb`](CamASR_Train_Colab.ipynb)** for one-click GPU training. On CPU, use `--preset tiny` only to verify the pipeline end-to-end.

## Install training dependencies

```bash
pip install -e '.[train]'
```

## 1. Prepare datasets · រៀបចំទិន្នន័យ

`training/prepare_data.py` produces standardized `train.jsonl`, `dev.jsonl`, and `test.jsonl` manifests with Khmer normalization via `cam_asr.normalize_text`.

```bash
# OpenSLR-42 + Google FLEURS (km_kh)
python training/prepare_data.py \
  --out-dir data/manifests \
  --openslr42 \
  --fleurs

# Add your own CSV/TSV dataset (columns: audio_path,text)
python training/prepare_data.py \
  --out-dir data/manifests \
  --openslr42 \
  --fleurs \
  --custom my_dataset.csv --audio-root my_wavs/

# Slice long YouTube/podcast audio with SRT or VTT subtitles first:
python training/segment_audio.py \
  --audio episode.wav \
  --subtitles episode.km.vtt \
  --out-dir data/youtube_clips

python training/prepare_data.py \
  --out-dir data/manifests \
  --manifest data/youtube_clips/episode.jsonl
```

## 2. Train Khmer tokenizer

```bash
python training/train_tokenizer.py \
  --manifest data/manifests/train.jsonl \
  --out-dir data/lang_bpe \
  --vocab-size 500
```

Outputs `data/lang_bpe/tokens.txt` (with `<blk> 0`) and `data/lang_bpe/bpe.model` (if `sentencepiece` is installed; otherwise falls back to a character-level `tokens.txt`).

## 3. Train streaming transducer model

Available presets:
- `tiny`: fast CPU smoke test (`d_model=64`, 2 layers)
- `small`: production target for Khmer (`d_model=256`, 12 layers, recommended on T4/L4 GPU)
- `medium`: larger GPU model (`d_model=384`, 16 layers)

```bash
python training/train.py \
  --train-manifest data/manifests/train.jsonl \
  --dev-manifest data/manifests/dev.jsonl \
  --tokens data/lang_bpe/tokens.txt \
  --bpe-model data/lang_bpe/bpe.model \
  --preset small \
  --epochs 30 \
  --batch-size 16 \
  --spec-augment \
  --out-dir exp/cam-asr-small
```

## 4. Export to Cam ASR ONNX format

```bash
python training/export_onnx.py \
  --checkpoint exp/cam-asr-small/best.pt \
  --tokens data/lang_bpe/tokens.txt \
  --bpe-model data/lang_bpe/bpe.model \
  --out-dir models/cam-asr-small \
  --quantize-int8
```

This creates:
- `encoder.onnx` (and `encoder.int8.onnx`) with metadata `T` and `decode_chunk_len`
- `decoder.onnx` (and `decoder.int8.onnx`)
- `joiner.onnx` (and `joiner.int8.onnx`)
- `tokens.txt`, `bpe.model` (if provided), and `config.json`

## 5. Evaluate & use with Cam ASR

```bash
python training/evaluate.py \
  --model models/cam-asr-small \
  --manifest data/manifests/test.jsonl \
  --decoding-method modified_beam_search \
  --blank-penalty 1.5 \
  --out-json models/cam-asr-small/eval.json
```

Load your new model anywhere:

```python
from cam_asr import CamASR

asr = CamASR("models/cam-asr-small")
print(asr.transcribe("clip.wav").text)
```

Or publish it to Hugging Face Hub:

```bash
python training/upload_hf.py \
  --model-dir models/cam-asr-small \
  --repo-id mrryoutchengdev/cam-asr-small \
  --eval-json models/cam-asr-small/eval.json
```
