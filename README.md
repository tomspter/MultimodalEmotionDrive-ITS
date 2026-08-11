# EmotionDrive-ITS

**English** | [简体中文](README_zh-CN.md)

EmotionDrive-ITS is a research-oriented multimodal driving-assistance project.
It builds synthetic image-audio pairs from BDD100K driving-scene images and
CREMA-D speech-emotion samples. A ViT model is trained for scene perception,
then Co-Attention injects visual and audio features into Qwen3-8B to generate
structured driving suggestions.

## Project structure

```text
dataset_handle/
  convert_bdd100k_labels.py          Convert official BDD100K labels to per-image JSON
  extract_photo_features.py          Extract heuristic driving-scene features
  prepare_audio_and_merge_dataset.py Split CREMA-D and merge image/audio metadata
  generate_target_text.py            Generate supervision targets with Qwen3/vLLM
  clean_target_json.py               Clean and compact target JSON
mllm_vit/                             ViT multitask training and evaluation
mllm_mix_co/                          Qwen3 + Wav2Vec2 + Co-Attention training and evaluation
requirements.txt                      Python dependencies
```

## 1. Installation

Recommended environment: Python 3.10–3.12, Linux, and a CUDA-capable GPU. ViT
can be tested on CPU, while Qwen3-8B training and vLLM target generation are
recommended on CUDA GPUs.

```bash
git clone https://github.com/tomspter/MultimodalEmotionDrive-ITS.git
cd MultimodalEmotionDrive-ITS

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you require a specific CUDA version, install matching builds of `torch`,
`torchvision`, and `torchaudio` according to the PyTorch instructions before
installing the remaining dependencies. Qwen3 requires
`transformers>=4.51`.

## 2. Data preparation

Download BDD100K and CREMA-D from their official sources and comply with their
respective licenses.

Recommended directory layout:

```text
data/
├── bdd100k/
│   ├── images/100k/
│   │   ├── train/
│   │   └── val/
│   └── labels/det_20/
│       ├── det_train.json
│       └── det_val.json
└── CREMA-D/
    └── AudioWAV/
```

### 2.1 Convert BDD100K labels

Official detection annotations are distributed as a list of frames, while this
project's data loaders consume one JSON file per image. Convert both splits:

```bash
python -m dataset_handle.convert_bdd100k_labels \
  --input-json ./data/bdd100k/labels/det_20/det_train.json \
  --output-dir ./data/bdd100k/labels_per_image/train

python -m dataset_handle.convert_bdd100k_labels \
  --input-json ./data/bdd100k/labels/det_20/det_val.json \
  --output-dir ./data/bdd100k/labels_per_image/val
```

The converted layout should be:

```text
data/bdd100k/
├── images/100k/{train,val}/
└── labels_per_image/{train,val}/
```

### 2.2 Extract image-side features

```bash
mkdir -p work_data

python -m dataset_handle.extract_photo_features \
  --root-dir ./data/bdd100k \
  --splits train val \
  --output-dir ./work_data
```

This produces `train_photo.csv` and `val_photo.csv`.

### 2.3 Split audio and integrate the dataset

CREMA-D is split by speaker so that the same speaker cannot occur in both the
training and validation sets. Images and audio are randomly paired within each
split, so the resulting multimodal dataset is synthetic.

```bash
python -m dataset_handle.prepare_audio_and_merge_dataset \
  --mode all \
  --source-dir ./data/CREMA-D/AudioWAV \
  --data-dir ./work_data \
  --output-dir ./work_data \
  --splits train val \
  --seed 42 \
  --train-audio-repeats 1
```

The outputs include `train_total.csv` and `val_total.csv`. By default, the
audio preparation step creates four training augmentation configurations.
`--train-audio-repeats 1` prevents those records from being duplicated again
during the merge.

### 2.4 Generate and clean supervision targets

This step requires Linux, CUDA, and vLLM. It uses `Qwen/Qwen3-8B` by default
and applies a fixed random seed.

```bash
python -m dataset_handle.generate_target_text \
  --data-dir ./work_data \
  --splits train val \
  --tensor-parallel-size 2 \
  --seed 42

python -m dataset_handle.clean_target_json \
  --data-dir ./work_data \
  --splits train val
```

The cleaning step requires every `target` to be valid JSON. If an invalid
record is found, it exits with a non-zero status and does not write the
corresponding training file, preventing malformed targets from entering the
training data. `--allow-invalid-json` is intended only for manual inspection
and is not recommended when building training sets.

Final training files:

```text
work_data/train_total_target_v2_json.csv
work_data/val_total_target_v2_json.csv
```

## 3. Train the ViT model

The ViT jointly predicts scene, weather, time of day, and the presence of road
object categories. Object prediction is multilabel classification, not
bounding-box detection.

```bash
python -m mllm_vit.train_bdd100k_vit \
  --config ./mllm_vit/bdd100k_vit.yaml \
  --train-images-dir ./data/bdd100k/images/100k/train \
  --train-labels-dir ./data/bdd100k/labels_per_image/train \
  --val-images-dir ./data/bdd100k/images/100k/val \
  --val-labels-dir ./data/bdd100k/labels_per_image/val \
  --output-dir ./outputs/mllm_vit
```

Main outputs:

```text
outputs/mllm_vit/checkpoints/latest.pth
outputs/mllm_vit/checkpoints/best.pth
```

## 4. Validate the ViT model and run single-image inference

```bash
python -m mllm_vit.evaluate_bdd100k \
  --config ./mllm_vit/bdd100k_vit.yaml \
  --model_path ./outputs/mllm_vit/checkpoints/best.pth \
  --mode evaluate \
  --dataset_path ./data/bdd100k/images/100k/val \
  --labels_dir ./data/bdd100k/labels_per_image/val \
  --output_dir ./outputs/mllm_vit/evaluation
```

```bash
python -m mllm_vit.evaluate_bdd100k \
  --config ./mllm_vit/bdd100k_vit.yaml \
  --model_path ./outputs/mllm_vit/checkpoints/best.pth \
  --mode inference \
  --image_path ./data/bdd100k/images/100k/val/example.jpg \
  --save_vis ./outputs/mllm_vit/example_prediction.jpg
```

## 5. Train mix_co

`mix_co` combines frozen ViT and Wav2Vec2 encoders, a Co-Attention fusion
module, and Qwen3 LoRA. By default, it saves only trainable parameters to avoid
creating checkpoints that contain the full 8B base model.

```bash
CUDA_VISIBLE_DEVICES=0 python -m mllm_mix_co.train_multimodal_qwen_co \
  --config ./mllm_mix_co/multimodal_qwen_co_config.yaml \
  --single-gpu \
  --vit-model-path ./outputs/mllm_vit/checkpoints/best.pth \
  --train-csv-file ./work_data/train_total_target_v2_json.csv \
  --train-image-dir ./data/bdd100k/images/100k/train \
  --train-audio-dir ./data/CREMA-D/AudioWAV \
  --val-csv-file ./work_data/val_total_target_v2_json.csv \
  --val-image-dir ./data/bdd100k/images/100k/val \
  --val-audio-dir ./data/CREMA-D/AudioWAV \
  --output_dir ./outputs/multimodal_qwen_co_attention
```

Weights & Biases logging is disabled by default. To enable it, set
`logging.use_wandb` to `true` in the YAML configuration and provide the
credential through the environment:

```bash
export WANDB_API_KEY="your-new-key"
```

## 6. mix_co inference and evaluation

Single-sample inference:

```bash
CUDA_VISIBLE_DEVICES=0 python -m mllm_mix_co.inference_multimodal_qwen_co \
  --config_path ./mllm_mix_co/multimodal_qwen_co_config.yaml \
  --model_path ./outputs/multimodal_qwen_co_attention/best_model.pth \
  --mode single \
  --image_path ./data/bdd100k/images/100k/val/example.jpg \
  --audio_path ./data/CREMA-D/AudioWAV/example.wav \
  --use_json_template \
  --template_keys tip driver_emotion emotion_reflected safety_risk_mentioned risk_factors tone_style
```

Batch inference reads a CSV file. The CSV may contain `image_path` and
`audio_path` directly, or it may contain `photo_filename` and `filename`,
which are resolved using the supplied directories:

```bash
CUDA_VISIBLE_DEVICES=0 python -m mllm_mix_co.inference_multimodal_qwen_co \
  --config_path ./mllm_mix_co/multimodal_qwen_co_config.yaml \
  --model_path ./outputs/multimodal_qwen_co_attention/best_model.pth \
  --mode batch \
  --input_file ./work_data/val_total_target_v2_json.csv \
  --output_file ./outputs/mix_co_validation_predictions.csv \
  --test_image_dir ./data/bdd100k/images/100k/val \
  --test_audio_dir ./data/CREMA-D/AudioWAV \
  --use_json_template \
  --template_keys tip driver_emotion emotion_reflected safety_risk_mentioned risk_factors tone_style
```

Evaluate the generated responses:

```bash
python -m mllm_mix_co.eval \
  --csv_file ./outputs/mix_co_validation_predictions.csv \
  --output_dir ./outputs/mix_co_evaluation \
  --bert_batch_size 32
```

BERTScore downloads its evaluation model on first use. Add
`--skip_bert_score` for a faster pipeline check.
