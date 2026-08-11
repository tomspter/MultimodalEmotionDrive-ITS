# EmotionDrive-ITS

[English](README.md) | **简体中文**

EmotionDrive-ITS 是一个面向研究的多模态驾驶辅助实验项目。项目将 BDD100K
驾驶场景图像与 CREMA-D 语音情感样本组成合成图像—音频对，先训练 ViT
场景感知模型，再通过 Co-Attention 将视觉、音频特征注入 Qwen3-8B，生成结构化的
驾驶提示。

## 项目结构

```text
dataset_handle/
  convert_bdd100k_labels.py          官方 BDD100K 标签转逐图片 JSON
  extract_photo_features.py          提取驾驶场景启发式特征
  prepare_audio_and_merge_dataset.py 划分 CREMA-D 并合并图像/音频元数据
  generate_target_text.py            使用 Qwen3/vLLM 生成监督 target
  clean_target_json.py               清理并压缩 target JSON
mllm_vit/                             ViT 多任务分类训练与评估
mllm_mix_co/                          Qwen3 + Wav2Vec2 + Co-Attention 训练、推理与评估
requirements.txt                      Python 依赖
```

## 1. 环境安装

推荐环境：Python 3.10–3.12、Linux、CUDA GPU。ViT 可在 CPU 上调试，Qwen3-8B
训练和 vLLM target 生成建议使用 CUDA GPU。

```bash
git clone https://github.com/tomspter/MultimodalEmotionDrive-ITS.git
cd MultimodalEmotionDrive-ITS

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如需特定 CUDA 版本，请先按 PyTorch 官方安装方式安装匹配的 `torch`、
`torchvision` 和 `torchaudio`，再安装其余依赖。Qwen3 需要
`transformers>=4.51`。

## 2. 准备数据

请分别从 BDD100K 和 CREMA-D 官方渠道下载数据，并遵守各自许可。

建议目录：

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

### 2.1 转换 BDD100K 标签

官方检测标签是 frame 列表，本项目的数据加载器使用逐图片 JSON。执行：

```bash
python -m dataset_handle.convert_bdd100k_labels \
  --input-json ./data/bdd100k/labels/det_20/det_train.json \
  --output-dir ./data/bdd100k/labels_per_image/train

python -m dataset_handle.convert_bdd100k_labels \
  --input-json ./data/bdd100k/labels/det_20/det_val.json \
  --output-dir ./data/bdd100k/labels_per_image/val
```

转换后目录应为：

```text
data/bdd100k/
├── images/100k/{train,val}/
└── labels_per_image/{train,val}/
```

### 2.2 提取图像侧特征

```bash
mkdir -p work_data

python -m dataset_handle.extract_photo_features \
  --root-dir ./data/bdd100k \
  --splits train val \
  --output-dir ./work_data
```

输出：`train_photo.csv`、`val_photo.csv`。

### 2.3 划分音频并整合数据集

CREMA-D 会按说话人划分，避免同一说话人跨训练/验证集。图像与音频在各自 split
内随机配对，因此这是合成多模态数据集。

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

输出包括 `train_total.csv` 和 `val_total.csv`。默认训练音频增强生成 4 份配置，
`--train-audio-repeats 1` 不再额外复制这些记录。

### 2.4 生成并清理监督 target

此步骤需要 Linux、CUDA 和 vLLM。默认使用 `Qwen/Qwen3-8B`，生成结果由固定随机
种子控制。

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

清理步骤默认要求每条 `target` 都是有效 JSON；发现无效记录时会以非零状态退出，且不写出
对应训练文件，避免把错误模板混入监督数据。`--allow-invalid-json` 仅用于人工排查，不建议
用于生成训练集。

最终训练文件：

```text
work_data/train_total_target_v2_json.csv
work_data/val_total_target_v2_json.csv
```

## 3. 训练 ViT

ViT 同时完成场景、天气、时段分类和道路物体类别存在性预测。后者是多标签分类，
不是边界框目标检测。

```bash
python -m mllm_vit.train_bdd100k_vit \
  --config ./mllm_vit/bdd100k_vit.yaml \
  --train-images-dir ./data/bdd100k/images/100k/train \
  --train-labels-dir ./data/bdd100k/labels_per_image/train \
  --val-images-dir ./data/bdd100k/images/100k/val \
  --val-labels-dir ./data/bdd100k/labels_per_image/val \
  --output-dir ./outputs/mllm_vit
```

主要输出：

```text
outputs/mllm_vit/checkpoints/latest.pth
outputs/mllm_vit/checkpoints/best.pth
```

## 4. 验证与单图推理 ViT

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

## 5. 训练 mix_co

`mix_co` 使用冻结的 ViT 和 Wav2Vec2 编码器、Co-Attention 融合层以及 Qwen3
LoRA。默认只保存可训练参数，避免生成包含完整 8B 基座权重的超大检查点。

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

W&B 默认关闭。如需启用，将 YAML 中 `logging.use_wandb` 设为 `true`，并通过环境
变量提供凭据：

```bash
export WANDB_API_KEY="your-new-key"
```

## 6. mix_co 推理与评估

单样本推理：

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

批量推理读取 CSV；CSV 可以直接包含 `image_path`、`audio_path`，也可以包含
`photo_filename`、`filename` 并通过目录参数补全：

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

评估生成结果：

```bash
python -m mllm_mix_co.eval \
  --csv_file ./outputs/mix_co_validation_predictions.csv \
  --output_dir ./outputs/mix_co_evaluation \
  --bert_batch_size 32
```

首次运行 BERTScore 会下载评估模型。快速检查流程时可增加 `--skip_bert_score`。
