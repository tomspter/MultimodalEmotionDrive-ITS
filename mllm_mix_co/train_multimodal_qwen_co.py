"""
多模态Qwen Co-Attention端到端训练脚本
整合 ViT、Wav2Vec2 特征提取和 Qwen3-8B-Chat 的联合训练
使用 Co-Attention 融合层进行多模态融合，支持 Instruct-Tuning
export HF_HUB_ENABLE_HF_TRANSFER=1
CUDA_VISIBLE_DEVICES=1 python -m mllm_mix_co.train_multimodal_qwen_co --config ./mllm_mix_co/multimodal_qwen_co_config.yaml
"""

import argparse
import logging
import os
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import wandb
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
)

from mllm_mix_co.multimodal_dataset_instruct import (
    MultiModalInstructDataset,
    MultiModalInstructCollator,
)
from mllm_mix_co.multimodal_qwen_co import MultiModalQwenCoAttention

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class MultiModalCoAttentionTrainer:
    """多模态Co-Attention训练器"""

    def __init__(
        self, config: Dict[str, Any], local_rank: int = 0, world_size: int = 1
    ):
        self.config = config
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        self.is_main_process = local_rank == 0
        self.use_wandb = (
            bool(config.get("logging", {}).get("use_wandb", False))
            and self.is_main_process
        )

        # 设置随机种子
        self._set_seed(config["training"]["seed"] + local_rank)

        # 只在主进程初始化wandb
        if self.use_wandb:
            self._init_wandb()

        # 初始化模型
        self.model = self._build_model()

        # 初始化数据集
        self.train_loader, self.val_loader = self._build_dataloaders()

        # 初始化优化器和调度器
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        # 训练状态
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")

        # 检查点管理
        self.max_checkpoints = config["training"].get("max_checkpoints", 3)
        self.saved_checkpoints = []

        # 创建输出目录
        self.output_dir = Path(config["training"]["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 初始化现有检查点列表
        self._initialize_existing_checkpoints()

    def _initialize_existing_checkpoints(self):
        """扫描输出目录，初始化现有检查点列表"""
        if not self.output_dir.exists():
            return

        # 查找现有的检查点文件（排除特殊检查点）
        checkpoint_files = []
        for file_path in self.output_dir.glob("*.pth"):
            filename = file_path.stem
            if filename not in ["best_model", "latest", "latest_v1", "latest_v2"]:
                checkpoint_files.append(file_path)

        # 按修改时间排序，最新的在后面
        checkpoint_files.sort(key=lambda x: x.stat().st_mtime)

        # 只保留最新的几个，其余的删除
        if len(checkpoint_files) > self.max_checkpoints:
            files_to_delete = checkpoint_files[: -self.max_checkpoints]
            checkpoint_files = checkpoint_files[-self.max_checkpoints :]

            # 删除多余的旧检查点
            for old_file in files_to_delete:
                try:
                    old_file.unlink()
                    logger.info(
                        f"Deleted old checkpoint during initialization: {old_file}"
                    )
                except Exception as e:
                    logger.warning(f"Failed to delete old checkpoint {old_file}: {e}")

        # 添加到跟踪列表
        self.saved_checkpoints = checkpoint_files
        logger.info(
            f"Initialized with {len(self.saved_checkpoints)} existing checkpoints"
        )

    def _set_seed(self, seed: int):
        """设置随机种子"""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

    def _init_wandb(self):
        """初始化wandb"""
        # 凭据由 WANDB_API_KEY 环境变量或本机已登录会话提供，禁止写入源码。
        wandb.login()

        logging_config = self.config.get("logging", {})
        # 初始化wandb run
        wandb.init(
            project=logging_config.get("wandb_project", "multimodal-qwen"),
            name=logging_config.get("wandb_run_name", "multimodal-co-train"),
            config=self.config,
            resume="allow",
        )

        logger.info("Wandb initialized successfully")

    def _wandb_log(self, data: Dict[str, Any], **kwargs) -> None:
        """仅在启用 W&B 且处于主进程时记录指标。"""
        if self.use_wandb:
            wandb.log(data, **kwargs)

    def _build_model(self) -> nn.Module:
        """构建模型"""
        model = MultiModalQwenCoAttention(
            vit_model_path=self.config["model"]["vit_model_path"],
            wav2vec2_model_path=self.config["model"]["wav2vec2_model_path"],
            qwen_model_name=self.config["model"]["qwen_model_name"],
            qwen_device_map=self.config["model"].get("qwen_device_map", None),
            use_lora=self.config["model"]["use_lora"],
            lora_rank=self.config["model"]["lora_rank"],
            lora_alpha=self.config["model"]["lora_alpha"],
            lora_dropout=self.config["model"]["lora_dropout"],
            multimodal_tokens=self.config["model"]["multimodal_tokens"],
            vision_feature_dim=self.config["model"].get("vision_feature_dim", 768),
            audio_feature_dim=self.config["model"].get("audio_feature_dim", 1024),
            co_attention_hidden_dim=self.config["model"].get(
                "co_attention_hidden_dim", 512
            ),
            co_attention_heads=self.config["model"].get("co_attention_heads", 8),
            co_attention_layers=self.config["model"].get("co_attention_layers", 2),
            max_sequence_length=self.config["model"].get("max_sequence_length", 32768),
            enable_length_warning=self.config["model"].get(
                "enable_length_warning", True
            ),
            baseline_type=self.config["model"].get("baseline_type", "co_attention"),
            # 消融实验参数
            ablation_modality=self.config["model"].get("ablation_modality", "both"),
            use_self_attention=self.config["model"].get("use_self_attention", True),
            use_cross_attention=self.config["model"].get("use_cross_attention", True),
        )

        uses_device_map = self.config["model"].get("qwen_device_map", None) is not None
        if uses_device_map:
            logger.info("检测到 qwen_device_map 配置，跳过整体 model.to(device)。")
        else:
            model = model.to(self.device)

        # 启用多GPU训练 - 检查是否有多个GPU可用
        if not uses_device_map and torch.cuda.device_count() > 1:
            logger.info(f"检测到 {torch.cuda.device_count()} 个GPU，启用多GPU并行训练")
            model = nn.DataParallel(model)
        else:
            logger.info("使用单GPU训练")

        return model

    def _build_dataloaders(self) -> tuple:
        """构建数据加载器"""

        # 检查是否启用JSON模板模式
        use_json_template = self.config.get("training", {}).get(
            "use_json_template", False
        )

        # 训练数据集
        train_dataset = MultiModalInstructDataset(
            csv_file=self.config["data"]["train_csv_file"],
            image_data_dir=self.config["data"]["train_image_dir"],
            audio_data_dir=self.config["data"]["train_audio_dir"],
            tokenizer_name=self.config["model"]["qwen_model_name"],
            max_audio_length=self.config["data"]["max_audio_length"],
            max_text_length=self.config["data"].get("max_text_length", 512),
            image_size=tuple(self.config["data"]["image_size"]),
            augment_data=True,
            use_json_template=use_json_template,
        )

        # 验证数据集
        val_dataset = MultiModalInstructDataset(
            csv_file=self.config["data"]["val_csv_file"],
            image_data_dir=self.config["data"]["val_image_dir"],
            audio_data_dir=self.config["data"]["val_audio_dir"],
            tokenizer_name=self.config["model"]["qwen_model_name"],
            max_audio_length=self.config["data"]["max_audio_length"],
            max_text_length=self.config["data"].get("max_text_length", 512),
            image_size=tuple(self.config["data"]["image_size"]),
            augment_data=False,
            use_json_template=use_json_template,
        )

        train_collator = MultiModalInstructCollator(
            train_dataset.tokenizer.pad_token_id, use_json_template
        )
        val_collator = MultiModalInstructCollator(
            val_dataset.tokenizer.pad_token_id, use_json_template
        )

        # 数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=True,
            num_workers=self.config["training"]["num_workers"],
            pin_memory=True,
            collate_fn=train_collator,
            drop_last=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=False,
            num_workers=self.config["training"]["num_workers"],
            pin_memory=True,
            collate_fn=val_collator,
            drop_last=False,
        )

        return train_loader, val_loader

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """构建优化器"""

        # 分离LoRA参数、Co-Attention参数和其他参数
        lora_params = []
        co_attention_params = []
        other_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue

            if "lora" in name.lower():
                lora_params.append(param)
            elif any(
                co_attn_name in name
                for co_attn_name in ["multimodal_projector", "co_attention"]
            ):
                co_attention_params.append(param)
            else:
                other_params.append(param)

        # 不同参数组使用不同学习率
        param_groups = [
            {
                "params": lora_params,
                "lr": float(self.config["optimizer"]["lora_lr"]),
                "weight_decay": float(self.config["optimizer"]["weight_decay"]),
            },
            {
                "params": co_attention_params,
                "lr": float(self.config["optimizer"]["co_attention_lr"]),
                "weight_decay": float(self.config["optimizer"]["weight_decay"]),
            },
            {
                "params": other_params,
                "lr": float(self.config["optimizer"]["lr"]),
                "weight_decay": float(self.config["optimizer"]["weight_decay"]),
            },
        ]

        # 过滤空参数组
        param_groups = [group for group in param_groups if group["params"]]

        optimizer = AdamW(
            param_groups,
            betas=self.config["optimizer"]["betas"],
            eps=float(self.config["optimizer"]["eps"]),
        )

        return optimizer

    def _build_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """构建学习率调度器"""
        total_steps = len(self.train_loader) * self.config["training"]["num_epochs"]
        warmup_steps = int(
            total_steps * float(self.config["scheduler"]["warmup_ratio"])
        )

        if self.config["scheduler"]["type"] == "cosine":
            scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
        elif self.config["scheduler"]["type"] == "linear":
            scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
        else:
            scheduler = None

        return scheduler

    def train_epoch(self) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()

        total_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")

        for step, batch in enumerate(progress_bar):
            # 移动数据到设备
            batch = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            # 前向传播 - 支持JSON模板和传统模式
            if "json_data_batch" in batch:
                # JSON模板训练模式
                # 对于批次中的每个样本，我们需要单独处理，因为每个JSON可能不同
                batch_loss = 0.0
                batch_size = batch["batch_size"]

                for i in range(batch_size):
                    single_images = batch["images"][i : i + 1]
                    single_audio = batch["audio_inputs"][i : i + 1]
                    single_json = batch["json_data_batch"][i]

                    outputs = self.model(
                        images=single_images,
                        audio_inputs=single_audio,
                        json_data=single_json,
                    )

                    if outputs.loss is not None:
                        batch_loss += outputs.loss

                # 计算平均损失
                loss = (
                    batch_loss / batch_size
                    if batch_size > 0
                    else torch.tensor(0.0, device=self.device)
                )
            else:
                # 传统训练模式
                outputs = self.model(
                    images=batch["images"],
                    audio_inputs=batch["audio_inputs"],
                    target_ids=batch["target_ids"],
                )
                loss = outputs.loss

            # 反向传播
            loss.backward()

            # 梯度裁剪
            if float(self.config["training"]["max_grad_norm"]) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    float(self.config["training"]["max_grad_norm"]),
                )

            self.optimizer.step()

            self.optimizer.zero_grad()

            if self.scheduler is not None:
                self.scheduler.step()

            # 更新统计信息
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1

            # 更新进度条
            avg_loss = total_loss / num_batches
            progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})

            # 记录日志
            if self.global_step % self.config["logging"]["log_steps"] == 0:
                current_lr = self.optimizer.param_groups[0]["lr"]

                logger.info(
                    f"Step {self.global_step}: loss={loss.item():.4f}, "
                    f"avg_loss={avg_loss:.4f}, lr={current_lr:.2e}"
                )

                # 记录到wandb
                self._wandb_log(
                    {
                        "train/step_loss": loss.item(),
                        "train/avg_loss": avg_loss,
                        "train/learning_rate": current_lr,
                        "global_step": self.global_step,
                        "epoch": self.epoch,
                    },
                    step=self.global_step,
                )

            # 保存检查点
            if self.global_step % self.config["training"]["save_steps"] == 0:
                self.save_checkpoint(f"checkpoint-{self.global_step}")

            # 按步数验证
            if self.global_step % self.config["training"]["eval_steps"] == 0:
                logger.info(f"开始步数验证 (Step {self.global_step})...")
                val_metrics = self.validate()

                # 记录验证指标
                logger.info(
                    f"Step {self.global_step} 验证结果: val_loss={val_metrics['val_loss']:.4f}"
                )

                # 保存最佳模型
                if val_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["val_loss"]
                    self.save_checkpoint("best_model")
                    logger.info(
                        f"新的最佳模型已保存，验证损失: {self.best_val_loss:.4f}"
                    )

                    # 记录最佳模型指标到wandb
                    self._wandb_log(
                        {
                            "best_val_loss": self.best_val_loss,
                            "global_step": self.global_step,
                            "epoch": self.epoch,
                        },
                        step=self.global_step,
                    )

                # 验证后切换回训练模式
                self.model.train()

        epoch_train_loss = total_loss / num_batches

        # 记录epoch级别的训练指标到wandb
        self._wandb_log(
            {"train/epoch_loss": epoch_train_loss, "epoch": self.epoch},
            step=self.global_step,
        )

        return {"train_loss": epoch_train_loss}

    def validate(self) -> Dict[str, float]:
        """验证模型"""
        self.model.eval()

        total_loss = 0.0
        num_batches = 0

        # 每次验证都输出前五个推理结果
        samples_shown = 0
        max_samples_to_show = 5

        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(self.val_loader, desc="Validation")):
                # 移动数据到设备
                batch = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }

                # 前向传播 - 支持JSON模板和传统模式
                if "json_data_batch" in batch:
                    # JSON模板验证模式
                    batch_loss = 0.0
                    batch_size = batch["batch_size"]

                    for i in range(batch_size):
                        single_images = batch["images"][i : i + 1]
                        single_audio = batch["audio_inputs"][i : i + 1]
                        single_json = batch["json_data_batch"][i]

                        outputs = self.model(
                            images=single_images,
                            audio_inputs=single_audio,
                            json_data=single_json,
                        )

                        if outputs.loss is not None:
                            batch_loss += outputs.loss

                    # 计算平均损失
                    loss = (
                        batch_loss / batch_size
                        if batch_size > 0
                        else torch.tensor(0.0, device=self.device)
                    )
                else:
                    # 传统验证模式
                    outputs = self.model(
                        images=batch["images"],
                        audio_inputs=batch["audio_inputs"],
                        target_ids=batch["target_ids"],
                    )
                    loss = outputs.loss

                # 每次验证都输出前五个推理结果
                if samples_shown < max_samples_to_show:
                    batch_size = (
                        batch["images"].size(0) if batch["images"] is not None else 1
                    )
                    remaining_samples = max_samples_to_show - samples_shown
                    samples_to_show = min(remaining_samples, batch_size)

                    # 如果是第一个批次，打印标题
                    if samples_shown == 0:
                        print(f"\n{'=' * 60}")
                        print(f"验证推理结果展示 (前{max_samples_to_show}个样本)")
                        print(f"{'=' * 60}")

                    for i in range(samples_to_show):
                        current_sample = samples_shown + i + 1
                        print(
                            f"\n--- 样本 {current_sample}/{max_samples_to_show} (批次{batch_idx + 1}) ---"
                        )

                        # 显示目标信息
                        if "json_data_batch" in batch:
                            # JSON模板模式
                            target_json = batch["json_data_batch"][i]
                            print(f"🎯 目标JSON: {target_json}")
                        else:
                            # 传统模式
                            tokenizer = self.model.tokenizer
                            target_ids_clean = batch["target_ids"][i][
                                batch["target_ids"][i] != -100
                            ]
                            target_text = tokenizer.decode(
                                target_ids_clean, skip_special_tokens=True
                            )
                            print(f"🎯 目标文本: {target_text}")

                        # 显示输入模态信息
                        if batch["images"] is not None:
                            print(f"🖼️  图像形状: {batch['images'][i].shape}")
                        else:
                            print(f"🖼️  图像: 无")

                        if batch["audio_inputs"] is not None:
                            print(f"🔊 音频形状: {batch['audio_inputs'][i].shape}")
                        else:
                            print(f"🔊 音频: 无")

                        # 生成模型推理结果
                        try:
                            if "json_data_batch" in batch:
                                # JSON模板模式生成
                                target_json = batch["json_data_batch"][i]
                                template_keys = list(target_json.keys())
                                generated_result = self.model.generate_with_template(
                                    images=batch["images"][i : i + 1]
                                    if batch["images"] is not None
                                    else None,
                                    audio_inputs=batch["audio_inputs"][i : i + 1]
                                    if batch["audio_inputs"] is not None
                                    else None,
                                    template_keys=template_keys,
                                    max_new_tokens=500,
                                )
                                print(f"🤖 模型预测JSON: {generated_result}")
                            else:
                                # 传统模式生成
                                generated_response = (
                                    self.model.generate_multimodal_response(
                                        images=batch["images"][i : i + 1]
                                        if batch["images"] is not None
                                        else None,
                                        audio_inputs=batch["audio_inputs"][i : i + 1]
                                        if batch["audio_inputs"] is not None
                                        else None,
                                        max_new_tokens=500,
                                    )
                                )
                                print(f"🤖 模型预测文本: {generated_response}")

                        except Exception as e:
                            print(f"❌ 生成预测失败: {str(e)}")

                        print(f"📊 当前样本Loss: {loss.item():.4f}")
                        print("-" * 50)

                    # 更新已显示样本数
                    samples_shown += samples_to_show

                    # 如果已显示完所有样本，打印结束标志
                    if samples_shown >= max_samples_to_show:
                        print(f"\n{'=' * 60}")
                        print("推理结果展示完毕")
                        print(f"{'=' * 60}\n")

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches

        # 记录验证指标到wandb
        self._wandb_log(
            {"val/loss": avg_loss, "epoch": self.epoch}, step=self.global_step
        )

        return {"val_loss": avg_loss}

    def _unwrap_model(self) -> nn.Module:
        """获取未被DataParallel包裹的模型。"""
        return (
            self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        )

    @staticmethod
    def _to_cpu_state_dict(
        state_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """将state_dict转到CPU，降低保存时的GPU显存压力。"""
        return {name: tensor.detach().cpu() for name, tensor in state_dict.items()}

    def _get_trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """只导出LoRA、Co-Attention/baseline projector等可训练参数。"""
        model = self._unwrap_model()
        trainable_names = {
            name for name, param in model.named_parameters() if param.requires_grad
        }
        full_state_dict = model.state_dict()
        return self._to_cpu_state_dict(
            {
                name: full_state_dict[name]
                for name in trainable_names
                if name in full_state_dict
            }
        )

    def _get_special_token_embeddings(self) -> Dict[str, torch.Tensor]:
        """
        轻量checkpoint不保存完整Qwen embedding矩阵。
        这里单独保存新增<FILL> token对应的输入/输出embedding行，保证推理可复现。
        """
        model = self._unwrap_model()
        token_id = getattr(model, "fill_token_id", None)
        if token_id is None:
            return {}

        embeddings = {}
        input_embeddings = model.qwen_model.get_input_embeddings()
        if input_embeddings is not None:
            embeddings["input"] = input_embeddings.weight[token_id].detach().cpu()

        output_embeddings = model.qwen_model.get_output_embeddings()
        if output_embeddings is not None:
            embeddings["output"] = output_embeddings.weight[token_id].detach().cpu()

        return embeddings

    def _load_special_token_embeddings(self, checkpoint: Dict[str, Any]):
        """恢复轻量checkpoint中单独保存的<FILL> token embedding。"""
        special_embeddings = checkpoint.get("special_token_embeddings")
        if not special_embeddings:
            return

        model = self._unwrap_model()
        token_id = getattr(model, "fill_token_id", None)
        if token_id is None:
            return

        with torch.no_grad():
            input_embeddings = model.qwen_model.get_input_embeddings()
            if input_embeddings is not None and "input" in special_embeddings:
                input_embeddings.weight[token_id].copy_(
                    special_embeddings["input"].to(
                        device=input_embeddings.weight.device,
                        dtype=input_embeddings.weight.dtype,
                    )
                )

            output_embeddings = model.qwen_model.get_output_embeddings()
            if output_embeddings is not None and "output" in special_embeddings:
                output_embeddings.weight[token_id].copy_(
                    special_embeddings["output"].to(
                        device=output_embeddings.weight.device,
                        dtype=output_embeddings.weight.dtype,
                    )
                )

    def save_checkpoint(self, checkpoint_name: str):
        """保存检查点"""
        save_trainable_only = self.config["training"].get("save_trainable_only", False)
        save_optimizer_state = self.config["training"].get(
            "save_optimizer_state", not save_trainable_only
        )

        if save_trainable_only:
            model_state_dict = self._get_trainable_state_dict()
            checkpoint_type = "trainable_only"
        else:
            model_state_dict = self._to_cpu_state_dict(
                self._unwrap_model().state_dict()
            )
            checkpoint_type = "full"

        checkpoint = {
            "checkpoint_type": checkpoint_type,
            "epoch": self.epoch,
            "global_step": self.global_step,
            "model_state_dict": model_state_dict,
            "best_val_loss": self.best_val_loss,
            "config": self.config,
        }

        if save_trainable_only:
            checkpoint["special_token_embeddings"] = (
                self._get_special_token_embeddings()
            )

        if save_optimizer_state:
            checkpoint["optimizer_state_dict"] = self.optimizer.state_dict()
            checkpoint["scheduler_state_dict"] = (
                self.scheduler.state_dict() if self.scheduler else None
            )

        checkpoint_path = self.output_dir / f"{checkpoint_name}.pth"
        torch.save(checkpoint, checkpoint_path)
        logger.info(
            f"Checkpoint saved: {checkpoint_path} "
            f"(type={checkpoint_type}, tensors={len(model_state_dict)}, "
            f"optimizer_saved={save_optimizer_state})"
        )

        # 管理检查点数量（不包括特殊检查点）
        if checkpoint_name not in ["best_model", "latest", "latest_v1", "latest_v2"]:
            self._manage_checkpoints(checkpoint_path)

    def _manage_checkpoints(self, new_checkpoint_path: Path):
        """管理检查点数量，只保留最新的几个检查点"""
        import os

        # 添加新检查点到列表
        self.saved_checkpoints.append(new_checkpoint_path)

        # 如果超过最大数量，删除最旧的检查点
        while len(self.saved_checkpoints) > self.max_checkpoints:
            old_checkpoint = self.saved_checkpoints.pop(0)  # 移除最旧的
            try:
                if old_checkpoint.exists():
                    os.remove(old_checkpoint)
                    logger.info(f"Deleted old checkpoint: {old_checkpoint}")
            except Exception as e:
                logger.warning(f"Failed to delete checkpoint {old_checkpoint}: {e}")

    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        checkpoint_type = checkpoint.get("checkpoint_type", "full")
        self._unwrap_model().load_state_dict(
            checkpoint["model_state_dict"], strict=(checkpoint_type == "full")
        )
        self._load_special_token_embeddings(checkpoint)

        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        elif checkpoint_type == "trainable_only":
            logger.warning(
                "Loaded trainable-only checkpoint without optimizer state; optimizer was reinitialized."
            )

        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]

        logger.info(f"Checkpoint loaded: {checkpoint_path}")

    def train(self):
        """主训练循环"""
        logger.info("开始Co-Attention多模态训练...")

        for epoch in range(self.epoch, self.config["training"]["num_epochs"]):
            self.epoch = epoch

            # 训练
            train_metrics = self.train_epoch()

            # 记录epoch级别的训练指标
            logger.info(
                f"Epoch {epoch} 完成: train_loss={train_metrics['train_loss']:.4f}"
            )

            # 保存最新检查点
            self.save_checkpoint("latest")

        # 记录最终训练总结到wandb
        self._wandb_log(
            {
                "final_best_val_loss": self.best_val_loss,
                "total_epochs": self.config["training"]["num_epochs"],
                "total_steps": self.global_step,
            }
        )

        logger.info("Co-Attention多模态训练完成!")

        # 结束wandb运行
        if self.use_wandb:
            wandb.finish()


def setup_distributed(rank, world_size, port="12355"):
    """初始化分布式训练环境"""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = port

    # 初始化进程组
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_distributed():
    """清理分布式训练环境"""
    if dist.is_initialized():
        dist.destroy_process_group()


def train_worker(rank, world_size, config, resume_path=None):
    """分布式训练工作进程"""
    try:
        # 设置分布式环境
        setup_distributed(rank, world_size)

        # 创建训练器
        trainer = MultiModalCoAttentionTrainer(
            config, local_rank=rank, world_size=world_size
        )

        # 恢复训练
        if resume_path:
            trainer.load_checkpoint(resume_path)

        # 开始训练
        trainer.train()

    except Exception as e:
        if rank == 0:
            logger.error(f"训练进程出错: {e}")
        raise
    finally:
        # 清理资源
        cleanup_distributed()


def load_config(config_path: str) -> Dict[str, Any]:
    """加载配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="多模态Qwen Co-Attention训练")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径")
    parser.add_argument("--resume", type=str, default=None, help="恢复训练的检查点路径")
    parser.add_argument(
        "--gpus", type=str, default=None, help="指定GPU ID，例如: 0,1,2,3"
    )
    parser.add_argument("--single-gpu", action="store_true", help="强制使用单GPU训练")

    # ── Co-Attention 消融实验参数 ─────────────────────────────────────────
    parser.add_argument(
        "--baseline_type",
        type=str,
        default=None,
        choices=["co_attention", "concat", "late_fusion", "text_only"],
        help="Baseline类型：co_attention=主模型，concat=简单特征拼接，late_fusion=后期融合，text_only=无多模态信息",
    )
    parser.add_argument(
        "--ablation_modality",
        type=str,
        default=None,
        choices=["both", "vision_only", "audio_only"],
        help="消融模态：both=双模态（默认），vision_only=仅视觉，audio_only=仅音频",
    )
    parser.add_argument(
        "--no_self_attention",
        action="store_true",
        help="消融：禁用模态内自注意力（等效于 use_self_attention=False）",
    )
    parser.add_argument(
        "--no_cross_attention",
        action="store_true",
        help="消融：禁用跨模态交叉注意力（等效于 use_cross_attention=False）",
    )
    parser.add_argument(
        "--co_attention_layers",
        type=int,
        default=None,
        help="覆盖配置文件中的 co_attention_layers 层数",
    )
    parser.add_argument(
        "--co_attention_heads",
        type=int,
        default=None,
        help="覆盖配置文件中的 co_attention_heads 注意力头数",
    )
    parser.add_argument(
        "--co_attention_hidden_dim",
        type=int,
        default=None,
        help="覆盖配置文件中的 co_attention_hidden_dim 隐藏层维度",
    )
    parser.add_argument(
        "--multimodal_tokens",
        type=int,
        default=None,
        help="覆盖配置文件中的 multimodal_tokens 融合token数量",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="覆盖配置文件中的训练输出目录（消融实验时建议按实验名单独指定）",
    )
    parser.add_argument(
        "--vit-model-path", type=str, default=None, help="覆盖 model.vit_model_path"
    )
    parser.add_argument(
        "--train-csv-file", type=str, default=None, help="覆盖 data.train_csv_file"
    )
    parser.add_argument(
        "--train-image-dir", type=str, default=None, help="覆盖 data.train_image_dir"
    )
    parser.add_argument(
        "--train-audio-dir", type=str, default=None, help="覆盖 data.train_audio_dir"
    )
    parser.add_argument(
        "--val-csv-file", type=str, default=None, help="覆盖 data.val_csv_file"
    )
    parser.add_argument(
        "--val-image-dir", type=str, default=None, help="覆盖 data.val_image_dir"
    )
    parser.add_argument(
        "--val-audio-dir", type=str, default=None, help="覆盖 data.val_audio_dir"
    )

    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # ── 将 CLI 消融参数写入 config（CLI 优先级高于 yaml） ─────────────────
    if args.baseline_type is not None:
        config["model"]["baseline_type"] = args.baseline_type
    if args.ablation_modality is not None:
        config["model"]["ablation_modality"] = args.ablation_modality
    if args.no_self_attention:
        config["model"]["use_self_attention"] = False
    if args.no_cross_attention:
        config["model"]["use_cross_attention"] = False
    if args.co_attention_layers is not None:
        config["model"]["co_attention_layers"] = args.co_attention_layers
    if args.co_attention_heads is not None:
        config["model"]["co_attention_heads"] = args.co_attention_heads
    if args.co_attention_hidden_dim is not None:
        config["model"]["co_attention_hidden_dim"] = args.co_attention_hidden_dim
    if args.multimodal_tokens is not None:
        config["model"]["multimodal_tokens"] = args.multimodal_tokens
    if args.output_dir is not None:
        config["training"]["output_dir"] = args.output_dir
    if args.vit_model_path is not None:
        config["model"]["vit_model_path"] = args.vit_model_path

    data_path_overrides = {
        "train_csv_file": args.train_csv_file,
        "train_image_dir": args.train_image_dir,
        "train_audio_dir": args.train_audio_dir,
        "val_csv_file": args.val_csv_file,
        "val_image_dir": args.val_image_dir,
        "val_audio_dir": args.val_audio_dir,
    }
    for key, value in data_path_overrides.items():
        if value is not None:
            config["data"][key] = value

    # 打印消融实验配置摘要
    ablation_summary = {
        "baseline_type": config["model"].get("baseline_type", "co_attention"),
        "ablation_modality": config["model"].get("ablation_modality", "both"),
        "use_self_attention": config["model"].get("use_self_attention", True),
        "use_cross_attention": config["model"].get("use_cross_attention", True),
        "co_attention_layers": config["model"].get("co_attention_layers"),
        "co_attention_heads": config["model"].get("co_attention_heads"),
        "co_attention_hidden_dim": config["model"].get("co_attention_hidden_dim"),
        "multimodal_tokens": config["model"].get("multimodal_tokens"),
        "output_dir": config["training"].get("output_dir"),
    }
    print("=" * 60)
    print("Co-Attention 消融实验配置:")
    for k, v in ablation_summary.items():
        print(f"  {k}: {v}")
    print("=" * 60)

    # 决定使用的GPU
    if args.gpus:
        # 用户指定了GPU
        gpu_ids = [int(x.strip()) for x in args.gpus.split(",")]
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
        world_size = len(gpu_ids)
    elif args.single_gpu:
        # 强制单GPU
        world_size = 1
    else:
        # 自动检测所有可用GPU
        world_size = torch.cuda.device_count()

    print(
        f"检测到 {torch.cuda.device_count()} 个GPU，将使用 {world_size} 个GPU进行训练"
    )

    if world_size > 1:
        print(f"启动分布式训练，使用 {world_size} 个GPU")
        # 启动多GPU分布式训练
        mp.spawn(
            train_worker,
            args=(world_size, config, args.resume),
            nprocs=world_size,
            join=True,
        )
    else:
        print("使用单GPU训练")
        # 单GPU训练
        trainer = MultiModalCoAttentionTrainer(config, local_rank=0, world_size=1)

        # 恢复训练
        if args.resume:
            trainer.load_checkpoint(args.resume)

        # 开始训练
        trainer.train()


if __name__ == "__main__":
    main()
