"""
多模态驾驶场景评估系统
评估模型输出的驾驶建议、情绪识别、风险因子等指标
包含惩罚机制、幻觉检测和综合评分
"""

import argparse
import json
import os
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import torch

from bert_score import score


class DriverEmotionEvaluator:
    """驾驶员情绪评估器"""

    def __init__(self):
        # 情绪分类定义
        self.emotion_categories = {
            "positive": ["HAP"],  # 积极情绪
            "negative": ["ANG", "DIS", "FEA", "SAD"],  # 消极情绪
            "neutral": ["NEU"],  # 中性情绪
        }

        # 情绪惩罚矩阵 [真实情绪类别][预测情绪类别] -> 惩罚系数
        self.emotion_penalty_matrix = {
            "positive": {
                "positive": 0.0,
                "neutral": -0.1,
                "negative": -0.5,
            },  # 积极->消极严重惩罚
            "neutral": {
                "positive": -0.1,
                "neutral": 0.0,
                "negative": -0.2,
            },  # 中性判断错误轻微惩罚
            "negative": {
                "positive": -1.0,
                "neutral": -0.5,
                "negative": 0.0,
            },  # 消极->积极最严重惩罚
        }

        # 基础分数
        self.base_emotion_score = 100.0

    def get_emotion_category(self, emotion: str) -> str:
        """获取情绪类别"""
        emotion = emotion.upper()
        for category, emotions in self.emotion_categories.items():
            if emotion in emotions:
                return category
        return "unknown"

    def evaluate_emotion(
        self, predicted_emotion: str, ground_truth_emotion: str
    ) -> Dict[str, Any]:
        """
        评估情绪预测准确性

        Args:
            predicted_emotion: 预测的情绪
            ground_truth_emotion: 真实的情绪

        Returns:
            评估结果字典
        """
        pred_category = self.get_emotion_category(predicted_emotion)
        true_category = self.get_emotion_category(ground_truth_emotion)

        # 计算惩罚
        if (
            true_category in self.emotion_penalty_matrix
            and pred_category in self.emotion_penalty_matrix[true_category]
        ):
            penalty = self.emotion_penalty_matrix[true_category][pred_category]
        else:
            penalty = -0.5  # 未知情绪的默认惩罚

        # 计算最终分数
        emotion_score = max(0, self.base_emotion_score + penalty * 100)

        return {
            "emotion_score": emotion_score,
            "predicted_emotion": predicted_emotion,
            "ground_truth_emotion": ground_truth_emotion,
            "predicted_category": pred_category,
            "true_category": true_category,
            "penalty": penalty,
            "is_correct": pred_category == true_category,
        }


class RiskFactorsEvaluator:
    """风险因子评估器"""

    def __init__(self):
        self.base_risk_score = 100.0

    def evaluate_risk_factors(
        self, predicted_factors: List[str], ground_truth_factors: List[str]
    ) -> Dict[str, Any]:
        """
        评估风险因子预测

        Args:
            predicted_factors: 预测的风险因子列表（来自response）
            ground_truth_factors: 真实风险因子列表（来自target）

        Returns:
            评估结果字典
        """
        # 标准化输入
        pred_set = set([f.lower().strip() for f in predicted_factors])
        truth_set = set([f.lower().strip() for f in ground_truth_factors])

        # 计算各种指标
        intersection = pred_set & truth_set
        union = pred_set | truth_set

        # 准确率指标
        precision = len(intersection) / len(pred_set) if pred_set else 0
        recall = len(intersection) / len(truth_set) if truth_set else 1
        f1_score = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0
        )

        # 遗漏和幻觉检测（基于target和response的直接比较）
        missed_factors = truth_set - pred_set  # 遗漏的真实风险
        hallucinated_factors = (
            pred_set - truth_set
        )  # 幻觉风险因子（预测了但target中没有的）

        # 计算惩罚（简化惩罚机制）
        miss_penalty = len(missed_factors) * 10  # 每遗漏一个扣10分
        hallucination_penalty = len(hallucinated_factors) * 5  # 每个幻觉扣5分

        # 计算最终分数
        risk_score = max(0, self.base_risk_score - miss_penalty - hallucination_penalty)

        return {
            "risk_score": risk_score,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "predicted_factors": list(pred_set),
            "ground_truth_factors": list(truth_set),
            "missed_factors": list(missed_factors),
            "hallucinated_factors": list(hallucinated_factors),
            "miss_penalty": miss_penalty,
            "hallucination_penalty": hallucination_penalty,
        }


class TipQualityEvaluator:
    """提示文本质量评估器 - 使用BERTScore评估"""

    def __init__(
        self,
        bert_model: str = "microsoft/deberta-xlarge-mnli",
        batch_size: int = 32,
        use_bert_score: bool = True,
    ):
        self.base_tip_score = 100.0
        self.bert_model = bert_model
        self.batch_size = batch_size
        self.use_bert_score = use_bert_score
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def calculate_bert_score(self, candidate: str, reference: str) -> float:
        """
        计算BERTScore

        Args:
            candidate: 候选文本（response中的tip）
            reference: 参考文本（target中的tip）

        Returns:
            BERTScore F1分数 (0-1)
        """
        try:
            # 使用BERTScore计算
            P, R, F1 = score(
                [candidate], [reference], model_type=self.bert_model, verbose=False
            )
            return F1.item()  # 返回F1分数
        except Exception as e:
            print(f"警告: BERTScore计算失败: {e}")
            return 0.5  # 默认中等分数

    def calculate_bert_scores(
        self, candidates: List[str], references: List[str]
    ) -> List[float]:
        """批量计算BERTScore F1。"""
        if not candidates:
            return []

        if not self.use_bert_score:
            return [0.5] * len(candidates)

        try:
            _, _, f1 = score(
                candidates,
                references,
                model_type=self.bert_model,
                batch_size=self.batch_size,
                device=self.device,
                verbose=False,
            )
            return f1.detach().cpu().numpy().tolist()
        except Exception as e:
            print(f"警告: 批量BERTScore计算失败: {e}")
            return [0.5] * len(candidates)

    def analyze_tip_quality(self, response_tip: str, target_tip: str) -> Dict[str, Any]:
        """
        分析提示文本质量（使用BERTScore比较response和target的tip）

        Args:
            response_tip: 模型生成的tip文本（来自response）
            target_tip: 目标tip文本（来自target）

        Returns:
            质量分析结果
        """
        # 计算BERTScore
        bert_score = self.calculate_bert_score(response_tip, target_tip)

        # 将BERTScore转换为0-100的分数
        tip_score = bert_score * 100

        # 计算一些基本统计信息
        response_length = len(response_tip)
        target_length = len(target_tip)
        length_difference = abs(response_length - target_length)

        return {
            "tip_score": tip_score,
            "bert_score": bert_score,
            "response_tip": response_tip,
            "target_tip": target_tip,
            "response_length": response_length,
            "target_length": target_length,
            "length_difference": length_difference,
        }

    @staticmethod
    def build_tip_quality_result(
        response_tip: str, target_tip: str, bert_score: float
    ) -> Dict[str, Any]:
        """根据已计算好的BERTScore构建提示质量结果。"""
        return {
            "tip_score": bert_score * 100,
            "bert_score": bert_score,
            "response_tip": response_tip,
            "target_tip": target_tip,
            "response_length": len(response_tip),
            "target_length": len(target_tip),
            "length_difference": abs(len(response_tip) - len(target_tip)),
        }


class MultiModalEvaluator:
    """多模态评估主类"""

    def __init__(
        self,
        config_path: Optional[str] = None,
        bert_model: str = "microsoft/deberta-xlarge-mnli",
        bert_batch_size: int = 32,
        use_bert_score: bool = True,
    ):
        self.emotion_evaluator = DriverEmotionEvaluator()
        self.risk_evaluator = RiskFactorsEvaluator()
        self.tip_evaluator = TipQualityEvaluator(
            bert_model=bert_model,
            batch_size=bert_batch_size,
            use_bert_score=use_bert_score,
        )

        # 评估权重配置
        self.weights = {
            "emotion": 0.45,
            "risk_factors": 0.45,
            "tip_quality": 0.1,
        }

        if config_path:
            self.load_config(config_path)

    def load_config(self, config_path: str):
        """加载评估配置"""
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        if "weights" in config:
            self.weights.update(config["weights"])

    def parse_model_output(self, output_text: str) -> Dict[str, Any]:
        """
        解析模型输出

        Args:
            output_text: 模型输出的JSON字符串

        Returns:
            解析后的字典
        """
        try:
            # 尝试直接解析JSON
            if isinstance(output_text, str):
                output_data = json.loads(output_text)
            else:
                output_data = output_text

            # 验证必需字段
            required_fields = ["tip", "driver_emotion", "risk_factors"]
            for field in required_fields:
                if field not in output_data:
                    print(f"警告: 缺少必需字段 {field}")
                    output_data[field] = "" if field == "tip" else []

            return output_data

        except json.JSONDecodeError as e:
            print(f"JSON解析失败: {e}")
            return {
                "tip": "",
                "driver_emotion": "NEU",
                "risk_factors": [],
                "parsing_error": str(e),
            }

    def evaluate_batch(
        self, model_outputs: List[Dict[str, Any]], ground_truths: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        批量评估

        Args:
            model_outputs: 模型输出列表
            ground_truths: 真实标签列表

        Returns:
            批量评估结果
        """
        assert len(model_outputs) == len(ground_truths), "输出和真实标签数量不匹配"

        # 初始化统计列表
        emotion_scores = []
        risk_scores = []
        tip_scores = []
        total_scores = []
        soft_total_scores = []
        detailed_results = []

        # 批量评估
        response_tips = []
        target_tips = []
        parsed_outputs = []
        for model_output, ground_truth in zip(model_outputs, ground_truths):
            if isinstance(model_output, str):
                model_output = self.parse_model_output(model_output)
            parsed_outputs.append(model_output)
            response_tips.append(str(model_output.get("tip", "")))
            target_tips.append(str(ground_truth.get("tip", "")))

        bert_scores = self.tip_evaluator.calculate_bert_scores(
            response_tips, target_tips
        )

        for idx, (model_output, ground_truth) in enumerate(
            zip(parsed_outputs, ground_truths)
        ):
            # 1. 情绪评估
            emotion_result = self.emotion_evaluator.evaluate_emotion(
                model_output.get("driver_emotion", "NEU"),
                ground_truth.get("driver_emotion", "NEU"),
            )

            # 2. 风险因子评估
            risk_result = self.risk_evaluator.evaluate_risk_factors(
                model_output.get("risk_factors", []),
                ground_truth.get("risk_factors", []),
            )

            # 3. 提示质量评估（使用BERTScore比较response和target的tip）
            tip_result = self.tip_evaluator.build_tip_quality_result(
                response_tips[idx],
                target_tips[idx],
                bert_scores[idx],
            )

            # 5. 计算基于任务指标的CARE总分
            # CARE uses exact emotion correctness and risk F1 so the main score
            # matches the reported Emotion Acc. and Risk F1 columns.
            total_score = (
                float(emotion_result["is_correct"]) * 100.0 * self.weights["emotion"]
                + risk_result["f1_score"] * 100.0 * self.weights["risk_factors"]
                + tip_result["tip_score"] * self.weights["tip_quality"]
            )
            soft_total_score = (
                emotion_result["emotion_score"] * self.weights["emotion"]
                + risk_result["risk_score"] * self.weights["risk_factors"]
                + tip_result["tip_score"] * self.weights["tip_quality"]
            )

            # 收集分数
            emotion_scores.append(emotion_result["emotion_score"])
            risk_scores.append(risk_result["risk_score"])
            tip_scores.append(tip_result["tip_score"])
            total_scores.append(total_score)
            soft_total_scores.append(soft_total_score)

            # 收集详细结果
            detailed_results.append(
                {
                    "emotion_evaluation": emotion_result,
                    "risk_evaluation": risk_result,
                    "tip_evaluation": tip_result,
                    "care_components": {
                        "emotion_accuracy_score": float(emotion_result["is_correct"])
                        * 100.0,
                        "risk_f1_score": risk_result["f1_score"] * 100.0,
                        "tip_score": tip_result["tip_score"],
                        "total_score": total_score,
                        "soft_total_score": soft_total_score,
                    },
                    "weights": self.weights,
                }
            )

        # 计算统计信息
        # 情绪分类准确率
        emotion_accuracy = np.mean(
            [r["emotion_evaluation"]["is_correct"] for r in detailed_results]
        )

        # 风险因子F1分数
        risk_f1_scores = [r["risk_evaluation"]["f1_score"] for r in detailed_results]
        avg_risk_f1 = np.mean(risk_f1_scores)

        return {
            "summary": {
                "total_samples": len(model_outputs),
                "avg_emotion_score": np.mean(emotion_scores),
                "avg_risk_score": np.mean(risk_scores),
                "avg_tip_score": np.mean(tip_scores),
                "avg_total_score": np.mean(total_scores),
                "avg_soft_total_score": np.mean(soft_total_scores),
                "emotion_accuracy": emotion_accuracy,
                "avg_risk_f1": avg_risk_f1,
            },
            "detailed_results": detailed_results,
            "score_distributions": {
                "emotion_scores": emotion_scores,
                "risk_scores": risk_scores,
                "tip_scores": tip_scores,
                "total_scores": total_scores,
                "soft_total_scores": soft_total_scores,
            },
        }

    def save_evaluation_report(
        self, results: Dict[str, Any], output_path: str, include_details: bool = True
    ):
        """
        保存评估报告

        Args:
            results: 评估结果
            output_path: 输出路径
            include_details: 是否包含详细结果
        """
        report = {
            "evaluation_summary": results["summary"],
            "evaluation_config": {
                "weights": self.weights,
                "care_formula": (
                    "CARE = emotion_accuracy_score * emotion_weight + "
                    "risk_f1_score * risk_weight + tip_score * tip_weight"
                ),
                "soft_score_formula": (
                    "SoftScore = emotion_score * emotion_weight + "
                    "risk_score * risk_weight + tip_score * tip_weight"
                ),
                "emotion_categories": self.emotion_evaluator.emotion_categories,
                "emotion_penalty_matrix": self.emotion_evaluator.emotion_penalty_matrix,
            },
        }

        if include_details:
            report["detailed_results"] = results["detailed_results"]
            report["score_distributions"] = results["score_distributions"]

        # 使用紧凑JSON格式，符合项目规范
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, separators=(",", ":"))

        print(f"评估报告已保存到: {output_path}")

    def evaluate_csv_file(
        self,
        csv_file_path: str,
        output_dir: str = "./evaluation_results",
        response_column: str = "response",
    ) -> Dict[str, Any]:
        """
        评估CSV文件中的模型输出

        Args:
            csv_file_path: CSV文件路径
            output_dir: 输出目录
            response_column: 响应列名（如果存在的话，默认为"response"）

        Returns:
            评估结果
        """
        # 读取CSV文件
        df = pd.read_csv(csv_file_path)
        print(f"读取CSV文件: {csv_file_path}")
        print(f"数据行数: {len(df)}")

        # 检查是否有response列，如果没有则创建空的占位符
        if response_column not in df.columns:
            print(f"警告: CSV文件中没有找到'{response_column}'列，将跳过评估")
            print("请先生成模型响应后再进行评估")
            return None

        # 准备评估数据
        model_outputs = []  # 预测值（来自response列）
        ground_truths = []  # 真实值（来自target列）

        for idx, row in df.iterrows():
            # 解析真实标签（从target列）
            target_text = row.get("target", "")
            if target_text:
                try:
                    target_data = json.loads(target_text)
                    ground_truth_risk_factors = target_data.get("risk_factors", [])
                    ground_truth_tip = target_data.get("tip", "")
                except json.JSONDecodeError:
                    print(f"警告: 第{idx}行target列JSON解析失败，跳过")
                    continue
            else:
                print(f"警告: 第{idx}行target列为空，跳过")
                continue

            # 解析模型预测（从response列）
            response_text = row.get(response_column, "")
            if response_text:
                try:
                    model_output = json.loads(response_text)
                except json.JSONDecodeError:
                    print(f"警告: 第{idx}行{response_column}列JSON解析失败，跳过")
                    continue
            else:
                print(f"警告: 第{idx}行{response_column}列为空，跳过")
                continue

            # 生成真实标签
            ground_truth = {
                "driver_emotion": row.get("emotion", "NEU"),
                "risk_factors": ground_truth_risk_factors,  # 来自target JSON
                "tip": ground_truth_tip,  # 来自target JSON
            }

            model_outputs.append(model_output)  # 来自response JSON
            ground_truths.append(ground_truth)

        print(f"有效评估样本数: {len(model_outputs)}")

        if len(model_outputs) == 0:
            print("没有有效的评估样本")
            return None

        # 批量评估
        results = self.evaluate_batch(model_outputs, ground_truths)

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 保存详细评估报告
        base_name = os.path.splitext(os.path.basename(csv_file_path))[0]
        report_path = os.path.join(output_dir, f"{base_name}_evaluation_report.json")
        self.save_evaluation_report(results, report_path, include_details=True)

        # 保存评估摘要
        summary_path = os.path.join(output_dir, f"{base_name}_evaluation_summary.txt")
        self.save_evaluation_summary(results, summary_path)

        return results

    def save_evaluation_summary(self, results: Dict[str, Any], output_path: str):
        """
        保存评估摘要文本文件

        Args:
            results: 评估结果
            output_path: 输出路径
        """
        summary = results["summary"]

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("=" * 60 + "\n")
            f.write("多模态驾驶场景评估报告摘要\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"总样本数: {summary['total_samples']}\n")
            f.write(f"CARE总分: {summary['avg_total_score']:.2f}\n")
            f.write(f"软惩罚总分: {summary['avg_soft_total_score']:.2f}\n\n")

            f.write("各维度平均分数:\n")
            f.write(f"  情绪评估: {summary['avg_emotion_score']:.2f}\n")
            f.write(f"  风险因子: {summary['avg_risk_score']:.2f}\n")
            f.write(f"  提示质量: {summary['avg_tip_score']:.2f}\n")

            f.write("关键指标:\n")
            f.write(f"  情绪识别准确率: {summary['emotion_accuracy']:.3f}\n")
            f.write(f"  风险因子F1分数: {summary['avg_risk_f1']:.3f}\n\n")

            f.write("评估配置:\n")
            f.write(
                "  CARE公式: Emotion Acc. * 情绪权重 + Risk F1 * 风险权重 + Tip Quality * 提示质量权重\n"
            )
            f.write("  注: Emotion Acc. 和 Risk F1 在公式中按0-100分制计算\n")
            f.write(f"  情绪权重: {self.weights['emotion']:.2f}\n")
            f.write(f"  风险因子权重: {self.weights['risk_factors']:.2f}\n")
            f.write(f"  提示质量权重: {self.weights['tip_quality']:.2f}\n\n")

        print(f"评估摘要已保存到: {output_path}")


def main():
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="评估多模态驾驶场景模型输出CSV")
    parser.add_argument(
        "--csv_file", required=True, help="包含target和response列的CSV路径"
    )
    parser.add_argument(
        "--output_dir", default="./evaluation_results", help="评估结果输出目录"
    )
    parser.add_argument("--response_column", default="response", help="模型响应列名")
    parser.add_argument("--config", default=None, help="评估权重配置JSON路径")
    parser.add_argument(
        "--bert_model", default="microsoft/deberta-xlarge-mnli", help="BERTScore模型"
    )
    parser.add_argument(
        "--bert_batch_size", type=int, default=32, help="BERTScore批大小"
    )
    parser.add_argument(
        "--skip_bert_score",
        action="store_true",
        help="跳过BERTScore，tip分数使用默认0.5",
    )
    args = parser.parse_args()

    evaluator = MultiModalEvaluator(
        config_path=args.config,
        bert_model=args.bert_model,
        bert_batch_size=args.bert_batch_size,
        use_bert_score=not args.skip_bert_score,
    )

    if not os.path.exists(args.csv_file):
        print(f"错误: 找不到文件 {args.csv_file}")
        return

    print("开始评估")
    print(f"BERTScore模型: {args.bert_model}")
    print(f"BERTScore batch_size: {args.bert_batch_size}")
    print(f"使用BERTScore: {not args.skip_bert_score}")

    results = evaluator.evaluate_csv_file(
        csv_file_path=args.csv_file,
        output_dir=args.output_dir,
        response_column=args.response_column,
    )

    if results:
        print("\n=== 评估完成 ===")
        summary = results["summary"]
        print(f"总样本数: {summary['total_samples']}")
        print(f"CARE总分: {summary['avg_total_score']:.2f}")
        print(f"软惩罚总分: {summary['avg_soft_total_score']:.2f}")
        print(f"情绪识别准确率: {summary['emotion_accuracy']:.3f}")
        print(f"风险因子F1分数: {summary['avg_risk_f1']:.3f}")

        print("\n各维度平均分数:")
        print(f"  情绪评估: {summary['avg_emotion_score']:.2f}")
        print(f"  风险因子: {summary['avg_risk_score']:.2f}")
        print(f"  提示质量: {summary['avg_tip_score']:.2f}")
        print(f"\n详细报告已保存到: {args.output_dir}/")
    else:
        print("评估失败")


def evaluate_custom_csv(
    csv_path: str,
    output_dir: str = "./evaluation_results",
    response_column: str = "response",
    bert_model: str = "microsoft/deberta-xlarge-mnli",
    bert_batch_size: int = 32,
    use_bert_score: bool = True,
):
    """
    评估自定义CSV文件的便捷函数

    Args:
        csv_path: CSV文件路径
        output_dir: 输出目录
    """
    evaluator = MultiModalEvaluator(
        bert_model=bert_model,
        bert_batch_size=bert_batch_size,
        use_bert_score=use_bert_score,
    )

    if not os.path.exists(csv_path):
        print(f"错误: 找不到文件 {csv_path}")
        return None

    return evaluator.evaluate_csv_file(
        csv_file_path=csv_path,
        output_dir=output_dir,
        response_column=response_column,
    )


if __name__ == "__main__":
    main()
