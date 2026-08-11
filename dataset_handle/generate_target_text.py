import os
import argparse

# --- OpenMP/MKL setup: avoid MKL INTEL vs libgomp clash (seen in vLLM subprocess) ---
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
# If mkl-service forces INTEL, undo it to stay compatible with libgomp
os.environ.pop("MKL_SERVICE_FORCE_INTEL", None)
# Import numpy early so MKL initializes before torch/pandas
import numpy as np  # noqa: F401
# -------------------------------------------------------------------------------

import pandas as pd


DEFAULT_MODEL_PATH = "Qwen/Qwen3-8B"


def initialize_model(
    model_path: str = DEFAULT_MODEL_PATH,
    tensor_parallel_size: int = 2,
    dtype: str = "bfloat16",
    max_model_len: int = 16384,
    gpu_memory_utilization: float = 0.9,
    enforce_eager: bool = False,
):
    from vllm import LLM

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype=dtype,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=enforce_eager,
    )
    tokenizer = llm.get_tokenizer()
    return llm, tokenizer


# 构造prompt
# def build_prompt_from_row(row):
#     prompt = f"""
# You are an in-car intelligent driving assistant.
# Analyze the following driving scene metrics extracted from both image and audio sensors,
# and generate a concise **English driving tip** (1–2 short sentences), in a calm and helpful tone.
#
# Each metric has its value and the typical range in parentheses.
#
# Metrics:
# - Driver emotion (categorical: neutral, happy, sad, angry, fearful, disgust, surprised): {row['emotion']}
# - Scene (categorical: intersection, city street, highway, residential, tunnel, etc.): {row['scene']}
# - Weather (categorical: clear, overcast, rainy, snowy, foggy, partly cloudy, undefined): {row['weather']}
# - Time of day (categorical: day, night, dawn/dusk, undefined): {row['timeofday']}
#
# - Count factor (0–1, higher = more detected objects): {row['count_factor']:.2f}
# - Area factor (0–1, higher = larger object coverage): {row['area_factor']:.2f}
# - Traffic density (0–1, higher = denser traffic): {row['traffic_density_label']} ({row['traffic_density']:.2f})
# - Occlusion ratio (0–1, higher = more occluded view): {row['occlusion_ratio_label']} ({row['occlusion_ratio']:.2f})
#
# - Brightness (0–1, higher = brighter image): {row['brightness']:.2f}
# - Contrast (0–1, higher = higher contrast): {row['contrast']:.2f}
# - Saturation (0–1, higher = more vivid colors): {row['saturation']:.2f}
# - Fog visibility (0–1, lower = heavier fog): {row['fog_visibility']:.2f}
# - Visibility from image (0–1, higher = better): {row['visibility_image']:.2f}
# - Combined visibility (0–1, higher = better): {row['visibility']:.2f}
# - Visibility label: {row['visibility_label']}
#
# - Traffic light state (categorical: red, yellow, green, unknown): {row['traffic_light_state']}
# - Traffic light counts (dict of light colors and counts): {row['traffic_light_counts']}
# - Traffic sign count (integer): {row['traffic_sign_count']}
#
# - Vehicle ratio (0–1, proportion of vehicles among detected objects): {row['vehicle_ratio']:.2f}
# - Pedestrian ratio (0–1, proportion of pedestrians among detected objects): {row['pedestrian_ratio']:.2f}
# - Vehicle count (integer): {row['vehicle_count']}
# - Pedestrian count (integer): {row['pedestrian_count']}
# - Total target count (integer): {row['target_total_count']}
#
# - Object height std (pixels, higher = more size variation): {row['object_height_std']:.2f}
# - Front vehicle distance (m, lower = closer): {row['front_vehicle_distance_m']}
#
# - Has roadside parking (boolean): {row['has_roadside_parking']}
# - Roadside parking count (integer): {row['roadside_parking_count']}
#
# Instructions:
# - If risk indicators are present (high traffic density > 0.7, low visibility < 0.4, high occlusion ratio > 0.5, short front distance < 5m), prioritize safety tips.
# - Adapt tone slightly based on driver emotion.
# - If rare or unusual combinations occur, warn about potential surprises.
# - Keep the output to 1–2 short, clear sentences.
# - Output only the driving tip, without any preamble.
#
# Now generate the driving tip:
# """
#     return prompt


def build_messages_from_row(row):
    system_msg = (
        "You are CalmDrive, a compassionate in-car AI assistant designed to support drivers emotionally "
        "Use varied phrasing across interactions — avoid repeating the same sentence structures or wordings, "
        "while seamlessly integrating real-time safety insights. Your tone should always be calm, "
        "reassuring, and human-centered. Prioritize emotional resonance first — especially when the driver is distressed — "
        "but never omit critical safety cues when risks are present. "
        "### OUTPUT FORMAT (STRICT)\n"
        "Respond ONLY with a valid JSON object. No extra text, no explanation.\n"
        "The JSON must have exactly these fields:\n"
        "{\n"
        '  "tip": "One or two short, natural-sounding English sentences.",\n'
        f'  "driver_emotion": "{row["emotion"]}",\n'
        '  "emotion_reflected": true,\n'
        '  "safety_risk_mentioned": false,\n'
        '  "risk_factors": [],\n'
        '  "tone_style": "calm"\n'
        "}\n"
        "Use JSON booleans for emotion_reflected and safety_risk_mentioned. "
        "risk_factors may contain only: low_visibility, high_traffic, heavy_occlusion, "
        "close_front_vehicle, night_driving, pedestrian_dense, high_cognitive_load, adverse_weather. "
        "tone_style must be one of: mindful, poetic, practical, calm, reassuring, warm, other."
    )

    # The metrics text mirrors the CSV header fields and ranges
    metrics_text = f"""
### DRIVER STATE
Emotion: {row["emotion"]}
Time of Day: {row["timeofday"]}
Scene: {row["scene"]}
Weather: {row["weather"]}

### ENVIRONMENT & VISIBILITY
Visibility (combined): {row["visibility"]:.2f} → {row["visibility_label"]}
Fog Visibility (↓=worse): {row["fog_visibility"]:.2f}
Brightness: {row["brightness"]:.2f}, Contrast: {row["contrast"]:.2f}, Saturation: {row["saturation"]:.2f}
Occlusion Ratio (↑=risky): {row["occlusion_ratio"]:.2f} ({row["occlusion_ratio_label"]})

### TRAFFIC & OBJECTS
Traffic Density: {row["traffic_density"]:.2f} ({row["traffic_density_label"]})
Vehicle Ratio: {row["vehicle_ratio"]:.2f}, Pedestrian Ratio: {row["pedestrian_ratio"]:.2f}
Vehicle Count: {row["vehicle_count"]}, Pedestrian Count: {row["pedestrian_count"]}
Front Vehicle Distance: {row["front_vehicle_distance_m"]} m
Traffic Light State: {row["traffic_light_state"]}
Traffic Signs Detected: {row["traffic_sign_count"]}

### PARKING & ROAD CONDITIONS
Roadside Parking: {"Yes" if row["has_roadside_parking"] else "No"} ({row["roadside_parking_count"]} vehicles)
Target Object Count: {row["target_total_count"]}, Height Variance: {row["object_height_std"]:.2f}

### RISK FLAGS (for your internal attention)
- High Traffic? {row["traffic_density"] > 0.66}
- Low Visibility? {row["visibility"] < 0.55}
- Heavy Occlusion? {row["occlusion_ratio"] > 0.7}
- Close Front Vehicle? {row["front_vehicle_distance_m"] < 5}
- Night Driving? {row["timeofday"] == "night"}
- Pedestrian Dense? {row["pedestrian_count"] > 3}
- High Cognitive Load? {row["occlusion_ratio"] > 0.7 and row["traffic_density"] > 0.66}
- Adverse Weather? {row["weather"] not in {"clear", "undefined"}}

### RESPONSE LOGIC
1. EMOTION-FIRST POLICY: (Divergent Thinking Mode)
Treat the emotion label not as a trigger for canned responses, but as an invitation to explore the driver’s inner world.
Respond with genuine care, using diverse angles:
- Acknowledge the feeling without judgment
- Reflect on its possible cause (traffic, fatigue, personal stress)
- Vary tone: sometimes quiet, sometimes warm, sometimes gently playful — but always respectful

Never repeat the same phrase twice. Let each response be a unique moment of connection.
Avoid default phrases like:
- "Stay calm"
- "Take a deep breath"
- "You're doing great"
- "Everything is fine"

Instead, find fresh ways to convey the same care.

2. SAFETY OVERRIDE RULE:
   If ANY risk flag is True, include a brief, supportive safety mention.
   Even if the driver is calm, mention the risk briefly and supportively.

3. TONE DIVERSITY:
   Choose a different tone style each time: mindful, poetic, practical, calm, reassuring, warm, or other.
   Avoid repeating the same structure two times in a row.
""".strip()

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": metrics_text},
    ]


# - Combo frequency ratio (0–1, lower = rarer combination of conditions): {row['combo_freq_ratio']:.2f}
# - Rarity score (0–1, higher = more unusual): {row['rarity_score']:.2f}
# - Is rare combo (boolean): {row['is_rare_combo']}

# - Left-right balance (all objects, -1 to 1; 0 = balanced, negative = left-heavy, positive = right-heavy): {row['left_right_balance_all']:.2f}
# - Left-right balance (vehicles only, same range): {row['left_right_balance_vehicle']:.2f}
# - Left-right balance (pedestrians only, same range): {row['left_right_balance_pedestrian']:.2f}


# 处理CSV文件
def process_csv(
    input_csv_path: str,
    output_csv_path: str,
    *,
    model_path: str = DEFAULT_MODEL_PATH,
    tensor_parallel_size: int = 2,
    dtype: str = "bfloat16",
    max_model_len: int = 16384,
    gpu_memory_utilization: float = 0.9,
    enforce_eager: bool = False,
    max_tokens: int = 16384,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 50,
    min_p: float = 0.0,
    seed: int = 42,
    limit: int = None,
):
    # 读取CSV文件
    df = pd.read_csv(input_csv_path)
    if limit is not None and limit > 0:
        df = df.head(limit)

    # 初始化模型
    print("正在初始化模型...")
    model, tokenizer = initialize_model(
        model_path=model_path,
        tensor_parallel_size=tensor_parallel_size,
        dtype=dtype,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=enforce_eager,
    )
    print("模型初始化完成。")

    # 生成描述
    descriptions = []

    # 一次性准备所有 prompts
    all_messages = [build_messages_from_row(row) for _, row in df.iterrows()]
    prompts = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in all_messages
    ]

    # 一次性 generate（vLLM 自动做 continuous batching）
    from vllm import SamplingParams

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        seed=seed,
    )

    outputs = model.generate(prompts, sampling_params, use_tqdm=True)

    for output in outputs:
        content = output.outputs[0].text.strip()
        if "</think>" in content:
            content = content.split("</think>", 1)[1].strip()
        descriptions.append(content)

    df["target"] = descriptions

    os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
    df.to_csv(output_csv_path, index=False)
    print(f"处理完成，结果已保存至 {output_csv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 vLLM 根据 total CSV 中的多模态指标生成 target 文本。"
    )
    parser.add_argument(
        "--data-dir",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="输入/输出 CSV 目录。",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "test", "val"],
        help="按 split 批量处理，默认: train test val。",
    )
    parser.add_argument(
        "--input-template",
        default="{split}_total.csv",
        help="输入文件名模板，可使用 {split}。",
    )
    parser.add_argument(
        "--output-template",
        default="{split}_total_target_v2.csv",
        help="输出文件名模板，可使用 {split}。",
    )
    parser.add_argument("--input-csv", help="单文件输入 CSV。提供后忽略 --splits。")
    parser.add_argument(
        "--output-csv", help="单文件输出 CSV。与 --input-csv 搭配使用。"
    )
    parser.add_argument(
        "--model-path", default=DEFAULT_MODEL_PATH, help="模型路径或 HuggingFace 名称。"
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=2,
        help="vLLM tensor_parallel_size。",
    )
    parser.add_argument("--dtype", default="bfloat16", help="模型 dtype。")
    parser.add_argument(
        "--max-model-len", type=int, default=16384, help="vLLM max_model_len。"
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="vLLM GPU 显存使用比例。",
    )
    parser.add_argument(
        "--enforce-eager", action="store_true", help="启用 vLLM enforce_eager。"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=16384, help="生成最大 token 数。"
    )
    parser.add_argument(
        "--temperature", type=float, default=1.0, help="采样 temperature。"
    )
    parser.add_argument("--top-p", type=float, default=0.95, help="采样 top_p。")
    parser.add_argument("--top-k", type=int, default=50, help="采样 top_k。")
    parser.add_argument("--min-p", type=float, default=0.0, help="采样 min_p。")
    parser.add_argument("--seed", type=int, default=42, help="vLLM 采样随机种子。")
    parser.add_argument(
        "--limit", type=int, default=None, help="最多处理的行数，用于调试；默认不限制。"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    common_kwargs = {
        "model_path": args.model_path,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": args.enforce_eager,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "seed": args.seed,
        "limit": args.limit,
    }

    if args.input_csv:
        if not args.output_csv:
            raise ValueError("使用 --input-csv 时必须提供 --output-csv")
        process_csv(args.input_csv, args.output_csv, **common_kwargs)
        return

    os.makedirs(args.data_dir, exist_ok=True)
    for dataset in args.splits:
        input_csv_path = os.path.join(
            args.data_dir, args.input_template.format(split=dataset)
        )
        output_csv_path = os.path.join(
            args.data_dir, args.output_template.format(split=dataset)
        )

        if os.path.exists(input_csv_path):
            print(f"开始处理 {dataset} 数据集...")
            process_csv(input_csv_path, output_csv_path, **common_kwargs)
            print(f"{dataset} 数据集处理完成。\n")
        else:
            print(f"警告: {input_csv_path} 文件不存在，跳过处理。")


if __name__ == "__main__":
    main()
