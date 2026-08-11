from __future__ import annotations

import json
import os
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import cv2
import math
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import Polygon, Point, LineString
from tqdm import tqdm

DEFAULT_ROOT_DIR = None

VEHICLE_CATEGORIES = {"car", "truck", "bus", "train", "motorcycle", "bicycle"}

PEDESTRIAN_CATEGORIES = {"person", "rider"}

# 类别权重
CLASS_WEIGHTS = {
    "car": 1.0,
    "train": 1.0,
    "truck": 1.1,
    "bus": 1.1,
    "person": 1.3,
    "rider": 1.3,
    "bicycle": 1.2,
    "motorcycle": 1.2,
}


def list_image_filenames(images_dir: str) -> List[str]:
    """列出目录下的图片文件名，按字典序排序。返回文件名，不包含路径。"""
    filenames: List[str] = []
    for entry in os.listdir(images_dir):
        _, ext = os.path.splitext(entry)
        if ext.lower() == ".jpg":
            filenames.append(entry)
    filenames.sort()
    return filenames


def load_label_data(label_json_path: str) -> Optional[Dict]:
    with open(label_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_category_name(category: str) -> str:
    return {"traffic sign": "traffic_sign", "traffic light": "traffic_light"}.get(
        category, category
    )


def compute_vehicle_metrics(label_data, exclude_indices) -> Tuple[int, float]:
    """返回 车辆数量, 车辆 bbox 面积和"""
    objects = label_data.get("frames")[0].get("objects")
    vehicle_count, area_sum = 0, 0.0

    for obj_idx, obj in enumerate(objects):
        # 跳过要排除的车辆
        if obj_idx in set(exclude_indices or []) or "box2d" not in obj:
            continue

        category = _normalize_category_name(obj.get("category", ""))
        # 跳过非检测对象与非车辆
        if category not in VEHICLE_CATEGORIES:
            continue

        box = obj["box2d"]
        x1, y1 = float(box.get("x1", 0.0)), float(box.get("y1", 0.0))
        x2, y2 = float(box.get("x2", 0.0)), float(box.get("y2", 0.0))
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        area = w * h
        if area > 0:
            vehicle_count += 1
            area_sum += area

    return vehicle_count, area_sum


def extract_polygons_from_label_data(
    label_data,
) -> Tuple[List[Polygon], List[Polygon], List[LineString]]:
    """提取多边形数据。返回: (drivable_polygons, alternative_polygons, curb_lines)"""
    drivable_polygons, alternative_polygons, curb_lines = [], [], []

    objects = label_data.get("frames")[0].get("objects")

    for obj in objects:
        category = _normalize_category_name(obj.get("category", ""))

        # 处理area/drivable和area/alternative多边形
        if category in ["area/drivable", "area/alternative"]:
            poly2d = obj.get("poly2d")
            if poly2d and isinstance(poly2d, list) and len(poly2d) >= 3:
                points = [(float(pt[0]), float(pt[1])) for pt in poly2d]
                if len(points) >= 3:
                    polygon = Polygon(points)
                    if polygon.is_valid:
                        if category == "area/drivable":
                            drivable_polygons.append(polygon)
                        else:
                            alternative_polygons.append(polygon)

        # 处理lane/road curb线段
        elif category == "lane/road curb":
            poly2d = obj.get("poly2d")
            if poly2d and isinstance(poly2d, list) and len(poly2d) >= 2:
                points = [(float(pt[0]), float(pt[1])) for pt in poly2d]
                if len(points) >= 2:
                    line = LineString(points)
                    if line.is_valid:
                        curb_lines.append(line)

    return drivable_polygons, alternative_polygons, curb_lines


def create_buffer_zone_from_curbs(
    curb_lines: List[LineString], buffer_width: float = 30.0
) -> List[Polygon]:
    """从路缘线创建缓冲带。"""
    if not curb_lines:
        return []

    buffer_zones = []
    for line in curb_lines:
        try:
            buffer_zone = line.buffer(buffer_width)
            if buffer_zone.is_valid and isinstance(buffer_zone, Polygon):
                buffer_zones.append(buffer_zone)
        except Exception:
            continue

    return buffer_zones


def create_edge_band_from_drivable(
    drivable_polygons: List[Polygon],
    inner_buffer: float = 20.0,
    outer_buffer: float = 40.0,
) -> List[Polygon]:
    """从drivable区域创建边缘带（通过外扩减去内缩）。"""
    if not drivable_polygons:
        return []

    edge_bands = []
    for poly in drivable_polygons:
        try:
            # 外扩
            expanded = poly.buffer(outer_buffer)
            # 内缩
            contracted = poly.buffer(-inner_buffer)

            if expanded.is_valid and contracted.is_valid:
                # 边缘带 = 外扩区域 - 内缩区域
                edge_band = expanded.difference(contracted)
                if edge_band.is_valid:
                    if isinstance(edge_band, Polygon):
                        edge_bands.append(edge_band)
                    elif hasattr(edge_band, "geoms"):
                        # 处理MultiPolygon情况
                        for geom in edge_band.geoms:
                            if isinstance(geom, Polygon) and geom.is_valid:
                                edge_bands.append(geom)
        except Exception:
            continue

    return edge_bands


def get_vehicle_bottom_points(
    vehicle_boxes: List[Dict[str, float]],
) -> List[Tuple[float, float]]:
    """获取车辆框的底边中点。 返回底边中点坐标列表"""
    bottom_points = []
    for box in vehicle_boxes:
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        bottom_points.append(((x1 + x2) / 2.0, max(y1, y2)))

    return bottom_points


def detect_roadside_parking_from_data(
    label_data: Optional[Dict], threshold: int = 2
) -> Tuple[bool, int, List[int]]:
    """检测路边停车。(has_roadside_parking, parking_count, roadside_vehicle_indices)"""

    objects = label_data.get("frames")[0].get("objects")

    # 提取多边形和线段
    drivable_polygons, alternative_polygons, curb_lines = (
        extract_polygons_from_label_data(label_data)
    )

    # 如果没有相关的几何数据，无法进行检测
    if not drivable_polygons and not alternative_polygons and not curb_lines:
        return False, 0, []

    # 收集车辆框及其在objects中的索引
    vehicle_boxes = []
    vehicle_object_indices = []  # 记录车辆对象在objects中的索引
    for obj_idx, obj in enumerate(objects):
        if "box2d" not in obj:
            continue
        category = _normalize_category_name(obj.get("category", ""))
        if category in {"car", "bus", "truck", "motorcycle", "bicycle"}:
            box = obj["box2d"]
            try:
                x1, y1 = float(box.get("x1", 0.0)), float(box.get("y1", 0.0))
                x2, y2 = float(box.get("x2", 0.0)), float(box.get("y2", 0.0))
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                if w > 0 and h > 0:
                    vehicle_boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
                    vehicle_object_indices.append(obj_idx)
            except Exception:
                continue

    if not vehicle_boxes:
        return False, 0, []

    # 获取车辆底边中点
    bottom_points = get_vehicle_bottom_points(vehicle_boxes)

    parking_count = 0
    roadside_vehicle_indices = []

    # 创建检测区域
    detection_zones = []

    # 优先使用curb线创建缓冲带
    if curb_lines:
        buffer_zones = create_buffer_zone_from_curbs(curb_lines, buffer_width=30.0)
        detection_zones.extend(buffer_zones)

    # 使用drivable区域创建边缘带
    if drivable_polygons:
        edge_bands = create_edge_band_from_drivable(
            drivable_polygons, inner_buffer=20.0, outer_buffer=40.0
        )
        detection_zones.extend(edge_bands)

    # 检查每个车辆底部点
    for vehicle_idx, (bottom_x, bottom_y) in enumerate(bottom_points):
        point = Point(bottom_x, bottom_y)
        is_roadside_parked = False

        # 检查是否与alternative多边形交叠
        if alternative_polygons:
            for alt_poly in alternative_polygons:
                try:
                    if alt_poly.contains(point) or alt_poly.intersects(point):
                        is_roadside_parked = True
                        break
                except Exception:
                    continue

        # 检查是否在检测区域内
        if not is_roadside_parked and detection_zones:
            for zone in detection_zones:
                try:
                    if zone.contains(point) or zone.intersects(point):
                        is_roadside_parked = True
                        break
                except Exception:
                    continue

        if is_roadside_parked:
            parking_count += 1
            # 记录在objects中的索引
            roadside_vehicle_indices.append(vehicle_object_indices[vehicle_idx])

    has_roadside_parking = parking_count >= threshold
    return has_roadside_parking, parking_count, roadside_vehicle_indices


def compute_traffic_density(
    *, vehicle_count, vehicle_area_sum, image_area, w_c=0.5, w_a=0.5, N_max=20.0
):
    """计算交通密度相关值。 返回: (count_factor, area_factor, traffic_density, traffic_density_label)"""
    count_factor = 0.0
    if N_max > 0:
        count_factor = min(1.0, max(0.0, float(vehicle_count) / float(N_max)))

    area_factor = 0.0
    if image_area > 0.0:
        area_factor = min(1.0, max(0.0, float(vehicle_area_sum) / float(image_area)))

    traffic_density = w_c * count_factor + w_a * area_factor
    if traffic_density < 0.33:
        label = "low"
    elif traffic_density < 0.66:
        label = "medium"
    else:
        label = "high"

    return count_factor, area_factor, traffic_density, label


def _boolish(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "t"}
    return False


def compute_occlusion_ratio_from_data(
    label_data: Optional[Dict],
    image_area: float,
    exclude_indices: Optional[List[int]] = None,
) -> float:
    """根据对象级受损分数与权重，计算图像级 occlusion_ratio。

    Args:
        label_data: JSON标签数据
        image_area: 图像面积
        exclude_indices: 要排除的对象索引列表（通常是路边停车车辆）
    """
    if image_area <= 0.0 or label_data is None:
        return 0.0

    frames = label_data.get("frames", [])
    if not frames:
        return 0.0

    objects = frames[0].get("objects", [])
    exclude_set = set(exclude_indices or [])

    # 权重/参数
    w_trunc, w_occ, bonus, k_size = 0.5, 0.7, 0.3, 1.0

    weighted_sum, weight_sum = 0.0, 0.0

    for obj_idx, obj in enumerate(objects):
        # 跳过要排除的车辆
        if "box2d" not in obj or obj_idx in exclude_set:
            continue
        category = _normalize_category_name(obj.get("category", ""))
        if category not in CLASS_WEIGHTS:
            continue

        box = obj["box2d"]
        x1, y1 = float(box.get("x1", 0.0)), float(box.get("y1", 0.0))
        x2, y2 = float(box.get("x2", 0.0)), float(box.get("y2", 0.0))
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        bbox_area = w * h
        if bbox_area <= 0.0:
            continue

        obj_attrs = obj.get("attributes", {})
        is_trunc = _boolish(obj_attrs.get("truncated", False))
        is_occ = _boolish(obj_attrs.get("occluded", False))

        # 对象级受损分数 s_i
        if not is_trunc and not is_occ:
            s_i = 0.0
        elif is_trunc and not is_occ:
            s_i = w_trunc
        elif is_occ and not is_trunc:
            s_i = w_occ
        else:
            s_i = min(1.0, max(w_occ, w_trunc) + bonus)

        # 面积权重 w_area 与类别权重 w_class
        w_area = min(1.0, math.sqrt(bbox_area / image_area) * k_size)
        w_class = CLASS_WEIGHTS.get(category, 1.0)
        w_i = w_area * w_class
        if w_i <= 0.0:
            continue

        weighted_sum += w_i * s_i
        weight_sum += w_i

    if weight_sum <= 0.0:
        return 0.0
    return weighted_sum / weight_sum


def label_occlusion_ratio(ratio: float) -> str:
    if ratio is None:
        return "none"
    r = max(0.0, min(1.0, float(ratio)))
    if r < 0.10:
        return "none"
    if r < 0.30:
        return "slight"
    if r < 0.50:
        return "moderate"
    if r < 0.70:
        return "high"
    return "extreme"


def compute_dark_channel_prior_visibility(
    image_path: str, patch_size: int = 15
) -> float:
    """基于暗通道先验估计雾对可见度的影响，返回 [0,1] 的可见度分数。 f = 1 - mean(dark_channel)/255"""
    try:
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            return 0.0
        # 避免巨图过慢：按最长边限制到 1280
        h, w = bgr.shape[:2]
        max_side = max(h, w)
        if max_side > 1280:
            scale = 1280.0 / max_side
            bgr = cv2.resize(
                bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
            )

        # 归一化到 [0,255] 后取每像素 RGB 最小通道
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        min_channel = np.min(rgb, axis=2)

        # 最小滤波近似暗通道（使用矩形核）
        k = max(3, patch_size // 2 * 2 + 1)  # 确保奇数
        dark = cv2.erode(min_channel, np.ones((k, k), np.uint8))
        mean_dark = float(np.mean(dark))
        fog_visibility = 1.0 - (mean_dark / 255.0)
        return float(np.clip(fog_visibility, 0.0, 1.0))
    except Exception:
        return 0.0


def compute_image_visibility_components(
    image_path: str,
) -> Tuple[float, float, float, float, float]:
    """计算图像级可见性四项指标与融合值，均归一化到 [0,1]。

    返回: (b, c, s, f, visibility_image)
    """
    try:
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            return 0.0, 0.0, 0.0, 0.0, 0.0

        # 灰度亮度与对比度
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        b = float(np.mean(gray) / 255.0)
        c = float(np.std(gray) / 128.0)
        b = float(np.clip(b, 0.0, 1.0))
        c = float(np.clip(c, 0.0, 1.0))

        # 饱和度
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        s_channel = hsv[:, :, 1]
        s = float(np.mean(s_channel) / 255.0)
        s = float(np.clip(s, 0.0, 1.0))

        # 雾可见度（暗通道先验）
        f = compute_dark_channel_prior_visibility(image_path)

        # 加权融合
        visibility_image = 0.3 * b + 0.3 * c + 0.2 * s + 0.2 * f
        visibility_image = float(np.clip(visibility_image, 0.0, 1.0))
        return b, c, s, f, visibility_image
    except Exception:
        return 0.0, 0.0, 0.0, 0.0, 0.0


def compute_meta_visibility(
    weather: Optional[str], timeofday: Optional[str]
) -> Tuple[float, float, float]:
    """根据天气与时间元信息计算 meta 可见性与其分量。返回: (weather_score, time_factor, visibility_meta)"""
    weather_score_map = {
        "clear": 1.0,
        "partly cloudy": 0.9,
        "partly_cloudy": 0.9,
        "overcast": 0.85,
        "rainy": 0.6,
        "snowy": 0.5,
        "foggy": 0.4,
        "undefined": 0.75,
        None: 0.75,
    }

    time_factor_map = {
        "daytime": 1.0,
        "dawn/dusk": 0.85,
        "dawn_dusk": 0.85,
        "dawn": 0.85,
        "dusk": 0.85,
        "night": 0.7,
        "undefined": 0.8,
        None: 0.8,
    }

    w_score = (
        float(
            weather_score_map.get(
                (weather or "").lower(),
                weather_score_map[weather if weather in weather_score_map else None],
            )
        )
        if weather
        else weather_score_map[None]
    )
    t_factor = (
        float(
            time_factor_map.get(
                (timeofday or "").lower(),
                time_factor_map[timeofday if timeofday in time_factor_map else None],
            )
        )
        if timeofday
        else time_factor_map[None]
    )
    visibility_meta = w_score * t_factor
    return w_score, t_factor, float(np.clip(visibility_meta, 0.0, 1.0))


def choose_visibility_alpha(weather: Optional[str], timeofday: Optional[str]) -> float:
    """根据元信息可用性选择融合权重 α。

    - 两者都有效: 0.65
    - 仅有其一有效或任一为 'undefined': 0.4
    - 全缺失/均为 'undefined': 0.0
    """

    def defined(x: Optional[str]) -> bool:
        if x is None:
            return False
        v = x.strip().lower()
        return v not in {"", "undefined", "none", "unknown"}

    w_ok, t_ok = defined(weather), defined(timeofday)

    if w_ok and t_ok:
        return 0.65
    if w_ok or t_ok:
        return 0.40
    return 0.0


def label_visibility(value: float) -> str:
    v = float(np.clip(value if value is not None else 0.0, 0.0, 1.0))
    if v >= 0.85:
        return "Excellent"
    if v >= 0.70:
        return "Good"
    if v >= 0.55:
        return "Moderate"
    if v >= 0.40:
        return "Poor"
    return "Very poor"


def analyze_traffic_lights_from_data(
    label_data: Optional[Dict], image_width: float, image_height: float
) -> Tuple[str, Dict[str, int]]:
    """筛选并统计交通信号灯状态与计数。

    筛选规则：
    - 位置优先：中心 x ∈ [0.3W,0.7W] 且 中心 y < 0.5H（先过滤区域）
    - 候选依据 bbox 存在且类别为 traffic_light
    优先级（排序）：
    - 距离优先：bbox 面积大者优先
    - 遮挡优先：occluded=False 优先（作为二级排序）
    返回 (选中状态, 各颜色计数)
    """
    counts = {"red": 0, "green": 0, "yellow": 0, "unknown": 0}
    if image_width <= 0 or image_height <= 0 or label_data is None:
        return "unknown", counts

    objects = label_data.get("frames")[0].get("objects")

    candidates = []
    for obj in objects:
        if "box2d" not in obj:
            continue
        category = _normalize_category_name(obj.get("category", ""))
        if category != "traffic_light":
            continue

        box = obj.get("box2d", {})
        try:
            x1, y1 = float(box.get("x1", 0.0)), float(box.get("y1", 0.0))
            x2, y2 = float(box.get("x2", 0.0)), float(box.get("y2", 0.0))
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0 or h <= 0:
                continue
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
        except Exception:
            continue

        # 位置筛选
        if not (
            0.3 * image_width <= cx <= 0.7 * image_width and cy < 0.5 * image_height
        ):
            continue

        obj_attrs = obj.get("attributes", {})
        raw_color = (obj_attrs.get("trafficLightColor") or "").strip().lower()
        color_map = {"amber": "yellow", "y": "yellow", "r": "red", "g": "green"}
        color = color_map.get(
            raw_color,
            raw_color if raw_color in {"red", "green", "yellow"} else "unknown",
        )
        counts[color] = counts.get(color, 0) + 1

        occluded = _boolish(obj_attrs.get("occluded", False))
        area = w * h
        color_priority = {"red": 3, "yellow": 2, "green": 1}.get(color, 0)
        candidates.append(
            {
                "color": color,
                "occluded": occluded,
                "area": area,
                "color_priority": color_priority,
            }
        )

    if not candidates:
        return "unknown", counts

    # 位置已过滤；距离优先（面积大），遮挡作为次级（未遮挡优先）
    candidates.sort(key=lambda x: (-x["area"], x["occluded"]))
    return candidates[0]["color"], counts


def count_traffic_signs_from_data(label_data: Optional[Dict]) -> int:
    """统计 traffic_sign 的检测个数（仅含 box2d 的对象）。"""
    count = 0
    for obj in label_data.get("frames")[0].get("objects"):
        if "box2d" not in obj:
            continue
        category = _normalize_category_name(obj.get("category", ""))
        if category == "traffic_sign":
            count += 1
    return count


def compute_target_type_ratio_from_data(
    label_data: Optional[Dict], exclude_indices: Optional[List[int]] = None
) -> Tuple[float, float, int, int, int]:
    """计算目标类型比例及计数。

    Args:
        label_data: JSON标签数据
        exclude_indices: 要排除的对象索引列表（通常是路边停车车辆）

    返回:
      (vehicle_ratio, pedestrian_ratio, vehicle_count, pedestrian_count, total)
    """
    vehicle_count, pedestrian_count = 0, 0

    for obj_idx, obj in enumerate(label_data.get("frames")[0].get("objects")):
        # 跳过要排除的车辆
        if "box2d" not in obj or obj_idx in set(exclude_indices or []):
            continue
        category = _normalize_category_name(obj.get("category", ""))
        if category.startswith("area/") or category.startswith("lane/"):
            continue
        if category in VEHICLE_CATEGORIES:
            vehicle_count += 1
        elif category in PEDESTRIAN_CATEGORIES:
            pedestrian_count += 1

    total = vehicle_count + pedestrian_count
    if total <= 0:
        return 0.0, 0.0, vehicle_count, pedestrian_count, total

    vehicle_ratio = vehicle_count / float(total)
    pedestrian_ratio = pedestrian_count / float(total)
    return (
        float(vehicle_ratio),
        float(pedestrian_ratio),
        vehicle_count,
        pedestrian_count,
        total,
    )


def _combo_key_from_attrs(
    attrs: Dict[str, Optional[str]],
) -> Optional[Tuple[str, str, str]]:
    """从 attributes 中生成 (timeofday, weather, scene) 的组合 key，若含 undefined/缺失则返回 None。"""
    t = attrs.get("timeofday")
    w = attrs.get("weather")
    s = attrs.get("scene")
    if t == "undefined" or w == "undefined" or s == "undefined":
        return None
    return t, w, s


def compute_combo_frequencies(image_filenames: List[str], labels_dir: str):
    """统计本分割内 (timeofday, weather, scene) 组合频次和有效总数（忽略 undefined）。"""
    counts: Dict[Tuple[str, str, str], int] = {}
    total_valid = 0
    for image_filename in image_filenames:
        base_name, _ = os.path.splitext(image_filename)
        label_path = os.path.join(labels_dir, f"{base_name}.json")
        with open(label_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            attrs = data.get("attributes")
        key = _combo_key_from_attrs(attrs)
        if key is None:
            continue
        counts[key] = counts.get(key, 0) + 1
        total_valid += 1
    return counts, total_valid


def compute_left_right_balances_from_data(
    label_data: Optional[Dict], image_width: float
) -> Tuple[float, float, float]:
    """计算左右平衡度（总计、车辆、行人）。

    返回: (balance_all, balance_vehicle, balance_pedestrian)
    balance = |left - right| / total，若 total=0 则返回 0.0
    """
    left_all = right_all = 0
    left_vehicle = right_vehicle = 0
    left_ped = right_ped = 0
    mid_x = image_width / 2.0

    for obj in label_data.get("frames")[0].get("objects"):
        if "box2d" not in obj:
            continue
        category = _normalize_category_name(obj.get("category", ""))
        if category.startswith("area/") or category.startswith("lane/"):
            continue
        box = obj.get("box2d", {})
        try:
            x1, y1 = float(box.get("x1", 0.0)), float(box.get("y1", 0.0))
            x2, y2 = float(box.get("x2", 0.0)), float(box.get("y2", 0.0))
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0 or h <= 0:
                continue
            cx = x1 + w / 2.0
        except Exception:
            continue

        is_left = cx < mid_x

        # overall
        if is_left:
            left_all += 1
        else:
            right_all += 1

        # vehicles
        if category in VEHICLE_CATEGORIES:
            if is_left:
                left_vehicle += 1
            else:
                right_vehicle += 1

        # pedestrians
        if category in PEDESTRIAN_CATEGORIES:
            if is_left:
                left_ped += 1
            else:
                right_ped += 1

    def balance(left: int, right: int) -> float:
        total = left + right
        if total <= 0:
            return 0.0
        return float(abs(left - right) / float(total))

    return (
        balance(left_all, right_all),
        balance(left_vehicle, right_vehicle),
        balance(left_ped, right_ped),
    )


def compute_object_height_stats_from_data(
    label_data: Optional[Dict],
    image_height: float,
) -> Tuple[float, float, float, int]:
    """计算目标高度的均值/方差/标准差（基于归一化高度），以及样本数。

    - 仅统计含 box2d 的检测目标（排除 area/* 与 lane/*）。
    - 高度归一化 h_norm = h / H_img，范围裁剪到 [0,1]。
    返回: (mean, variance, std, count)
    """
    heights: List[float] = []
    for obj in label_data.get("frames")[0].get("objects"):
        if "box2d" not in obj:
            continue
        category = _normalize_category_name(obj.get("category", ""))
        if category.startswith("area/") or category.startswith("lane/"):
            continue
        box = obj.get("box2d", {})
        try:
            y1 = float(box.get("y1", 0.0))
            y2 = float(box.get("y2", 0.0))
            h = max(0.0, y2 - y1)
            if h <= 0:
                continue
            h_norm = float(np.clip(h / float(image_height), 0.0, 1.0))
            heights.append(h_norm)
        except Exception:
            continue

    n = len(heights)
    if n == 0:
        return 0.0, 0.0, 0.0, 0
    mean_val = float(np.mean(heights))
    var_val = float(np.var(heights))
    std_val = float(np.sqrt(var_val))
    return mean_val, var_val, std_val, n


def estimate_front_vehicle_distance_from_data(
    label_data,
    image_height,
    *,
    v0=360.0,
    fy=750.0,
    h_cam=1.4,
    max_distance_m=200.0,
    exclude_indices=None,
) -> Optional[float]:
    """基于针孔模型估计前车距离（米）。

    Args:
        label_data: JSON标签数据
        image_height: 图像高度
        v0, fy, h_cam, max_distance_m: 针孔模型参数
        exclude_indices: 要排除的对象索引列表（通常是路边停车车辆）

    Z ≈ fy * h_cam / (y_b - v0)
    排序优先级：y_b 更大优先，其次 bbox 高度更大优先，最后 occluded False 优先。
    若无候选或参数非法返回 None。
    """
    objects = label_data.get("frames")[0].get("objects")
    candidates: List[Dict[str, object]] = []

    for obj_idx, obj in enumerate(objects):
        # 跳过要排除的车辆
        if "box2d" not in obj or obj_idx in set(exclude_indices or []):
            continue

        if _normalize_category_name(obj.get("category", "")) not in VEHICLE_CATEGORIES:
            continue
        box = obj.get("box2d", {})
        y1, y2 = float(box.get("y1", 0.0)), float(box.get("y2", 0.0))
        h = max(0.0, y2 - y1)
        if h <= 0:
            continue
        y_b = y2  # 底边 y
        # 筛除在地平线之上或无效的
        if y_b <= v0 or y_b > image_height + 1:
            continue
        occluded = _boolish(obj.get("attributes", {}).get("occluded", False))

        candidates.append({"y_b": y_b, "h": h, "occluded": occluded})

    if not candidates:
        return None

    # 排序：y_b 大优先，其次 h 大，最后未遮挡优先
    candidates.sort(
        key=lambda c: (-float(c["y_b"]), -float(c["h"]), bool(c["occluded"]))
    )
    best = candidates[0]
    denom = float(best["y_b"]) - v0
    if denom <= 1e-6:
        return None
    Z = (fy * h_cam) / denom
    if Z < 0 or not np.isfinite(Z):
        return None
    return float(np.clip(Z, 0.0, max_distance_m))


def build_split_dataframe(
    images_dir, labels_dir, split_name=None, max_workers=None, limit=None
) -> pd.DataFrame:
    """构建 DataFrame"""
    image_filenames = list_image_filenames(images_dir)
    if limit is not None and limit > 0:
        image_filenames = image_filenames[:limit]

    # 预统计组合频次（用于 rarity_score）
    combo_counts, combo_total_valid = compute_combo_frequencies(
        image_filenames, labels_dir
    )

    # 并发度：IO 密集型，适当放大线程数
    if max_workers is None:
        cpu_count = os.cpu_count() or 4
        max_workers = min(32, cpu_count * 5)

    rows: List[Optional[Dict[str, object]]] = [None] * len(image_filenames)

    def worker(idx: int, image_filename: str) -> None:
        base_name, _ = os.path.splitext(image_filename)
        label_path = os.path.join(labels_dir, f"{base_name}.json")
        image_path = os.path.join(images_dir, image_filename)

        # 统一读取JSON数据
        label_data = load_label_data(label_path)

        # 读取属性
        attrs = label_data.get("attributes")

        # 图片面积
        with Image.open(image_path) as im:
            width, height = im.size
        image_area = float(width * height) if width and height else 0.0

        # 先进行路边停车检测，获取要排除的车辆索引
        has_roadside_parking, roadside_parking_count, roadside_vehicle_indices = (
            detect_roadside_parking_from_data(label_data, threshold=2)
        )

        # 计算车辆数量与面积和（排除路边停车车辆）
        vehicle_count, vehicle_area_sum = compute_vehicle_metrics(
            label_data, exclude_indices=roadside_vehicle_indices
        )

        # 因子计算
        count_factor, area_factor, traffic_density, traffic_density_label = (
            compute_traffic_density(
                vehicle_count=vehicle_count,
                vehicle_area_sum=vehicle_area_sum,
                image_area=image_area,
                w_c=0.5,
                w_a=0.5,
                N_max=20.0,
            )
        )

        # 图像级可见性受损 occlusion_ratio（排除路边停车车辆）
        occlusion_ratio = compute_occlusion_ratio_from_data(
            label_data, image_area, exclude_indices=roadside_vehicle_indices
        )
        occlusion_ratio_label = label_occlusion_ratio(occlusion_ratio)

        # 可见性四项与融合
        b, c, s, f, visibility_image = compute_image_visibility_components(image_path)
        # 元信息可见性
        weather_val = attrs.get("weather")
        time_val = attrs.get("timeofday")
        weather_score, time_factor, visibility_meta = compute_meta_visibility(
            weather_val, time_val
        )
        # 动态权重 α
        alpha = choose_visibility_alpha(weather_val, time_val)
        visibility = float(
            np.clip(
                alpha * visibility_meta + (1.0 - alpha) * visibility_image, 0.0, 1.0
            )
        )
        visibility_label = label_visibility(visibility)

        # 交通灯分析（不排除路边停车）
        tl_state, tl_counts = analyze_traffic_lights_from_data(
            label_data, width if image_area else 0.0, height if image_area else 0.0
        )
        traffic_sign_count = count_traffic_signs_from_data(label_data)
        # 目标比例计算（排除路边停车车辆）
        vehicle_ratio, pedestrian_ratio, vehicle_n, pedestrian_n, total_targets = (
            compute_target_type_ratio_from_data(
                label_data, exclude_indices=roadside_vehicle_indices
            )
        )
        # 左右平衡计算（不排除路边停车）
        balance_all, balance_vehicle, balance_pedestrian = (
            compute_left_right_balances_from_data(
                label_data, width if image_area else 0.0
            )
        )
        h_mean, h_var, h_std, h_n = compute_object_height_stats_from_data(
            label_data, height if image_area else 0.0
        )
        # 前车距离计算（排除路边停车车辆）
        front_vehicle_distance = estimate_front_vehicle_distance_from_data(
            label_data,
            height if image_area else 0.0,
            exclude_indices=roadside_vehicle_indices,
        )

        # 稀有组合分数（忽略 undefined）
        key = _combo_key_from_attrs(
            {
                "timeofday": attrs.get("timeofday"),
                "weather": attrs.get("weather"),
                "scene": attrs.get("scene"),
            }
        )
        if key is not None and combo_total_valid > 0:
            freq_ratio = combo_counts.get(key, 0) / float(combo_total_valid)
            rarity_score = float(np.clip(1.0 - freq_ratio, 0.0, 1.0))
            is_rare_combo = freq_ratio < 0.05
        else:
            freq_ratio, rarity_score, is_rare_combo = 0.0, 0.0, False

        rows[idx] = {
            "photo_filename": image_filename,
            "scene": attrs.get("scene"),
            "weather": attrs.get("weather"),
            "timeofday": attrs.get("timeofday"),
            "count_factor": round(count_factor, 6),
            "area_factor": round(area_factor, 6),
            "traffic_density": round(traffic_density, 6),
            "traffic_density_label": traffic_density_label,
            "occlusion_ratio": round(occlusion_ratio, 6),
            "occlusion_ratio_label": occlusion_ratio_label,
            "brightness": round(b, 6),
            "contrast": round(c, 6),
            "saturation": round(s, 6),
            "fog_visibility": round(f, 6),
            "visibility_image": round(visibility_image, 6),
            "weather_score": round(weather_score, 6),
            "time_factor": round(time_factor, 6),
            "visibility_meta": round(visibility_meta, 6),
            "visibility": round(visibility, 6),
            "visibility_alpha": round(alpha, 6),
            "visibility_label": visibility_label,
            "traffic_light_state": tl_state,
            "traffic_light_counts": tl_counts,
            "traffic_sign_count": int(traffic_sign_count),
            "vehicle_ratio": round(vehicle_ratio, 6),
            "pedestrian_ratio": round(pedestrian_ratio, 6),
            "vehicle_count": int(vehicle_n),
            "pedestrian_count": int(pedestrian_n),
            "target_total_count": int(total_targets),
            "combo_freq_ratio": round(freq_ratio, 6),
            "rarity_score": round(rarity_score, 6),
            "is_rare_combo": bool(is_rare_combo),
            "left_right_balance_all": round(balance_all, 6),
            "left_right_balance_vehicle": round(balance_vehicle, 6),
            "left_right_balance_pedestrian": round(balance_pedestrian, 6),
            "object_height_std": round(h_std, 6),
            "front_vehicle_distance_m": (
                None
                if front_vehicle_distance is None
                else round(front_vehicle_distance, 3)
            ),
            "has_roadside_parking": bool(has_roadside_parking),
            "roadside_parking_count": int(roadside_parking_count),
        }

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(worker, idx, image_filename)
            for idx, image_filename in enumerate(image_filenames)
        ]

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"Processing {split_name}",
            unit="img",
        ):
            future.result()

    df = pd.DataFrame(
        rows,
        columns=[
            "photo_filename",
            "scene",
            "weather",
            "timeofday",
            "count_factor",
            "area_factor",
            "traffic_density",
            "traffic_density_label",
            "occlusion_ratio",
            "occlusion_ratio_label",
            "brightness",
            "contrast",
            "saturation",
            "fog_visibility",
            "visibility_image",
            "weather_score",
            "time_factor",
            "visibility_meta",
            "visibility",
            "visibility_alpha",
            "visibility_label",
            "traffic_light_state",
            "traffic_light_counts",
            "traffic_sign_count",
            "vehicle_ratio",
            "pedestrian_ratio",
            "vehicle_count",
            "pedestrian_count",
            "target_total_count",
            "combo_freq_ratio",
            "rarity_score",
            "is_rare_combo",
            "left_right_balance_all",
            "left_right_balance_vehicle",
            "left_right_balance_pedestrian",
            "object_height_std",
            "front_vehicle_distance_m",
            "has_roadside_parking",
            "roadside_parking_count",
        ],
    )
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从 BDD100K 图片和标签中提取数据集图像侧特征，生成 *_photo.csv。"
    )
    parser.add_argument(
        "--root-dir",
        default=DEFAULT_ROOT_DIR,
        help="预处理后的 BDD100K 根目录；未指定 --images-dir/--labels-dir 时必须提供。",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="CSV 输出目录，默认: 当前脚本目录",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test", "train"],
        choices=["train", "val", "test"],
        help="要处理的数据集划分，默认: val test train",
    )
    parser.add_argument(
        "--images-dir",
        help="自定义图片目录。仅处理一个 split 时使用，会覆盖 --root-dir 推导路径。",
    )
    parser.add_argument(
        "--labels-dir",
        help="自定义标签 JSON 目录。仅处理一个 split 时使用，会覆盖 --root-dir 推导路径。",
    )
    parser.add_argument(
        "--output-template",
        default="{split}_photo.csv",
        help="输出文件名模板，可使用 {split}，默认: %(default)s",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="并发线程数，默认按 CPU 自动设置。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="每个 split 最多处理的图片数，用于调试；默认不限制。",
    )
    return parser.parse_args()


def resolve_split_dirs(root: str, split: str) -> Tuple[str, str]:
    return (
        os.path.join(root, "images", "100k", split),
        os.path.join(root, "labels_per_image", split),
    )


def main() -> None:
    args = parse_args()

    if (args.images_dir or args.labels_dir) and len(args.splits) != 1:
        raise ValueError("--images-dir/--labels-dir 只能在处理单个 split 时使用")
    if bool(args.images_dir) != bool(args.labels_dir):
        raise ValueError("--images-dir 和 --labels-dir 必须同时提供")
    if not args.images_dir and not args.root_dir:
        raise ValueError(
            "请通过 --root-dir 或 --images-dir/--labels-dir 指定 BDD100K 数据路径"
        )

    os.makedirs(args.output_dir, exist_ok=True)

    for split in args.splits:
        if args.images_dir and args.labels_dir:
            images_dir = args.images_dir
            labels_dir = args.labels_dir
        else:
            images_dir, labels_dir = resolve_split_dirs(args.root_dir, split)

        if not os.path.isdir(images_dir):
            print(f"[{split}] 图片目录不存在，跳过: {images_dir}")
            continue
        if not os.path.isdir(labels_dir):
            print(f"[{split}] 标签目录不存在，跳过: {labels_dir}")
            continue

        csv_path = os.path.join(
            args.output_dir, args.output_template.format(split=split)
        )
        df = build_split_dataframe(
            images_dir,
            labels_dir,
            split_name=split,
            max_workers=args.max_workers,
            limit=args.limit,
        )
        df.to_csv(csv_path, index=False, encoding="utf-8")

        print(f"[{split}] images: {len(df):,} -> saved: {csv_path}")


if __name__ == "__main__":
    main()
