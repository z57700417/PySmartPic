"""
多角度融合识别模块
实现多张图片结果的空间聚类与字符级智能融合
"""

from difflib import SequenceMatcher
from typing import List, Dict, Any, Tuple, Optional
from collections import defaultdict
from loguru import logger
import numpy as np


class MultiAngleFusion:
    """多角度融合识别器"""

    # 常见 OCR 字符混淆等价类,字符级投票时会合并计算
    CONFUSION_GROUPS = [
        {"0", "O", "o", "Q", "D"},
        {"1", "I", "i", "l", "L"},
        {"2", "Z", "z"},
        {"4", "A"},
        {"5", "S", "s"},
        {"6", "G"},
        {"8", "B"},
        {"9", "g", "q"},
    ]

    def __init__(self, config: dict):
        """
        初始化多角度融合器

        Args:
            config: 多角度融合配置字典
        """
        self.config = config
        self.fusion_method = config.get("fusion_method", "voting")
        self.min_images = config.get("min_images", 2)
        self.max_images = config.get("max_images", 10)
        self.alignment_method = config.get("alignment_method", "hybrid")
        self.return_alternatives = config.get("return_alternatives", True)
        self.alternative_threshold = config.get("alternative_threshold", 0.85)

        # 新增融合参数
        self.spatial_threshold = config.get("spatial_threshold", 0.15)
        self.enable_char_vote = config.get("enable_char_vote", True)
        self.enable_outlier_filter = config.get("enable_outlier_filter", True)
        self.min_line_confidence = config.get("min_line_confidence", 0.3)
        self.min_line_length = config.get("min_line_length", 1)
        self.max_line_length = config.get("max_line_length", 30)

    def fuse_results(self, recognition_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        融合多个识别结果

        Args:
            recognition_results: 多个图片的识别结果列表

        Returns:
            融合后的结果
        """
        if not recognition_results:
            return {"success": False, "error": "无识别结果可融合"}

        if len(recognition_results) < self.min_images:
            logger.warning(f"图片数量不足({len(recognition_results)}),建议至少{self.min_images}张")

        if len(recognition_results) > self.max_images:
            logger.warning(f"图片数量过多({len(recognition_results)}),将只使用前{self.max_images}张")
            recognition_results = recognition_results[:self.max_images]

        # 剔除异常结果,避免脏数据污染融合
        if self.enable_outlier_filter:
            recognition_results = self._filter_results(recognition_results)

        # 提取所有识别的文字
        all_texts = []
        for idx, result in enumerate(recognition_results):
            if result.get("success", False):
                for item in result.get("results", []):
                    all_texts.append({
                        "text": item.get("text", ""),
                        "confidence": item.get("confidence", 0),
                        "source_index": idx
                    })

        if not all_texts:
            return {"success": False, "error": "所有图片识别失败或均被过滤"}

        # 全局文本级融合(用于返回 merged_text / alternatives)
        if self.fusion_method == "voting":
            merged_text, confidence, alternatives = self._voting_fusion(all_texts)
        elif self.fusion_method == "weighted":
            merged_text, confidence, alternatives = self._weighted_fusion(all_texts)
        elif self.fusion_method == "smart":
            merged_text, confidence, alternatives = self._smart_fusion(all_texts)
        elif self.fusion_method == "merge":
            merged_text, confidence, alternatives = self._merge_fusion(all_texts)
        else:
            logger.error(f"不支持的融合方法: {self.fusion_method}")
            return {"success": False, "error": f"不支持的融合方法: {self.fusion_method}"}

        # 基于空间聚类的行级融合
        fused_lines = self._fuse_lines_spatial(recognition_results)

        result = {
            "success": True,
            "merged_text": merged_text,
            "confidence": confidence,
            "total_merged_texts": len(merged_text.split()),
            "total_lines": len(fused_lines),
            "lines": fused_lines,
            "source_count": len(recognition_results),
            "individual_results": recognition_results,
            "fusion_method": self.fusion_method
        }

        if self.return_alternatives and alternatives:
            result["alternatives"] = alternatives

        return result

    def _filter_results(self, recognition_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        过滤低质量识别结果,减少异常帧对融合的污染
        """
        filtered = []
        for idx, result in enumerate(recognition_results):
            if not result.get("success", False):
                logger.debug(f"图片{idx+1}识别失败,跳过")
                continue

            original_lines = result.get("lines", [])
            if not original_lines:
                continue

            clean_lines = []
            for line in original_lines:
                text = str(line.get("text", "")).strip()
                confidence = float(line.get("confidence", 0) or 0)
                length = len(text.replace(" ", ""))

                if confidence < self.min_line_confidence:
                    logger.debug(f"图片{idx+1} 低置信度行过滤: '{text}' ({confidence:.2f})")
                    continue
                if not (self.min_line_length <= length <= self.max_line_length):
                    logger.debug(f"图片{idx+1} 异常长度过滤: '{text}' (长度: {length})")
                    continue

                clean_lines.append(line)

            if clean_lines:
                new_result = dict(result)
                new_result["lines"] = clean_lines
                filtered.append(new_result)
            else:
                logger.debug(f"图片{idx+1} 过滤后无有效行")

        return filtered

    def _voting_fusion(self, all_texts: List[Dict[str, Any]]) -> Tuple[str, float, List[Dict]]:
        """
        投票融合:选择出现频率最高的文字
        """
        text_stats = defaultdict(lambda: {"count": 0, "confidences": []})

        for item in all_texts:
            text = item["text"]
            confidence = item["confidence"]
            text_stats[text]["count"] += 1
            text_stats[text]["confidences"].append(confidence)

        scored_texts = []
        total_count = len(all_texts)

        for text, stats in text_stats.items():
            count = stats["count"]
            avg_confidence = np.mean(stats["confidences"])
            frequency = count / total_count
            length_weight = min(len(text) / 3, 1.5)
            score = frequency * avg_confidence * length_weight

            scored_texts.append({
                "text": text,
                "score": score,
                "count": count,
                "frequency": frequency,
                "avg_confidence": avg_confidence
            })

        scored_texts.sort(key=lambda x: x["score"], reverse=True)

        if not scored_texts:
            return "", 0.0, []

        best = scored_texts[0]
        merged_text = best["text"]
        confidence = best["avg_confidence"]

        alternatives = []
        for item in scored_texts[1:]:
            if item["score"] >= best["score"] * self.alternative_threshold:
                alternatives.append({
                    "text": item["text"],
                    "score": item["score"],
                    "confidence": item["avg_confidence"]
                })

        logger.info(f"投票融合: {merged_text} (得分: {best['score']:.3f}, 频率: {best['frequency']:.2f})")
        return merged_text, confidence, alternatives

    def _weighted_fusion(self, all_texts: List[Dict[str, Any]]) -> Tuple[str, float, List[Dict]]:
        """
        加权融合:根据置信度加权
        """
        text_weights = defaultdict(lambda: {"total_weight": 0, "confidences": []})

        for item in all_texts:
            text = item["text"]
            confidence = item["confidence"]
            text_weights[text]["total_weight"] += confidence
            text_weights[text]["confidences"].append(confidence)

        scored_texts = []
        for text, weights in text_weights.items():
            total_weight = weights["total_weight"]
            avg_confidence = np.mean(weights["confidences"])
            scored_texts.append({
                "text": text,
                "score": total_weight,
                "avg_confidence": avg_confidence
            })

        scored_texts.sort(key=lambda x: x["score"], reverse=True)

        if not scored_texts:
            return "", 0.0, []

        best = scored_texts[0]
        merged_text = best["text"]
        confidence = best["avg_confidence"]

        alternatives = []
        for item in scored_texts[1:]:
            if item["score"] >= best["score"] * self.alternative_threshold:
                alternatives.append({
                    "text": item["text"],
                    "score": item["score"],
                    "confidence": item["avg_confidence"]
                })

        logger.info(f"加权融合: {merged_text} (总权重: {best['score']:.3f})")
        return merged_text, confidence, alternatives

    def _smart_fusion(self, all_texts: List[Dict[str, Any]]) -> Tuple[str, float, List[Dict]]:
        """
        智能融合:选择最高置信度的结果
        """
        sorted_texts = sorted(all_texts, key=lambda x: x["confidence"], reverse=True)

        if not sorted_texts:
            return "", 0.0, []

        best = sorted_texts[0]
        merged_text = best["text"]
        confidence = best["confidence"]

        alternatives = []
        seen_texts = {merged_text}

        for item in sorted_texts[1:]:
            text = item["text"]
            if text not in seen_texts and item["confidence"] >= confidence * self.alternative_threshold:
                alternatives.append({
                    "text": text,
                    "confidence": item["confidence"]
                })
                seen_texts.add(text)

        logger.info(f"智能融合: {merged_text} (置信度: {confidence:.3f})")
        return merged_text, confidence, alternatives

    def _merge_fusion(self, all_texts: List[Dict[str, Any]]) -> Tuple[str, float, List[Dict]]:
        """
        合并融合:合并所有不重复的文字
        """
        unique_texts = {}

        for item in all_texts:
            text = item["text"]
            confidence = item["confidence"]
            if text not in unique_texts or confidence > unique_texts[text]["confidence"]:
                unique_texts[text] = {"text": text, "confidence": confidence}

        sorted_texts = sorted(unique_texts.values(), key=lambda x: x["confidence"], reverse=True)
        merged_text = " ".join([item["text"] for item in sorted_texts])
        avg_confidence = np.mean([item["confidence"] for item in sorted_texts]) if sorted_texts else 0.0

        logger.info(f"合并融合: {merged_text} (平均置信度: {avg_confidence:.3f})")
        return merged_text, avg_confidence, []

    # =======================================================================
    # 空间聚类 + 字符级投票的行级融合
    # =======================================================================

    def _fuse_lines_spatial(self, recognition_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        基于单个文字区域的归一化空间位置聚类,再做字符级投票融合
        """
        # 先为每张图计算一个近似图像边界(用所有检测框的最大坐标)
        image_bounds = []
        for result in recognition_results:
            bounds = self._result_image_bounds(result)
            image_bounds.append(bounds)

        # 收集所有图片的单个文字区域(item),并计算归一化中心
        all_items = []
        for img_idx, result in enumerate(recognition_results):
            if not result.get("success", False):
                continue
            bounds = image_bounds[img_idx]
            for line in result.get("lines", []):
                for item in line.get("items", []):
                    center, raw_center = self._item_normalized_center(item, bounds)
                    if center is None:
                        continue
                    all_items.append({
                        "item": item,
                        "center": center,
                        "raw_center": raw_center,
                        "image_idx": img_idx
                    })

        if not all_items:
            return []

        # 按归一化中心聚类(同一物理位置的文字)
        clusters = self._cluster_items_by_position(all_items)

        fused_lines = []
        for cluster in clusters:
            if not cluster:
                continue

            texts = [item["item"].get("text", "") for item in cluster]
            confidences = [float(item["item"].get("confidence", 0) or 0) for item in cluster]

            # 同一空间簇内即为同一物理文字,直接对其做字符级投票融合
            if self.enable_char_vote and len(cluster) >= 2:
                fused_text, fused_confidence = self._char_level_vote(texts, confidences)
            else:
                # 仅有一个区域时,选置信度最高的结果
                best_idx = int(np.argmax(confidences))
                fused_text = texts[best_idx]
                fused_confidence = confidences[best_idx]

            # 用簇的平均原始中心作为排序/位置依据
            avg_y = float(np.mean([item["raw_center"][1] for item in cluster]))
            avg_x = float(np.mean([item["raw_center"][0] for item in cluster]))

            logger.info(
                f"行级融合: '{fused_text}' "
                f"(来源{len(cluster)}个区域, 置信度: {fused_confidence:.2f})"
            )

            fused_lines.append({
                "text": fused_text,
                "confidence": fused_confidence,
                "occurrence_count": len(cluster),
                "item_count": len(cluster),
                "source_images": sorted({item["image_idx"] for item in cluster}),
                "_sort_y": avg_y,
                "_sort_x": avg_x,
            })

        # 按真实空间位置排序(从上到下,从左到右)
        fused_lines.sort(key=lambda x: (x.pop("_sort_y"), x.pop("_sort_x")))
        logger.info(f"空间聚类融合后共 {len(fused_lines)} 行")
        return fused_lines

    def _result_image_bounds(self, result: Dict[str, Any]) -> Optional[Tuple[float, float]]:
        """
        根据结果中所有 item 的 bbox 估算图像宽高(像素)
        """
        max_x = 0.0
        max_y = 0.0
        has_any = False
        for line in result.get("lines", []):
            for item in line.get("items", []):
                bbox = item.get("bbox", [])
                if not bbox or len(bbox) < 2:
                    continue
                try:
                    xs = [float(p[0]) for p in bbox]
                    ys = [float(p[1]) for p in bbox]
                except (IndexError, TypeError, ValueError):
                    continue
                max_x = max(max_x, max(xs))
                max_y = max(max_y, max(ys))
                has_any = True
        if not has_any:
            return None
        return max(max_x, 1.0), max(max_y, 1.0)

    def _item_normalized_center(self, item: Dict[str, Any],
                                image_bounds: Optional[Tuple[float, float]]
                                ) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
        """
        计算单个文字区域在各自图片内的归一化中心点

        Returns:
            (norm_center, raw_center) ; 无有效 bbox 时返回 (None, None)
        """
        bbox = item.get("bbox", [])
        if not bbox or len(bbox) < 2:
            return None, None

        try:
            xs = [float(p[0]) for p in bbox]
            ys = [float(p[1]) for p in bbox]
        except (IndexError, TypeError, ValueError):
            return None, None

        center_x = (min(xs) + max(xs)) / 2.0
        center_y = (min(ys) + max(ys)) / 2.0

        if image_bounds:
            norm_center = (center_x / image_bounds[0], center_y / image_bounds[1])
        else:
            # 没有图像边界时退回到原始像素中心(仅在图片分辨率接近时有效)
            norm_center = (center_x, center_y)

        return norm_center, (center_x, center_y)

    def _cluster_items_by_position(self, all_items: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """
        按归一化中心距离聚类,同一簇代表同一个物理文字区域
        """
        clusters: List[List[Dict[str, Any]]] = []
        cluster_centers: List[Tuple[float, float]] = []

        for item_info in all_items:
            cx, cy = item_info["center"]

            # 找最近的簇
            best_idx = -1
            best_dist = float("inf")
            for idx, center in enumerate(cluster_centers):
                dist = ((cx - center[0]) ** 2 + (cy - center[1]) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx >= 0 and best_dist <= self.spatial_threshold:
                clusters[best_idx].append(item_info)
                # 更新簇中心(简单平均)
                old_center = cluster_centers[best_idx]
                n = len(clusters[best_idx])
                cluster_centers[best_idx] = (
                    (old_center[0] * (n - 1) + cx) / n,
                    (old_center[1] * (n - 1) + cy) / n,
                )
            else:
                clusters.append([item_info])
                cluster_centers.append((cx, cy))

        return clusters

    def _group_similar_texts(self, texts: List[str], confidences: List[float],
                             threshold: float = 0.75) -> List[Dict[str, Any]]:
        """
        将相似的文本分组,支持 OCR 常见混淆
        """
        groups = []

        for text, conf in zip(texts, confidences):
            text = str(text).strip()
            if not text:
                continue

            matched = False
            for group in groups:
                if self._is_similar(text, group["text"], threshold):
                    group["texts"].append(text)
                    group["confidences"].append(conf)
                    group["count"] += 1
                    if conf > group["max_confidence"]:
                        group["text"] = text
                        group["max_confidence"] = conf
                    matched = True
                    break

            if not matched:
                groups.append({
                    "text": text,
                    "texts": [text],
                    "confidences": [conf],
                    "count": 1,
                    "max_confidence": conf
                })

        for group in groups:
            group["avg_confidence"] = float(np.mean(group["confidences"])) if group["confidences"] else 0.0

        return groups

    def _char_level_vote(self, texts: List[str], confidences: List[float]) -> Tuple[str, float]:
        """
        对同一空间簇内的相似文本做字符级投票,修正单字符 OCR 错误
        """
        # 确定目标长度:取出现次数最多的长度
        length_counter = defaultdict(lambda: {"count": 0, "conf": 0.0})
        for text, conf in zip(texts, confidences):
            length = len(text)
            length_counter[length]["count"] += 1
            length_counter[length]["conf"] += conf

        target_length = max(length_counter.keys(), key=lambda k: (length_counter[k]["count"], length_counter[k]["conf"]))

        # 对每个位置投票
        chars = []
        position_confidences = []

        for pos in range(target_length):
            votes = defaultdict(lambda: 0.0)
            actual_char_votes = defaultdict(lambda: 0.0)

            for text, conf in zip(texts, confidences):
                if pos < len(text):
                    ch = text[pos]
                    canonical = self._canonical_char(ch)
                    votes[canonical] += conf
                    actual_char_votes[ch] += conf

            if not votes:
                continue

            # 选择得票最高的等价类
            best_canonical = max(votes.keys(), key=lambda c: votes[c])
            # 在该类内选择实际出现最多/权重最高的字符作为显示字符
            best_actual = max(
                {k: v for k, v in actual_char_votes.items() if self._canonical_char(k) == best_canonical}.items(),
                key=lambda kv: kv[1]
            )[0]

            chars.append(best_actual)
            # 该位置置信度 = 最佳类得票 / 总票数,归一化到 [0,1]
            total_votes = sum(votes.values())
            position_confidences.append(votes[best_canonical] / total_votes if total_votes > 0 else 0.0)

        fused_text = "".join(chars)
        fused_confidence = float(np.mean(position_confidences)) if position_confidences else 0.0

        logger.debug(f"字符级投票: {texts} -> {fused_text} (置信度: {fused_confidence:.2f})")
        return fused_text, fused_confidence

    def _canonical_char(self, ch: str) -> str:
        """
        将字符映射到其 OCR 混淆等价类的代表字符
        """
        if not ch:
            return ""
        for group in self.CONFUSION_GROUPS:
            if ch in group:
                # 返回类中 ASCII 码最小的字符作为代表
                return min(group)
        return ch

    def _is_similar(self, text1: str, text2: str, threshold: float = 0.8) -> bool:
        """
        判断两个文本是否相似,考虑 OCR 字符混淆
        """
        if text1 == text2:
            return True

        norm1 = text1.replace(" ", "").upper()
        norm2 = text2.replace(" ", "").upper()

        if norm1 == norm2:
            return True

        if not norm1 or not norm2:
            return False

        # 长度差异过大
        if abs(len(norm1) - len(norm2)) > max(len(norm1), len(norm2)) * 0.35:
            return False

        # 基于等价类的编辑距离相似度
        canonical1 = [self._canonical_char(c) for c in norm1]
        canonical2 = [self._canonical_char(c) for c in norm2]
        similarity = SequenceMatcher(None, canonical1, canonical2).ratio()

        return similarity >= threshold
