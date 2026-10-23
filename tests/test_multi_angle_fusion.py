import pytest
from src.core.multi_angle_fusion import MultiAngleFusion


@pytest.fixture
def default_fusion():
    return MultiAngleFusion({
        "fusion_method": "voting",
        "min_images": 2,
        "max_images": 10,
        "alignment_method": "hybrid",
        "return_alternatives": False,
        "alternative_threshold": 0.85,
        "spatial_threshold": 0.25,
        "enable_char_vote": True,
        "enable_outlier_filter": False,
        "min_line_confidence": 0.0,
        "min_line_length": 1,
        "max_line_length": 30,
    })


def make_result(lines):
    """构造一个模拟识别结果"""
    items = []
    for text, confidence, bbox in lines:
        items.append({
            "text": text,
            "confidence": confidence,
            "bbox": bbox,
        })

    return {
        "success": True,
        "results": items,
        "lines": [
            {
                "text": text,
                "confidence": confidence,
                "items": [{"text": text, "confidence": confidence, "bbox": bbox}]
            }
            for text, confidence, bbox in lines
        ]
    }


def test_spatial_clustering_merges_same_position(default_fusion):
    """同一空间位置的多图文字应被聚类为一行"""
    r1 = make_result([("AT64202 0909W10", 0.95, [[10, 10], [200, 10], [200, 50], [10, 50]])])
    r2 = make_result([("AT64202 0909W10", 0.93, [[12, 12], [205, 12], [205, 55], [12, 55]])])

    result = default_fusion.fuse_results([r1, r2])

    assert result["success"] is True
    assert result["total_lines"] == 1
    assert result["lines"][0]["text"] == "AT64202 0909W10"


def test_char_level_vote_corrects_single_char_error(default_fusion):
    """字符级投票应修正单字符 OCR 混淆(0/O)"""
    r1 = make_result([("AT64202 0909W10", 0.95, [[10, 10], [200, 10], [200, 50], [10, 50]])])
    r2 = make_result([("AT642O2 O9O9W1O", 0.85, [[12, 12], [205, 12], [205, 55], [12, 55]])])

    result = default_fusion.fuse_results([r1, r2])

    assert result["success"] is True
    assert result["total_lines"] == 1
    # 0/O 等价类投票,高置信度的 '0' 应胜出
    assert result["lines"][0]["text"] == "AT64202 0909W10"


def test_outlier_filter_removes_low_confidence():
    """异常值过滤会剔除低置信度结果"""
    fusion = MultiAngleFusion({
        "fusion_method": "voting",
        "enable_outlier_filter": True,
        "min_line_confidence": 0.5,
        "min_line_length": 1,
        "max_line_length": 30,
        "spatial_threshold": 0.25,
        "enable_char_vote": True,
    })

    r1 = make_result([("AT64202", 0.95, [[10, 10], [100, 10], [100, 50], [10, 50]])])
    r2 = make_result([("AT64202", 0.95, [[12, 12], [105, 12], [105, 55], [12, 55]])])
    r3 = make_result([("garbage", 0.10, [[12, 12], [105, 12], [105, 55], [12, 55]])])

    result = fusion.fuse_results([r1, r2, r3])

    assert result["success"] is True
    assert result["source_count"] == 2
    assert result["lines"][0]["occurrence_count"] == 2
