"""
P0修复的回归测试
覆盖运行时参数、区域过滤尺寸、中文路径、临时文件安全与云OCR凭据
"""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.cloud_ocr import CloudOCREngine
from src.core.image_io import imread, imwrite
from src.core.postprocessor import PostProcessor
from src.core.tempfiles import is_safe_filename, resolve_temp_file, temp_dir


def _base_post_config(**overrides):
    config = {
        "min_confidence": 0.3,
        "min_length": 1,
        "max_length": 30,
        "enable_char_filter": False,
        "enable_correction": False,
        "enable_deduplication": False,
        "min_results": 0,
        "enable_region_filter": False,
    }
    config.update(overrides)
    return config


def _result(text, confidence, bbox):
    return {"text": text, "confidence": confidence, "bbox": bbox}


def test_postprocessor_runtime_override_is_per_call():
    config = _base_post_config()
    processor = PostProcessor(config)
    results = [_result("AT123", 0.2, [[0, 0], [10, 0], [10, 10], [0, 10]])]

    assert processor.process(results) == []

    relaxed = PostProcessor(config, overrides={"min_confidence": 0.1})
    assert len(relaxed.process(results)) == 1

    # 请求级覆盖不能污染后续调用
    assert processor.process(results) == []


def test_min_results_does_not_bypass_confidence_threshold():
    config = _base_post_config(min_confidence=0.3, min_results=2)
    processor = PostProcessor(config)
    results = [
        _result("AT123", 0.9, [[0, 0], [10, 0], [10, 10], [0, 10]]),
        _result("AT456", 0.8, [[20, 0], [30, 0], [30, 10], [20, 10]]),
    ]

    strict = PostProcessor(config, overrides={"min_confidence": 0.95})
    assert strict.process(results) == []


def test_region_filter_uses_real_image_shape():
    config = _base_post_config(
        enable_region_filter=True,
        min_area_ratio=0.0005,
        max_area_ratio=0.02,
        min_aspect_ratio=0.2,
        max_aspect_ratio=10,
        center_region_only=False,
    )
    processor = PostProcessor(config)
    bbox = [[100, 100], [140, 100], [140, 120], [100, 120]]
    results = [_result("AT12", 0.9, bbox)]

    image_shape = (1000, 1000, 3)
    assert len(processor.process(results, image_shape=image_shape)) == 1
    # 缺少真实尺寸时应走兼容路径
    assert processor.process(results) == []


def test_imread_imwrite_supports_chinese_path(tmp_path):
    directory = tmp_path / "中文目录"
    directory.mkdir()
    image_path = directory / "轮毂图片.jpg"
    image = np.full((8, 8, 3), 127, dtype=np.uint8)

    assert imwrite(image_path, image)
    loaded = imread(image_path)

    assert loaded is not None
    assert loaded.shape == image.shape
    assert int(loaded.mean()) == pytest.approx(127, abs=3)


def test_resolve_temp_file_blocks_traversal():
    assert not is_safe_filename("../secret.jpg")
    assert not is_safe_filename("..\\secret.jpg")
    assert resolve_temp_file("../secret.jpg") is None

    safe = resolve_temp_file("pysmartpic_demo.jpg")
    assert safe is not None
    assert safe.parent == temp_dir().resolve()


def test_cloud_ocr_rejects_placeholder_credentials(monkeypatch):
    monkeypatch.delenv("ALIYUN_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("ALIYUN_ACCESS_KEY_SECRET", raising=False)

    engine = CloudOCREngine({
        "enabled": True,
        "provider": "aliyun",
        "aliyun": {
            "access_key_id": "YOUR_ACCESS_KEY_ID",
            "access_key_secret": "YOUR_ACCESS_KEY_SECRET",
        },
    })
    assert not engine.available
    assert engine.recognize("not-exists.jpg") == []


def test_cloud_ocr_reads_credentials_from_env(monkeypatch):
    monkeypatch.setenv("ALIYUN_ACCESS_KEY_ID", "test-id")
    monkeypatch.setenv("ALIYUN_ACCESS_KEY_SECRET", "test-secret")

    engine = CloudOCREngine({
        "enabled": True,
        "provider": "aliyun",
        "aliyun": {},
    })
    assert engine.available
