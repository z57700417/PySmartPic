"""
工厂内网离线识别服务
基于FastAPI + 单例识别器常驻内存，实现低延迟实时识别

特点:
- 纯本地运行，无外网依赖
- 识别器启动时一次性加载，后续直接复用
- 异步API，支持高并发
- 支持文件夹监控自动识别
- 支持单图/批量/多角度识别

使用方法:
    python factory_server.py

API端点:
    POST /api/recognize       - 单图识别
    POST /api/recognize/batch - 批量识别
    POST /api/recognize/watch - 触发监控文件夹识别
    GET  /api/health          - 健康检查
    GET  /api/status          - 服务状态
"""

import os
import sys
import time
import json
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from contextlib import asynccontextmanager

import cv2
import numpy as np
from loguru import logger

# FastAPI
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# 导入核心模块
from src.core.config import Config
from src.core.image_io import imread, imwrite
from src.core.multi_angle_fusion import MultiAngleFusion
from src.core.recognizer import WheelRecognizer
from src.core.tempfiles import cleanup_old_files, new_temp_path, resolve_temp_file


ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff", "webp"}
VALID_ENGINES = {"auto", "paddleocr", "easyocr"}


# =============================================================================
# 全局配置与单例识别器
# =============================================================================

# 工厂配置文件路径
FACTORY_CONFIG_PATH = Path(__file__).parent / "config" / "factory_config.yaml"

# 全局识别器实例（单例模式）
_recognizer: Optional[WheelRecognizer] = None
_config: Optional[Config] = None

# 服务启动时间
_service_start_time: float = 0.0

# 统计信息
_stats = {
    "total_requests": 0,
    "total_images": 0,
    "total_success": 0,
    "total_failures": 0,
    "avg_processing_time": 0.0,
}


def get_config() -> Config:
    """获取配置（单例）"""
    global _config
    if _config is None:
        config_path = str(FACTORY_CONFIG_PATH) if FACTORY_CONFIG_PATH.exists() else None
        _config = Config(config_path)
        logger.info(f"配置加载完成: {config_path or '默认配置'}")
    return _config


def get_recognizer() -> WheelRecognizer:
    """获取识别器（单例，启动时一次性加载）"""
    global _recognizer
    if _recognizer is None:
        config = get_config()
        logger.info("正在初始化识别器（首次加载需要10-30秒）...")
        start = time.time()
        _recognizer = WheelRecognizer(config)
        elapsed = time.time() - start
        logger.info(f"识别器初始化完成，耗时: {elapsed:.2f}秒")
    return _recognizer


def reset_recognizer():
    """重置识别器（用于热更新配置）"""
    global _recognizer, _config
    _recognizer = None
    _config = None
    logger.info("识别器已重置，下次请求将重新初始化")


# =============================================================================
# 图像增强（工厂优化版）
# =============================================================================

def enhance_image_for_factory(image: np.ndarray, scale_factor: float = 2.0) -> np.ndarray:
    """
    工厂场景优化的图像增强
    比原增强流程更快，适合实时识别
    """
    # 1. 智能缩放
    if scale_factor > 1.0:
        new_w = int(image.shape[1] * scale_factor)
        new_h = int(image.shape[0] * scale_factor)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # 2. 转灰度
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 3. CLAHE对比度增强（比全图直方图均衡更快）
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 4. 轻量去噪
    enhanced = cv2.bilateralFilter(enhanced, 5, 50, 50)

    # 转回BGR
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


# =============================================================================
# 请求/响应模型
# =============================================================================

class RecognizeResponse(BaseModel):
    success: bool
    image_path: str = ""
    total_texts: int = 0
    total_lines: int = 0
    lines: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    processing_time: float = 0.0
    engine_used: str = ""
    error: str = ""


class BatchResponse(BaseModel):
    success: bool
    total: int = 0
    results: List[Dict[str, Any]] = []
    total_processing_time: float = 0.0


class StatusResponse(BaseModel):
    status: str
    uptime_seconds: float
    total_requests: int
    total_images: int
    total_success: int
    total_failures: int
    avg_processing_time_ms: float
    config_path: str
    gpu_enabled: bool


# =============================================================================
# FastAPI 生命周期
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global _service_start_time

    # 启动时预加载识别器
    logger.info("=" * 60)
    logger.info("工厂离线识别服务启动中...")
    logger.info("=" * 60)

    _service_start_time = time.time()

    # 预加载模型（阻塞，但只做一次）
    try:
        recognizer = get_recognizer()
        logger.info("模型预加载完成，服务就绪")
    except Exception as e:
        logger.error(f"模型预加载失败: {e}")
        logger.warning("服务将继续运行，首次请求时会尝试重新加载")

    logger.info(f"API文档: http://localhost:8000/docs")
    logger.info(f"健康检查: http://localhost:8000/api/health")

    yield

    # 关闭时清理
    logger.info("服务关闭中...")


app = FastAPI(
    title="工厂轮毂识别服务",
    description="纯本地离线OCR识别服务，用于工厂内网环境",
    version="2.0.0-factory",
    lifespan=lifespan,
)

# 配置CORS - 允许所有来源（工厂内网环境安全）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# API 路由
# =============================================================================

@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "service": "Wheel Hub OCR Factory Server",
        "version": "2.0.0",
        "mode": "offline",
    }


@app.get("/api/status")
async def status():
    """服务状态"""
    config = get_config()
    uptime = time.time() - _service_start_time

    avg_ms = (_stats["avg_processing_time"] * 1000) if _stats["total_requests"] > 0 else 0

    return StatusResponse(
        status="running",
        uptime_seconds=round(uptime, 2),
        total_requests=_stats["total_requests"],
        total_images=_stats["total_images"],
        total_success=_stats["total_success"],
        total_failures=_stats["total_failures"],
        avg_processing_time_ms=round(avg_ms, 2),
        config_path=str(FACTORY_CONFIG_PATH),
        gpu_enabled=config.get("system.use_gpu", False),
    )


@app.post("/api/recognize")
async def recognize(
    image: UploadFile = File(...),
    enhance: bool = Form(False),
    scale_factor: float = Form(1.0),
    confidence_threshold: float = Form(0.3),
    visualize: bool = Form(False),
    engine: str = Form("auto"),
):
    """
    单图识别

    参数:
        image: 图片文件
        enhance: 是否启用图像增强
        scale_factor: 放大倍数 (1.0-4.0)
        confidence_threshold: 置信度阈值
        visualize: 是否返回可视化图片
        engine: 识别引擎(auto/paddleocr/easyocr)
    """
    global _stats

    start_time = time.time()
    _stats["total_requests"] += 1

    # 检查文件类型
    ext = image.filename.rsplit(".", 1)[-1].lower() if "." in image.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"不支持的文件格式: {ext}")

    engine = engine.strip().lower()
    if engine not in VALID_ENGINES:
        raise HTTPException(400, f"不支持的识别引擎: {engine}")

    created_files = []
    temp_path = new_temp_path(".jpg")
    created_files.append(temp_path)

    try:
        # 保存上传文件
        content = await image.read()
        temp_path.write_bytes(content)

        # 图像增强
        img = imread(temp_path)
        if img is None:
            raise HTTPException(400, "无法读取图片")

        if enhance and scale_factor > 1.0:
            img = enhance_image_for_factory(img, scale_factor)
            enhanced_path = new_temp_path(".jpg")
            if imwrite(enhanced_path, img):
                created_files.append(enhanced_path)
                temp_path = enhanced_path

        # 识别
        recognizer = get_recognizer()
        result = recognizer.recognize(
            str(temp_path),
            engine=engine,
            min_confidence=confidence_threshold,
        )

        # 可视化
        if visualize and result.get("success"):
            cleanup_old_files()
            vis_path = new_temp_path(".jpg")
            recognizer.visualize(str(temp_path), result, str(vis_path))
            result["visualization_url"] = f"/api/visualization/{vis_path.name}"

        # 更新统计
        proc_time = time.time() - start_time
        _stats["total_images"] += 1
        if result.get("success"):
            _stats["total_success"] += 1
        else:
            _stats["total_failures"] += 1

        # 更新平均处理时间
        _stats["avg_processing_time"] = (
            (_stats["avg_processing_time"] * (_stats["total_requests"] - 1) + proc_time)
            / _stats["total_requests"]
        )

        result["api_processing_time"] = round(proc_time, 3)
        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"识别失败: {e}")
        _stats["total_failures"] += 1
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)},
        )
    finally:
        # 清理临时文件(可视化图片由访问端点按需读取并定时清理)
        for path in created_files:
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass


@app.post("/api/recognize/batch")
async def recognize_batch(
    images: List[UploadFile] = File(...),
    enhance: bool = Form(False),
    scale_factor: float = Form(1.0),
    confidence_threshold: float = Form(0.3),
    engine: str = Form("auto"),
):
    """
    批量识别

    参数:
        images: 多个图片文件
        enhance: 是否启用图像增强
        scale_factor: 放大倍数
        confidence_threshold: 置信度阈值
    """
    start_time = time.time()
    results = []

    engine = engine.strip().lower()
    if engine not in VALID_ENGINES:
        raise HTTPException(400, f"不支持的识别引擎: {engine}")

    recognizer = get_recognizer()
    temp_paths = []

    try:
        # 保存所有文件
        for img_file in images:
            content = await img_file.read()
            temp_path = new_temp_path(".jpg")
            temp_path.write_bytes(content)

            # 增强
            if enhance and scale_factor > 1.0:
                img = imread(temp_path)
                if img is not None:
                    img = enhance_image_for_factory(img, scale_factor)
                    enhanced_path = new_temp_path(".jpg")
                    if imwrite(enhanced_path, img):
                        try:
                            temp_path.unlink()
                        except OSError:
                            pass
                        temp_path = enhanced_path

            temp_paths.append(temp_path)

        # 批量识别
        for temp_path in temp_paths:
            result = recognizer.recognize(
                str(temp_path),
                engine=engine,
                min_confidence=confidence_threshold,
            )
            results.append(result)

        total_time = time.time() - start_time

        return BatchResponse(
            success=True,
            total=len(results),
            results=results,
            total_processing_time=round(total_time, 3),
        )

    except Exception as e:
        logger.error(f"批量识别失败: {e}")
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)},
        )
    finally:
        for tp in temp_paths:
            try:
                if tp.exists():
                    tp.unlink()
            except Exception:
                pass


@app.post("/api/recognize/multi-angle")
async def recognize_multi_angle(
    images: List[UploadFile] = File(...),
    enhance: bool = Form(False),
    scale_factor: float = Form(1.0),
    confidence_threshold: float = Form(0.3),
    engine: str = Form("auto"),
    fusion_method: str = Form("voting"),
    return_alternatives: bool = Form(False),
    visualize: bool = Form(False),
):
    """
    多角度融合识别

    参数:
        images: 多个图片文件(至少2张)
        enhance: 是否启用图像增强
        scale_factor: 放大倍数
        confidence_threshold: 置信度阈值
        engine: 识别引擎
        fusion_method: 融合方法(voting/weighted/smart/merge)
        return_alternatives: 是否返回备选结果
        visualize: 是否生成可视化图片
    """
    start_time = time.time()

    engine = engine.strip().lower()
    if engine not in VALID_ENGINES:
        raise HTTPException(400, f"不支持的识别引擎: {engine}")

    if len(images) < 2:
        raise HTTPException(400, "多角度融合至少需要2张图片")

    recognizer = get_recognizer()
    config = get_config()
    temp_paths = []
    created_files = []
    visualization_urls = []
    individual_results = []

    try:
        # 保存并增强
        for img_file in images:
            content = await img_file.read()
            temp_path = new_temp_path(".jpg")
            temp_path.write_bytes(content)
            created_files.append(temp_path)

            if enhance and scale_factor > 1.0:
                img = imread(temp_path)
                if img is not None:
                    img = enhance_image_for_factory(img, scale_factor)
                    enhanced_path = new_temp_path(".jpg")
                    if imwrite(enhanced_path, img):
                        try:
                            temp_path.unlink()
                        except OSError:
                            pass
                        temp_path = enhanced_path
                        created_files.append(temp_path)

            temp_paths.append(temp_path)

        # 逐张识别
        for temp_path in temp_paths:
            result = recognizer.recognize(
                str(temp_path),
                engine=engine,
                min_confidence=confidence_threshold,
            )
            individual_results.append(result)

            if visualize and result.get("success", False):
                cleanup_old_files()
                vis_path = new_temp_path(".jpg")
                recognizer.visualize(str(temp_path), result, str(vis_path))
                visualization_urls.append(f"/api/visualization/{vis_path.name}")

        # 融合结果(使用请求级配置,不修改全局配置)
        fusion_config = dict(config["multi_angle"] or {})
        fusion_config["fusion_method"] = fusion_method
        fusion_config["return_alternatives"] = return_alternatives
        fusion = MultiAngleFusion(fusion_config)
        fused_result = fusion.fuse_results(individual_results)

        if visualization_urls:
            fused_result["visualization_urls"] = visualization_urls

        fused_result["total_processing_time"] = round(time.time() - start_time, 3)
        return JSONResponse(content=fused_result)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"多角度融合识别失败: {e}")
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)},
        )
    finally:
        for tp in created_files:
            try:
                if tp.exists():
                    tp.unlink()
            except Exception:
                pass


@app.post("/api/recognize/path")
async def recognize_from_path(
    image_path: str = Form(...),
    enhance: bool = Form(False),
    scale_factor: float = Form(1.0),
    confidence_threshold: float = Form(0.3),
    engine: str = Form("auto"),
):
    """
    从文件路径识别（用于相机已保存图片的场景）

    参数:
        image_path: 图片绝对路径
        enhance: 是否启用图像增强
        scale_factor: 放大倍数
        confidence_threshold: 置信度阈值
    """
    start_time = time.time()
    _stats["total_requests"] += 1

    engine = engine.strip().lower()
    if engine not in VALID_ENGINES:
        raise HTTPException(400, f"不支持的识别引擎: {engine}")

    path = Path(image_path)
    if not path.is_file():
        _stats["total_failures"] += 1
        raise HTTPException(400, f"图片不存在: {image_path}")

    if path.suffix.lower().lstrip(".") not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"不支持的文件格式: {path.suffix}")

    # 可通过 PYSMARTPIC_INPUT_DIRS 限制可访问的输入目录(多个目录用系统分隔符连接)
    allowed_dirs = os.environ.get("PYSMARTPIC_INPUT_DIRS", "").strip()
    if allowed_dirs:
        resolved = path.resolve()
        allowed_roots = [Path(item).resolve() for item in allowed_dirs.split(os.pathsep) if item.strip()]
        if not any(resolved == root or root in resolved.parents for root in allowed_roots):
            _stats["total_failures"] += 1
            raise HTTPException(403, "图片路径不在允许的输入目录内")

    enhanced_path = None
    try:
        recognizer = get_recognizer()

        # 如果需要增强，先处理图片
        actual_path = str(path)
        if enhance and scale_factor > 1.0:
            img = imread(path)
            if img is not None:
                img = enhance_image_for_factory(img, scale_factor)
                enhanced_path = new_temp_path(".jpg")
                if imwrite(enhanced_path, img):
                    actual_path = str(enhanced_path)

        result = recognizer.recognize(
            actual_path,
            engine=engine,
            min_confidence=confidence_threshold,
        )

        proc_time = time.time() - start_time
        _stats["total_images"] += 1
        if result.get("success"):
            _stats["total_success"] += 1
        else:
            _stats["total_failures"] += 1

        result["api_processing_time"] = round(proc_time, 3)
        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"路径识别失败: {e}")
        _stats["total_failures"] += 1
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)},
        )
    finally:
        if enhanced_path is not None:
            try:
                if enhanced_path.exists():
                    enhanced_path.unlink()
            except OSError:
                pass


@app.get("/api/visualization/{filename}")
async def get_visualization(filename: str):
    """获取可视化图片"""
    file_path = resolve_temp_file(filename)

    if file_path is None or not file_path.exists():
        raise HTTPException(404, "文件不存在")

    return FileResponse(str(file_path), media_type="image/jpeg")


@app.post("/api/config/reload")
async def reload_config():
    """热重载配置"""
    reset_recognizer()
    # 触发重新加载
    get_recognizer()
    return {"success": True, "message": "配置已重载"}


# =============================================================================
# 主入口
# =============================================================================

def find_available_port(start_port: int = 18080, max_port: int = 18090) -> int:
    """自动查找可用端口（绑定测试，更严格）"""
    import socket
    for port in range(start_port, max_port + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                # 尝试绑定端口，如果成功说明端口可用
                s.bind(("0.0.0.0", port))
                return port
            except OSError:
                # 端口已被占用
                continue
    raise RuntimeError(f"端口 {start_port}-{max_port} 都被占用了")


if __name__ == "__main__":
    import uvicorn

    # 配置日志
    logger.remove()
    logger.add(
        sys.stdout,
        level="INFO",
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    )

    # 启动服务 - 自动探测可用端口
    host = os.environ.get("HOST", "0.0.0.0")
    env_port = os.environ.get("PORT")

    if env_port:
        port = int(env_port)
        logger.info(f"使用环境变量指定的端口: {port}")
    else:
        port = find_available_port()
        logger.info(f"自动选择可用端口: {port}")

    # 保存端口配置到文件，供前端读取
    config_file = Path(__file__).parent / "api_config.json"
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump({"api_base": f"http://{host}:{port}"}, f)
    logger.info(f"API配置已保存: {config_file}")

    logger.info(f"启动工厂识别服务 http://{host}:{port}")
    logger.info(f"Web调试地址: http://{host}:{port}/docs")
    uvicorn.run(app, host=host, port=port, log_level="warning")
