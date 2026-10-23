"""
工厂实时识别脚本 - 文件夹监控自动识别

功能:
- 监控指定文件夹，自动识别新图片
- 支持单张触发和批量处理两种模式
- 识别结果保存为JSON/CSV
- 可对接产线系统（MES/PLC）

使用方法:
    # 方式1: 直接监控文件夹（持续运行）
    python factory_recognize.py --watch ./test_images

    # 方式2: 识别单张图片
    python factory_recognize.py --image ./test_images/wheel1.png

    # 方式3: 识别文件夹内所有图片（一次性）
    python factory_recognize.py --batch ./test_images

    # 方式4: 使用工厂服务API识别
    python factory_recognize.py --api --image ./test_images/wheel1.png
"""

import os
import sys
import time
import json
import csv
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict

import cv2
import numpy as np
from loguru import logger

# 导入核心模块
from src.core.config import Config
from src.core.recognizer import WheelRecognizer


# =============================================================================
# 结果数据结构
# =============================================================================

@dataclass
class RecognitionResult:
    """识别结果数据类"""
    timestamp: str
    image_name: str
    image_path: str
    success: bool
    texts: str  # 合并后的文字
    lines: List[Dict[str, Any]]
    total_texts: int
    confidence: float
    processing_time_ms: float
    engine_used: str
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# 结果输出管理
# =============================================================================

class ResultManager:
    """识别结果管理器"""

    def __init__(self, output_dir: str = "./output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

        # CSV文件路径
        self.csv_path = self.output_dir / "recognition_results.csv"
        self._init_csv()

    def _init_csv(self):
        """初始化CSV文件（如果不存在则创建表头）"""
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "时间", "图片名", "识别成功", "识别文字", "文字数",
                    "置信度", "处理时间(ms)", "引擎", "错误信息"
                ])

    def save_json(self, result: RecognitionResult):
        """保存为JSON文件"""
        json_path = self.output_dir / f"{Path(result.image_name).stem}_{int(time.time())}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
        return json_path

    def save_csv(self, result: RecognitionResult):
        """追加到CSV文件"""
        with open(self.csv_path, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                result.timestamp,
                result.image_name,
                "是" if result.success else "否",
                result.texts,
                result.total_texts,
                f"{result.confidence:.2%}",
                f"{result.processing_time_ms:.1f}",
                result.engine_used,
                result.error,
            ])

    def save_text(self, result: RecognitionResult):
        """保存为纯文本（方便产线读取）"""
        txt_path = self.output_dir / f"{Path(result.image_name).stem}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"{result.texts}\n")
        return txt_path

    def save_all(self, result: RecognitionResult) -> Dict[str, Path]:
        """保存所有格式"""
        paths = {}
        paths["json"] = self.save_json(result)
        self.save_csv(result)
        paths["csv"] = self.csv_path
        if result.success:
            paths["text"] = self.save_text(result)
        logger.info(f"结果已保存: {paths}")
        return paths


# =============================================================================
# 识别引擎
# =============================================================================

class FactoryRecognizer:
    """工厂识别器（封装识别逻辑）"""

    def __init__(self, config_path: Optional[str] = None):
        self.config = Config(config_path)
        self.recognizer = WheelRecognizer(self.config)
        self.result_manager = ResultManager(
            self.config.get("factory.result_dir", "./output")
        )

    def recognize(self, image_path: str, move_processed: bool = False,
                  processed_dir: str = "./processed") -> RecognitionResult:
        """
        识别单张图片

        Args:
            image_path: 图片路径
            move_processed: 是否移动已处理文件
            processed_dir: 处理后文件存放目录
        """
        start_time = time.time()
        path = Path(image_path)

        logger.info(f"开始识别: {path.name}")

        try:
            # 执行识别
            result = self.recognizer.recognize(str(path))

            proc_time = (time.time() - start_time) * 1000  # 转毫秒

            # 提取文字
            texts = ""
            lines_data = []
            if result.get("success"):
                lines_data = result.get("lines", [])
                texts = " | ".join([line.get("text", "") for line in lines_data])

            # 计算平均置信度
            confidences = [line.get("confidence", 0) for line in lines_data]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            rec_result = RecognitionResult(
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                image_name=path.name,
                image_path=str(path.absolute()),
                success=result.get("success", False),
                texts=texts,
                lines=lines_data,
                total_texts=result.get("total_texts", 0),
                confidence=avg_confidence,
                processing_time_ms=proc_time,
                engine_used=result.get("engine_used", "unknown"),
                error=result.get("error", ""),
            )

            # 保存结果
            self.result_manager.save_all(rec_result)

            # 移动已处理文件
            if move_processed:
                proc_dir = Path(processed_dir)
                proc_dir.mkdir(exist_ok=True)
                new_path = proc_dir / path.name
                path.rename(new_path)
                logger.info(f"已移动至: {new_path}")

            # 打印结果
            if rec_result.success:
                logger.info(f"✅ 识别成功: {rec_result.texts} (置信度: {avg_confidence:.2%}, 耗时: {proc_time:.1f}ms)")
            else:
                logger.warning(f"❌ 识别失败: {rec_result.error}")

            return rec_result

        except Exception as e:
            logger.error(f"识别异常: {e}")
            return RecognitionResult(
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                image_name=path.name,
                image_path=str(path.absolute()),
                success=False,
                texts="",
                lines=[],
                total_texts=0,
                confidence=0.0,
                processing_time_ms=(time.time() - start_time) * 1000,
                engine_used="unknown",
                error=str(e),
            )


# =============================================================================
# 文件夹监控
# =============================================================================

class FolderWatcher:
    """文件夹监控器"""

    def __init__(self, watch_dir: str, recognizer: FactoryRecognizer,
                 interval: float = 0.5, move_processed: bool = True):
        self.watch_dir = Path(watch_dir)
        self.watch_dir.mkdir(exist_ok=True)
        self.recognizer = recognizer
        self.interval = interval
        self.move_processed = move_processed
        self.processed_files: set = set()
        self.supported_ext = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}

    def _get_new_files(self) -> List[Path]:
        """获取新图片文件"""
        files = []
        for ext in self.supported_ext:
            files.extend(self.watch_dir.glob(f"*{ext}"))
            files.extend(self.watch_dir.glob(f"*{ext.upper()}"))

        # 过滤已处理的
        new_files = [f for f in files if f.name not in self.processed_files]
        return sorted(new_files, key=lambda x: x.stat().st_mtime)

    def start(self):
        """启动监控"""
        logger.info(f"开始监控文件夹: {self.watch_dir.absolute()}")
        logger.info(f"扫描间隔: {self.interval}秒")
        logger.info("请将图片放入监控文件夹，系统将自动识别...")
        logger.info("按 Ctrl+C 停止")

        try:
            while True:
                new_files = self._get_new_files()

                for file_path in new_files:
                    # 等待文件写入完成（避免读到半成品）
                    time.sleep(0.2)

                    self.recognizer.recognize(
                        str(file_path),
                        move_processed=self.move_processed,
                    )
                    self.processed_files.add(file_path.name)

                time.sleep(self.interval)

        except KeyboardInterrupt:
            logger.info("监控已停止")


# =============================================================================
# API客户端（调用factory_server）
# =============================================================================

class FactoryAPIClient:
    """工厂识别服务API客户端"""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        try:
            import requests
            self.requests = requests
        except ImportError:
            logger.error("请先安装requests: pip install requests")
            raise

    def recognize(self, image_path: str, enhance: bool = False,
                  scale_factor: float = 1.0) -> Dict[str, Any]:
        """调用API识别图片"""
        url = f"{self.base_url}/api/recognize/path"

        try:
            response = self.requests.post(url, data={
                "image_path": image_path,
                "enhance": str(enhance).lower(),
                "scale_factor": scale_factor,
            }, timeout=30)
            return response.json()
        except Exception as e:
            logger.error(f"API调用失败: {e}")
            return {"success": False, "error": str(e)}

    def health_check(self) -> bool:
        """检查服务健康状态"""
        try:
            response = self.requests.get(f"{self.base_url}/api/health", timeout=5)
            return response.json().get("status") == "healthy"
        except Exception:
            return False


# =============================================================================
# 命令行入口
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="工厂轮毂识别工具")
    parser.add_argument("--config", "-c", default="config/factory_config.yaml",
                        help="配置文件路径")
    parser.add_argument("--watch", "-w", metavar="DIR",
                        help="监控文件夹，自动识别新图片")
    parser.add_argument("--image", "-i", metavar="PATH",
                        help="识别单张图片")
    parser.add_argument("--batch", "-b", metavar="DIR",
                        help="批量识别文件夹内所有图片")
    parser.add_argument("--api", action="store_true",
                        help="使用API模式（需先启动factory_server）")
    parser.add_argument("--api-url", default="http://localhost:8000",
                        help="API服务地址")
    parser.add_argument("--enhance", "-e", action="store_true",
                        help="启用图像增强")
    parser.add_argument("--scale", "-s", type=float, default=1.0,
                        help="放大倍数 (默认: 1.0)")
    parser.add_argument("--move", "-m", action="store_true",
                        help="识别后移动文件到processed目录")
    parser.add_argument("--output", "-o", default="./output",
                        help="结果输出目录")

    args = parser.parse_args()

    # 配置日志
    logger.remove()
    logger.add(
        sys.stdout,
        level="INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )

    # 确保输出目录存在
    Path(args.output).mkdir(exist_ok=True, parents=True)

    # 模式1: API模式
    if args.api:
        client = FactoryAPIClient(args.api_url)

        if not client.health_check():
            logger.error(f"无法连接到识别服务: {args.api_url}")
            logger.info("请先启动服务: python factory_server.py")
            return

        if args.image:
            logger.info(f"通过API识别: {args.image}")
            result = client.recognize(args.image, args.enhance, args.scale)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.watch:
            logger.info(f"API模式不支持监控，请使用本地模式: --watch {args.watch}")
        else:
            logger.info("API服务在线，可以使用以下方式调用:")
            logger.info(f"  curl -X POST {args.api_url}/api/recognize/path -d \"image_path=xxx\"")
        return

    # 模式2: 本地识别模式
    recognizer = FactoryRecognizer(args.config)

    if args.image:
        # 单图识别
        logger.info(f"单图识别: {args.image}")
        result = recognizer.recognize(args.image, move_processed=args.move)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))

    elif args.batch:
        # 批量识别
        batch_dir = Path(args.batch)
        if not batch_dir.exists():
            logger.error(f"目录不存在: {batch_dir}")
            return

        files = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.bmp"]:
            files.extend(batch_dir.glob(ext))
            files.extend(batch_dir.glob(ext.upper()))

        logger.info(f"批量识别: 找到 {len(files)} 张图片")

        for file_path in files:
            recognizer.recognize(str(file_path), move_processed=args.move)

        logger.info("批量识别完成")

    elif args.watch:
        # 监控模式
        watcher = FolderWatcher(
            args.watch,
            recognizer,
            move_processed=args.move,
        )
        watcher.start()

    else:
        # 默认: 监控test_images目录
        watch_dir = "./test_images"
        Path(watch_dir).mkdir(exist_ok=True)
        logger.info("未指定模式，默认监控 ./test_images 目录")
        logger.info("提示: 使用 --help 查看所有选项")

        watcher = FolderWatcher(
            watch_dir,
            recognizer,
            move_processed=True,
        )
        watcher.start()


if __name__ == "__main__":
    main()
