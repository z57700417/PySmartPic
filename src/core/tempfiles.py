"""
临时文件管理
统一存放识别过程产生的临时图片,并提供文件名校验与过期清理
"""

import re
import time
import uuid
from pathlib import Path
from typing import Optional

_SAFE_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_TEMP_DIR_NAME = "pysmartpic"


def temp_dir() -> Path:
    """获取本项目的临时目录"""
    import tempfile

    directory = Path(tempfile.gettempdir()) / _TEMP_DIR_NAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def new_temp_path(suffix: str = ".jpg") -> Path:
    """生成新的临时文件路径"""
    if not suffix.startswith("."):
        suffix = "." + suffix
    return temp_dir() / f"pysmartpic_{uuid.uuid4().hex}{suffix}"


def is_safe_filename(name: str) -> bool:
    """判断文件名是否可以安全地映射到临时目录内"""
    return bool(_SAFE_FILENAME.match(name)) and ".." not in name


def resolve_temp_file(name: str) -> Optional[Path]:
    """将请求中的文件名解析为临时目录内的文件,非法名称返回 None"""
    if not is_safe_filename(name):
        return None

    directory = temp_dir().resolve()
    candidate = (directory / name).resolve()
    if candidate.parent != directory:
        return None
    return candidate


def cleanup_old_files(max_age_seconds: int = 3600) -> int:
    """清理超过指定时间的临时文件,返回清理数量"""
    now = time.time()
    removed = 0

    try:
        entries = list(temp_dir().iterdir())
    except OSError:
        return 0

    for entry in entries:
        try:
            if entry.is_file() and now - entry.stat().st_mtime > max_age_seconds:
                entry.unlink()
                removed += 1
        except OSError:
            continue

    return removed
