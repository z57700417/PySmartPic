"""
图像读写工具
解决 cv2.imread/imwrite 不支持中文路径以及手机照片 EXIF 方向未校正的问题
"""

from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

_EXIF_ORIENTATION = 274


def imread(path: Union[str, Path], flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """读取图像,支持中文路径并按 EXIF 方向自动校正"""
    path = Path(path)
    if not path.exists():
        return None

    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None

    if data.size == 0:
        return None

    try:
        image = cv2.imdecode(data, flags)
    except cv2.error:
        return None

    if image is None or flags != cv2.IMREAD_COLOR:
        return image

    return _apply_exif_orientation(path, image)


def imwrite(path: Union[str, Path], image: np.ndarray, quality: int = 95) -> bool:
    """写入图像,支持中文路径"""
    path = Path(path)
    suffix = path.suffix or ".jpg"
    params = []
    if suffix.lower() in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]

    ok, buffer = cv2.imencode(suffix, image, params)
    if not ok:
        return False

    try:
        buffer.tofile(str(path))
    except OSError:
        return False

    return True


def _apply_exif_orientation(path: Path, image: np.ndarray) -> np.ndarray:
    orientation = _read_exif_orientation(path)
    if orientation in (None, 1):
        return image

    try:
        from PIL import Image, ImageOps

        with Image.open(str(path)) as pil_image:
            fixed = ImageOps.exif_transpose(pil_image).convert("RGB")
            return cv2.cvtColor(np.array(fixed), cv2.COLOR_RGB2BGR)
    except Exception:
        return _transform_orientation(image, orientation)


def _read_exif_orientation(path: Path) -> Optional[int]:
    try:
        from PIL import Image

        with Image.open(str(path)) as pil_image:
            return pil_image.getexif().get(_EXIF_ORIENTATION, 1)
    except Exception:
        return None


def _transform_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 2:
        return cv2.flip(image, 1)
    if orientation == 3:
        return cv2.rotate(image, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(image, 0)
    if orientation == 5:
        return cv2.transpose(image)
    if orientation == 6:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(cv2.transpose(image), -1)
    if orientation == 8:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image
