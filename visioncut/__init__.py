"""
visioncut

Modular toolkit for OCR, screen region utilities, and image template matching.
"""

from .boxcutter import Box, BoxCutter, box_to_tuple
from .logger import get_logger as get_logger
from .ocr import OCR
from .screenutils import Capture

__all__ = [
    "BoxCutter",
    "Box",
    "box_to_tuple",
    "OCR",
    "get_logger",
    "Capture"
]
