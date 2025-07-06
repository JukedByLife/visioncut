import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from visioncut import OCR, get_logger

logger = get_logger(__name__)


def test_detects_visioncut_text():
    img_path = os.path.join(os.path.dirname(__file__), "images", "test_visioncut.png")
    assert os.path.exists(img_path), f"Test image not found at {img_path}"

    data = OCR.read_meaningful_text_from_path(img_path)
    full_text = " ".join(data.get("text", []))
    logger.info(f"OCR output: {full_text}")
    search_text = 'sample'

    assert search_text in full_text.lower(), f"OCR output did not contain {search_text}: {full_text}"
