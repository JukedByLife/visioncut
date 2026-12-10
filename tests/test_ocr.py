import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from visioncut import OCR, get_logger

logger = get_logger(__name__)


def test_detects_visioncut_text(tmp_path):
    """Exercise the real OCR pipeline with a deterministic generated image."""
    image = np.full((300, 1200, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        "SAMPLE",
        (100, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        4.0,
        (0, 0, 0),
        9,
        cv2.LINE_AA,
    )
    img_path = tmp_path / "visioncut_ocr_sample.png"
    assert cv2.imwrite(str(img_path), image)

    data = OCR.read_meaningful_text_from_path(str(img_path))
    full_text = " ".join(data.get("text", []))
    logger.info(f"OCR output: {full_text}")

    assert "sample" in full_text.lower(), f"OCR output did not contain sample: {full_text}"


def test_profile_quality_score_weights_character_coverage_by_confidence():
    high_quality_words = ["Champions", "Missions", "Quests"]
    low_quality_words = ["SS", "RRS", "ETA", "Eafe"]

    high_quality_score = OCR._profile_quality_score(
        high_quality_words,
        [90, 85, 95],
    )
    low_quality_score = OCR._profile_quality_score(
        low_quality_words,
        [25, 30, 20, 35],
    )

    assert high_quality_score > low_quality_score


def test_profile_quality_score_preserves_legacy_behavior_without_confidence():
    words = ["Champions", "Missions", "Quests"]

    assert OCR._profile_quality_score(words, []) == sum(map(len, words))


def test_profile_quality_score_falls_back_for_incomplete_confidence_data():
    words = ["Champions", "Missions"]

    assert OCR._profile_quality_score(words, [90]) == sum(map(len, words))


def test_profile_quality_score_handles_empty_text():
    assert OCR._profile_quality_score([], []) == 0.0
def test_profile_scoring_inputs_keep_confidence_aligned_after_cleaning():
    data = {
        "text": ["Champions", "!!!", "Missions"],
        "conf": [90, 5, 80],
    }

    words, confidences = OCR._profile_scoring_inputs(data)

    assert words == ["Champions", "!!!", "Missions"]
    assert confidences == [90, 5, 80]

