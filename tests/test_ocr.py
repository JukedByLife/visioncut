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
