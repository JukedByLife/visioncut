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


def test_read_meaningful_text_from_path_upscales_by_default(tmp_path, monkeypatch):
    image = np.full((20, 30, 3), 255, dtype=np.uint8)
    img_path = tmp_path / "small_image.png"
    assert cv2.imwrite(str(img_path), image)

    observed_shapes = []

    def fake_mask_and_ocr(img, *args, **kwargs):
        observed_shapes.append(img.shape[:2])
        return "", {"text": ["sample"], "conf": [90]}, ""

    monkeypatch.setattr(OCR, "mask_and_ocr", staticmethod(fake_mask_and_ocr))

    OCR.read_meaningful_text_from_path(str(img_path), remove_blanks=False)

    assert observed_shapes
    assert set(observed_shapes) == {(40, 60)}


def test_read_meaningful_text_from_path_allows_scaling_override(tmp_path, monkeypatch):
    image = np.full((20, 30, 3), 255, dtype=np.uint8)
    img_path = tmp_path / "small_image.png"
    assert cv2.imwrite(str(img_path), image)

    observed_shapes = []

    def fake_mask_and_ocr(img, *args, **kwargs):
        observed_shapes.append(img.shape[:2])
        return "", {"text": ["sample"], "conf": [90]}, ""

    monkeypatch.setattr(OCR, "mask_and_ocr", staticmethod(fake_mask_and_ocr))

    OCR.read_meaningful_text_from_path(
        str(img_path),
        remove_blanks=False,
        fx=1.0,
        fy=1.0,
    )

    assert observed_shapes
    assert set(observed_shapes) == {(20, 30)}



def test_read_meaningful_text_from_path_returns_original_image_coordinates(
    tmp_path, monkeypatch
):
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    img_path = tmp_path / "scaled_coordinates.png"
    assert cv2.imwrite(str(img_path), image)

    def fake_mask_and_ocr(*_args, **_kwargs):
        return "", {
            "text": ["CHASE"],
            "conf": [90],
            "left": [120],
            "top": [80],
            "width": [60],
            "height": [24],
        }, ""

    monkeypatch.setattr(OCR, "mask_and_ocr", staticmethod(fake_mask_and_ocr))

    data = OCR.read_meaningful_text_from_path(str(img_path), remove_blanks=False)

    assert data["left"] == [60]
    assert data["top"] == [40]
    assert data["width"] == [30]
    assert data["height"] == [12]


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
        "text": ["Champions", "", "Missions"],
        "conf": [90, 5, 80],
    }

    words, confidences = OCR._profile_scoring_inputs(data)

    assert words == ["Champions", "Missions"]
    assert confidences == [90, 80]



def test_read_meaningful_text_from_path_reports_each_profile_to_observer(
    tmp_path, monkeypatch
):
    image = np.full((10, 10, 3), 255, dtype=np.uint8)
    img_path = tmp_path / "profile_diagnostics.png"
    assert cv2.imwrite(str(img_path), image)

    profile_outputs = iter([
        {"text": ["CHASE"], "conf": [50]},
        {"text": ["CIRVASIE"], "conf": [20]},
        {"text": [], "conf": []},
        {"text": ["SALE"], "conf": [50]},
        {"text": ["USD"], "conf": [95]},
        {"text": ["OFFER"], "conf": [30]},
    ])
    monkeypatch.setattr(
        OCR,
        "mask_and_ocr",
        staticmethod(lambda *_args, **_kwargs: ("", next(profile_outputs), "")),
    )
    observed = []

    OCR.read_meaningful_text_from_path(
        str(img_path),
        remove_blanks=False,
        profile_observer=lambda *details: observed.append(details),
    )

    assert [entry[0] for entry in observed] == list(OCR.HSV_PROFILES)
    assert observed[0][1:4] == (["CHASE"], [50], 2.5)
    assert observed[1][1:4] == (["CIRVASIE"], [20], 1.6)
    assert observed[4][4] is True
    assert sum(entry[4] for entry in observed) == 1


def test_read_all_text_profiles_returns_each_profile_with_original_coordinates(
    tmp_path, monkeypatch
):
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    img_path = tmp_path / "all_profiles.png"
    assert cv2.imwrite(str(img_path), image)
    outputs = iter([
        {"text": ["Avena"], "conf": [61], "left": [200], "top": [100],
         "width": [90], "height": [30]},
        {"text": ["BATTLE"], "conf": [96], "left": [300], "top": [120],
         "width": [100], "height": [30]},
        {"text": [], "conf": [], "left": [], "top": [], "width": [], "height": []},
        {"text": ["Game"], "conf": [95], "left": [10], "top": [20],
         "width": [50], "height": [20]},
        {"text": ["Guardian"], "conf": [96], "left": [400], "top": [200],
         "width": [120], "height": [40]},
        {"text": ["Arena"], "conf": [90], "left": [500], "top": [250],
         "width": [100], "height": [30]},
    ])
    monkeypatch.setattr(
        OCR, "mask_and_ocr",
        staticmethod(lambda *_args, **_kwargs: ("", next(outputs), "")),
    )

    observed = []
    results = OCR.read_all_text_profiles_from_path(
        str(img_path),
        profile_observer=lambda *details: observed.append(details),
    )

    assert list(results) == list(OCR.HSV_PROFILES)
    assert results["Normal"]["text"] == ["Avena"]
    assert results["Normal"]["left"] == [100]
    assert results["Normal"]["top"] == [50]
    assert results["white"]["text"] == ["Guardian"]
    assert results["white"]["left"] == [200]
    assert len(observed) == len(OCR.HSV_PROFILES)



def test_mask_and_ocr_selective_data_skips_text_and_raw(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "visioncut.ocr.pytesseract.image_to_string",
        lambda *_args, **_kwargs: calls.append("text"),
    )
    monkeypatch.setattr(
        "visioncut.ocr.pytesseract.image_to_data",
        lambda *_args, **kwargs: calls.append(
            "dict" if kwargs.get("output_type") is not None else "raw"
        ) or {"text": ["sample"]},
    )
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    result = OCR.mask_and_ocr(
        image, np.array([0, 0, 0]), np.array([180, 255, 255]),
        return_only="data",
    )
    assert result == {"text": ["sample"]}
    assert calls == ["dict"]


def test_mask_and_ocr_legacy_return_data_still_returns_all_outputs(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "visioncut.ocr.pytesseract.image_to_string",
        lambda *_args, **_kwargs: calls.append("text") or "sample",
    )
    monkeypatch.setattr(
        "visioncut.ocr.pytesseract.image_to_data",
        lambda *_args, **kwargs: calls.append(
            "dict" if kwargs.get("output_type") is not None else "raw"
        ) or ({"text": ["sample"]} if kwargs.get("output_type") is not None else "raw-data"),
    )
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    result = OCR.mask_and_ocr(
        image, np.array([0, 0, 0]), np.array([180, 255, 255]),
        return_data=True,
    )
    assert result == ("sample", {"text": ["sample"]}, "raw-data")
    assert calls == ["text", "dict", "raw"]


def test_mask_and_ocr_rejects_unknown_selective_output():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="return_only"):
        OCR.mask_and_ocr(
            image, np.array([0, 0, 0]), np.array([180, 255, 255]),
            return_only="unknown",
        )
