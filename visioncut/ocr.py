import logging
import os
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pytesseract

from .logger import get_logger
from .screenutils import Capture

logger = get_logger(__name__)

# Tesseract setup
try:
    if getattr(sys, 'frozen', False):
        tesseract_path = os.path.join(sys._MEIPASS, '_internal/Tesseract-OCR', 'tesseract.exe')
    else:
        tesseract_path = r'C:/Program Files/Tesseract-OCR/tesseract.exe'
    pytesseract.pytesseract.tesseract_cmd = tesseract_path
    logger.info(f"Using Tesseract binary: {tesseract_path}")
except Exception as e:
    logger.error(f"Failed to configure Tesseract: {e}")

class OCR:
    HSV_PROFILES: Dict[str, Dict[str, List[int]]] = {
        'Simple': {'lower': [0, 0, 0], 'upper': [180, 255, 86]},
        'Normal': {'lower': [90, 21, 0], 'upper': [180, 255, 40]},
        'Clean': {'lower': [0, 0, 0], 'upper': [0, 0, 255]},
        'Basic':  {'lower': [0, 36, 142], 'upper': [101, 255, 255]},
        'white':  {'lower': [0, 0, 200], 'upper': [180, 30, 255]},
        'special': {'lower': [0, 0, 242], 'upper': [150, 25, 255]},
    }

    #UTILITY METHODS
    @staticmethod
    def capture_resized_image(
        region: Tuple[int, int, int, int],
        fx: float = 2.0,
        fy: float = 2.0
    ) -> np.ndarray:
        os.makedirs("Images", exist_ok=True)
        path = "Images/ocr_region.png"
        Capture.region_to_file(region, path)
        img = cv2.imread(path)
        img = cv2.resize(img, (0, 0), fx=fx, fy=fy)
        return img

    @staticmethod
    def mask_and_ocr(
        img: np.ndarray,
        hsv_lower: np.ndarray,
        hsv_upper: np.ndarray,
        config: Optional[str] = None,
        psm: int = 8,
        tune: bool = False,
        return_data: bool = False,
        return_only: Optional[str] = None,
    ) -> Union[str, Dict[str, List[str]], Tuple[str, Dict[str, List[str]], str]]:
        """Apply an HSV mask and run only the requested Tesseract operation.

        Legacy defaults are unchanged: text is returned when ``return_data``
        is false, and all three outputs are returned when it is true.
        ``return_only`` may select ``text``, ``data``, ``raw``, or ``all``.
        """
        if return_only not in (None, "text", "data", "raw", "all"):
            raise ValueError("return_only must be 'text', 'data', 'raw', 'all', or None.")

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, hsv_lower, hsv_upper)
        if tune:
            kernel = np.ones((2, 2), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        if config is None:
            config = f"--oem 3 --psm {psm} -c tessedit_char_whitelist=0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,!?;:'\"()[]{{}}<>@#$%^&*-_=+~/\\\\"

        selected = return_only or ("all" if return_data else "text")
        if selected == "text":
            return pytesseract.image_to_string(mask, config=config)
        if selected == "data":
            return pytesseract.image_to_data(mask, output_type=pytesseract.Output.DICT)
        if selected == "raw":
            return pytesseract.image_to_data(mask)

        text = pytesseract.image_to_string(mask, config=config)
        data = pytesseract.image_to_data(mask, output_type=pytesseract.Output.DICT)
        raw = pytesseract.image_to_data(mask)
        return text, data, raw

    @staticmethod
    def recalc_region(
        region: Tuple[int, int, int, int],
        index: int,
        data: Dict[str, List[str]],
        scale: float = 2.0
    ) -> Tuple[int, int, int, int]:
        left, top, width, height = region
        try:
            x = data['left'][index] / scale + left
            y = data['top'][index] / scale + top
            w = data['width'][index] / scale
            h = data['height'][index] / scale
            return tuple(map(int, (x, y, w, h)))
        except (KeyError, IndexError, TypeError) as e:
            logger.error(f"Failed to recalculate region: {e}")
            return (0, 0, 0, 0)

    @staticmethod
    def remove_blanks_from_data(data: Dict[str, List[Any]]) -> Dict[str, List[str]]:
        cleaned_indexes = [i for i, text in enumerate(data['text']) if not str(text).strip()]
        for key in data:
            for i in reversed(cleaned_indexes):
                data[key].pop(i)
        return data

    @staticmethod
    def clean_text_entries(data: Dict[str, List[Any]]) -> Dict[str, List[str]]:
        pattern = re.compile(r'[^0-9A-Za-z\.\,\!\?\;\:\'\"\(\)\[\]\{\}\<\>\@\#\$\%\^\&\*\-\_\=\+\~\/\\\\]+')
        data['text'] = [pattern.sub('', str(t)) for t in data['text']]
        return data

    @staticmethod
    def get_text_region_map(data: Dict[str, List[str]]) -> List[Dict[str, Union[str, Tuple[int, int, int, int]]]]:
        """
        Converts OCR data dict into a list of text-to-bounding-box mappings.
        Filters out blank entries.
        """
        regions = []
        for i, text in enumerate(data['text']):
            if not text.strip():
                continue
            box = (
                int(data['left'][i]),
                int(data['top'][i]),
                int(data['width'][i]),
                int(data['height'][i]),
            )
            regions.append({'text': text, 'box': box})
        return regions


    #SEARCH METHODS
    @classmethod
    def find_text(
        cls,
        region: Tuple[int, int, int, int],
        text: str,
        return_first: bool = True,
        show: bool = False,
        remove_blanks: bool = True,
        **ocr_kwargs
    ) -> Optional[Union[Tuple[int, int, int, int], List[Tuple[int, int, int, int]]]]:
        """
        Search for a specific text in a region using all HSV profiles.
        Returns either the first match or a list of all matches.
        """
        img = cls.capture_resized_image(region, ocr_kwargs.get('fx', 2.0), ocr_kwargs.get('fy', 2.0))
        matches: List[Tuple[int, int, int, int]] = []

        for profile_name, hsv in cls.HSV_PROFILES.items():
            logger.debug(f"Trying HSV profile: {profile_name}")
            hsv_lower = np.array(hsv['lower'], np.uint8)
            hsv_upper = np.array(hsv['upper'], np.uint8)

            data = cls.mask_and_ocr(
                img,
                hsv_lower=hsv_lower,
                hsv_upper=hsv_upper,
                return_only="data",
                **ocr_kwargs
            )

            if remove_blanks:
                data = cls.remove_blanks_from_data(data)

            data = cls.clean_text_entries(data)
            texts = [t.lower() for t in data["text"]]

            if text.lower() in texts:
                idx = texts.index(text.lower())
                found = cls.recalc_region(region, idx, data)
                matches.append(found)
                if return_first:
                    logger.info(f"Found '{text}' using profile '{profile_name}' at {found}")
                    return found

        if matches:
            logger.info(f"Found {len(matches)} match(es) for '{text}'")
            return matches
        logger.warning(f"No matches found for '{text}' using any profile")
        return None

    @classmethod
    def find_all_text_matches(
        cls,
        region: Tuple[int, int, int, int],
        text: str,
        remove_blanks: bool = True,
        **ocr_kwargs
    ) -> List[Tuple[int, int, int, int]]:
        img = cls.capture_resized_image(region, ocr_kwargs.get('fx', 2.0), ocr_kwargs.get('fy', 2.0))
        best, best_profile, max_count = [], None, 0

        for name, hsv in cls.HSV_PROFILES.items():
            logger.debug(f"Profile: {name}")
            hsv_lower = np.array(hsv['lower'], np.uint8)
            hsv_upper = np.array(hsv['upper'], np.uint8)
            data = cls.mask_and_ocr(img, hsv_lower, hsv_upper, return_only="data", **ocr_kwargs)
            if remove_blanks:
                data = cls.remove_blanks_from_data(data)
            data = cls.clean_text_entries(data)
            matches = [cls.recalc_region(region, i, data) for i, t in enumerate(data['text']) if t.lower() in text.lower()]
            if len(matches) > max_count:
                best, best_profile, max_count = matches, name, len(matches)

        if best:
            logger.info(f"Found {max_count} '{text}' using {best_profile}")
        else:
            logger.warning(f"No '{text}' found in any profile")

        return best

    @classmethod
    def read_most_meaningful_text(
        cls,
        region: Tuple[int, int, int, int],
        remove_blanks: bool = True,
        **ocr_kwargs
    ) -> Dict[str, List[str]]:
        """
        Selects the HSV profile that produces the most meaningful text,
        judged by count × average word length.
        """
        img = cls.capture_resized_image(region, ocr_kwargs.get('fx', 2.0), ocr_kwargs.get('fy', 2.0))
        best_data: Dict[str, List[str]] = {}
        best_profile: Optional[str] = None
        best_score: float = 0.0

        for name, hsv in cls.HSV_PROFILES.items():
            logger.debug(f"Profile: {name}")
            hsv_lower = np.array(hsv['lower'], np.uint8)
            hsv_upper = np.array(hsv['upper'], np.uint8)

            data = cls.mask_and_ocr(img, hsv_lower, hsv_upper, return_only="data", **ocr_kwargs)

            if remove_blanks:
                data = cls.remove_blanks_from_data(data)
            data = cls.clean_text_entries(data)

            words = [t for t in data["text"] if t.strip()]
            if not words:
                continue

            avg_len = sum(len(w) for w in words) / len(words)
            score = len(words) * avg_len

            logger.debug(f"Score for profile '{name}': {score:.2f} ({len(words)} words, avg {avg_len:.1f} chars)")

            if score > best_score:
                best_data = data
                best_profile = name
                best_score = score

        if best_data:
            logger.info(f"Profile '{best_profile}' gave best score ({best_score:.2f})")
        else:
            logger.warning("No meaningful text found in any profile")

        return best_data

    @classmethod
    def read_meaningful_text_fast(
        cls,
        region: Tuple[int, int, int, int],
        remove_blanks: bool = True,
        min_score: float = 4.0,
        min_mask_ratio: float = 0.01,
        **ocr_kwargs
    ) -> Dict[str, List[str]]:
        """
        Improved version of 'read_most_meaningful_text':
        - Skips profiles with near-empty masks
        - Skips low-score profiles
        """
        img = cls.capture_resized_image(region, ocr_kwargs.get('fx', 2.0), ocr_kwargs.get('fy', 2.0))
        best_data: Dict[str, List[str]] = {}
        best_profile: Optional[str] = None
        best_score: float = 0.0

        for name, hsv in cls.HSV_PROFILES.items():
            logger.debug(f"Profile: {name}")
            hsv_lower = np.array(hsv['lower'], np.uint8)
            hsv_upper = np.array(hsv['upper'], np.uint8)

            hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv_img, hsv_lower, hsv_upper)

            nonzero_ratio = cv2.countNonZero(mask) / mask.size
            if nonzero_ratio < min_mask_ratio:
                logger.debug(f"Skipped '{name}' — low signal ({nonzero_ratio:.4f})")
                continue

            if ocr_kwargs.get("tune", False):
                kernel = np.ones((2, 2), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            config = ocr_kwargs.get("config", f"--oem 3 --psm 8 -c tessedit_char_whitelist=0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,!?;:'\"()[]{{}}<>@#$%^&*-_=+~/\\\\")
            text = pytesseract.image_to_string(mask, config=config)
            data = pytesseract.image_to_data(mask, output_type=pytesseract.Output.DICT)

            if remove_blanks:
                data = cls.remove_blanks_from_data(data)
            data = cls.clean_text_entries(data)

            words = [t for t in data["text"] if t.strip()]
            if not words:
                continue

            avg_len = sum(len(w) for w in words) / len(words)
            score = len(words) * avg_len

            logger.debug(f"Score for '{name}': {score:.2f} ({len(words)} words @ {avg_len:.1f} chars avg)")

            if score < min_score:
                logger.debug(f"Rejected '{name}' — score too low ({score:.2f})")
                continue

            if score > best_score:
                best_data = data
                best_profile = name
                best_score = score

        if best_data:
            logger.info(f"Profile '{best_profile}' selected — score: {best_score:.2f}")
        else:
            logger.warning("No meaningful text found above quality thresholds")

        return best_data
    
    @classmethod
    def find_associated_value(
        cls,
        region: Tuple[int, int, int, int],
        anchor_text: str,
        direction: str = "right",
        max_distance: int = 200,
        remove_blanks: bool = True,
        target_text: Optional[str] = None,
        **ocr_kwargs
    ) -> Optional[Dict[str, Union[str, Tuple[int, int, int, int]]]]:
        data = cls.read_meaningful_text_fast(region, remove_blanks=remove_blanks, **ocr_kwargs)
        texts = [t.lower() for t in data["text"]]

        if anchor_text.lower() not in texts:
            logger.warning(f"Anchor text '{anchor_text}' not found in region")
            return None

        anchor_index = texts.index(anchor_text.lower())
        ax, ay, aw, ah = data["left"][anchor_index], data["top"][anchor_index], data["width"][anchor_index], data["height"][anchor_index]
        anchor_center = (ax + aw // 2, ay + ah // 2)

        best_value = None
        best_box = None
        best_score = float("inf")

        for i, t in enumerate(data["text"]):
            if i == anchor_index:
                continue
            bx, by, bw, bh = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            box_center = (bx + bw // 2, by + bh // 2)

            dx = box_center[0] - anchor_center[0]
            dy = box_center[1] - anchor_center[1]

            if direction == "right" and dx <= 0:
                continue
            if direction == "left" and dx >= 0:
                continue
            if direction == "below" and dy <= 0:
                continue
            if direction == "above" and dy >= 0:
                continue

            dist = (dx**2 + dy**2)**0.5
            if dist > max_distance:
                continue

            clean_text = str(t).strip()
            match = (
                target_text.lower() in clean_text.lower()
                if target_text else (any(c.isdigit() for c in clean_text) and len(clean_text) >= 2)
            )

            if not match:
                continue

            if dist < best_score:
                best_score = dist
                best_value = clean_text
                best_box = (bx, by, bw, bh)

        if best_value and best_box:
            logger.info(f"Found '{best_value}' @ {best_box} near anchor '{anchor_text}'")
            return {"text": best_value, "box": best_box}

        logger.warning(f"No matching value found near anchor '{anchor_text}'")
        return None

    @classmethod
    def find_all_associated_values(
        cls,
        region: Tuple[int, int, int, int],
        anchor_text: str,
        direction: str = "right",
        max_distance: int = 200,
        remove_blanks: bool = True,
        target_text: Optional[str] = None,
        **ocr_kwargs
    ) -> List[Dict[str, Union[str, Tuple[int, int, int, int]]]]:
        """
        For all matches of `anchor_text`, finds the closest associated text nearby
        in the specified direction. If `target_text` is set, filters only matching entries.
        Returns a list of dicts: {'text': ..., 'box': (...)}.
        """
        data = cls.read_meaningful_text_fast(region, remove_blanks=remove_blanks, **ocr_kwargs)
        texts = [t.lower() for t in data["text"]]
        results: List[Dict[str, Union[str, Tuple[int, int, int, int]]]] = []

        anchor_indexes = [i for i, t in enumerate(texts) if anchor_text.lower() in t]
        if not anchor_indexes:
            logger.warning(f"No anchor text '{anchor_text}' found in region")
            return []

        for anchor_index in anchor_indexes:
            ax, ay, aw, ah = data["left"][anchor_index], data["top"][anchor_index], data["width"][anchor_index], data["height"][anchor_index]
            anchor_center = (ax + aw // 2, ay + ah // 2)

            best_value = None
            best_box = None
            best_score = float("inf")

            for i, t in enumerate(data["text"]):
                if i == anchor_index:
                    continue
                bx, by, bw, bh = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                box_center = (bx + bw // 2, by + bh // 2)

                dx = box_center[0] - anchor_center[0]
                dy = box_center[1] - anchor_center[1]

                if direction == "right" and dx <= 0:
                    continue
                if direction == "left" and dx >= 0:
                    continue
                if direction == "below" and dy <= 0:
                    continue
                if direction == "above" and dy >= 0:
                    continue

                dist = (dx**2 + dy**2)**0.5
                if dist > max_distance:
                    continue

                clean_text = str(t).strip()
                match = (
                    target_text.lower() in clean_text.lower()
                    if target_text else (any(c.isdigit() for c in clean_text) and len(clean_text) >= 2)
                )

                if not match:
                    continue

                if dist < best_score:
                    best_score = dist
                    best_value = clean_text
                    best_box = (bx, by, bw, bh)

            if best_value and best_box:
                logger.info(f"Found '{best_value}' @ {best_box} near anchor '{data['text'][anchor_index]}'")
                results.append({"text": best_value, "box": best_box})

        return results

    @classmethod
    def read_all_text_profiles_from_path(
        cls,
        img_path: str,
        remove_blanks: bool = True,
        fx: float = 2.0,
        fy: float = 2.0,
        profile_observer: Optional[Callable[[str, List[str], List[Any], float, bool], None]] = None,
        **ocr_kwargs,
    ) -> Dict[str, Dict[str, list]]:
        """Return OCR data for every HSV profile instead of selecting one winner.

        Each profile's word geometry is converted back to the original image
        coordinate space, matching read_meaningful_text_from_path().
        This opt-in API leaves the existing single-best-profile API unchanged.
        """
        if not os.path.exists(img_path):
            logger.error(f"Image not found: {img_path}")
            return {}
        img = cv2.imread(img_path)
        if img is None:
            logger.error(f"Failed to load image: {img_path}")
            return {}
        if fx <= 0 or fy <= 0:
            raise ValueError("Image scale factors fx and fy must be greater than zero.")
        if fx != 1.0 or fy != 1.0:
            img = cv2.resize(img, (0, 0), fx=fx, fy=fy)

        results: Dict[str, Dict[str, list]] = {}
        diagnostics = []
        best_profile = None
        best_score = 0.0
        for name, hsv in cls.HSV_PROFILES.items():
            hsv_lower = np.array(hsv["lower"], dtype=np.uint8)
            hsv_upper = np.array(hsv["upper"], dtype=np.uint8)
            data = cls.mask_and_ocr(
                img, hsv_lower, hsv_upper, return_only="data", **ocr_kwargs
            )
            if remove_blanks:
                data = cls.remove_blanks_from_data(data)
                data = cls.clean_text_entries(data)
            words, confidences = cls._profile_scoring_inputs(data)
            score = cls._profile_quality_score(words, confidences)
            diagnostics.append((name, words, confidences, score))
            results[name] = data
            if score > best_score:
                best_score = score
                best_profile = name

        for data in results.values():
            for field, scale in (("left", fx), ("width", fx), ("top", fy), ("height", fy)):
                values = data.get(field)
                if values is not None:
                    data[field] = [
                        int(round(float(value) / scale)) for value in values
                    ]

        if profile_observer is not None:
            for name, words, confidences, score in diagnostics:
                try:
                    profile_observer(name, words, confidences, score, name == best_profile)
                except Exception:
                    logger.exception("OCR profile observer failed for '%s'", name)
        return results

    @staticmethod
    def _profile_scoring_inputs(
        data: Dict[str, List[Any]]
    ) -> Tuple[List[str], List[Any]]:
        """Return cleaned words and their matching confidence values."""
        text_entries = data.get("text", [])
        confidence_entries = data.get("conf", [])

        # If confidence data is not aligned with the OCR text rows, preserve
        # the legacy fallback behavior in _profile_quality_score.
        if len(confidence_entries) != len(text_entries):
            words = [str(text) for text in text_entries if str(text).strip()]
            return words, confidence_entries

        aligned_entries = [
            (str(text), confidence)
            for text, confidence in zip(text_entries, confidence_entries)
            if str(text).strip()
        ]
        return (
            [text for text, _ in aligned_entries],
            [confidence for _, confidence in aligned_entries],
        )

    @staticmethod
    def _profile_quality_score(words: List[str], confidences: List[Any]) -> float:
        """
        Score recognized text by character coverage weighted by Tesseract confidence.

        When confidence data is unavailable or incomplete, retain the legacy
        character-count score so callers using compatible OCR data are unaffected.
        """
        if not words:
            return 0.0

        legacy_score = float(sum(len(word) for word in words))
        if len(confidences) != len(words):
            return legacy_score

        try:
            confidence_values = [float(value) for value in confidences]
        except (TypeError, ValueError):
            return legacy_score

        if any(value < 0 or value > 100 for value in confidence_values):
            return legacy_score

        return sum(
            len(word) * confidence / 100.0
            for word, confidence in zip(words, confidence_values)
        )

    @classmethod
    def read_meaningful_text_from_path(
        cls,
        img_path: str,
        remove_blanks: bool = True,
        fx: float = 2.0,
        fy: float = 2.0,
        profile_observer: Optional[Callable[[str, List[str], List[Any], float, bool], None]] = None,
        **ocr_kwargs,
    ) -> Dict[str, list]:
        """
        Run OCR on a static image file using the best HSV profile.

        Candidate profiles are scored by recognized character coverage weighted
        by Tesseract's per-word confidence. If confidence data is unavailable,
        the legacy character-count score is used.

        Args:
            img_path: Path to the image.
            remove_blanks: Whether to clean the text output.
            fx: Horizontal image scale factor (2.0 by default; use 1.0 for
                images that are already scaled).
            fy: Vertical image scale factor (2.0 by default; use 1.0 for
                images that are already scaled).
            profile_observer: Optional callback receiving each profile's name,
                recognized words, confidences, score, and whether it was selected.
            ocr_kwargs: Additional OCR options such as config.

        Returns:
            OCR data dict with keys like 'text', 'left', 'top', etc.
        """
        if not os.path.exists(img_path):
            logger.error(f"Image not found: {img_path}")
            return {}

        img = cv2.imread(img_path)
        if img is None:
            logger.error(f"Failed to load image: {img_path}")
            return {}

        if fx <= 0 or fy <= 0:
            raise ValueError("Image scale factors fx and fy must be greater than zero.")

        if fx != 1.0 or fy != 1.0:
            img = cv2.resize(img, (0, 0), fx=fx, fy=fy)

        best_data = {}
        best_score = 0.0
        best_profile = None
        profile_results = []

        for name, hsv in cls.HSV_PROFILES.items():
            logger.debug(f"Trying profile '{name}' for image path OCR")

            hsv_lower = np.array(hsv["lower"], dtype=np.uint8)
            hsv_upper = np.array(hsv["upper"], dtype=np.uint8)

            data = cls.mask_and_ocr(img, hsv_lower, hsv_upper, return_only="data", **ocr_kwargs)

            if remove_blanks:
                data = cls.remove_blanks_from_data(data)
                data = cls.clean_text_entries(data)

            words, confidences = cls._profile_scoring_inputs(data)
            score = cls._profile_quality_score(words, confidences)

            confidence_summary = "confidence-weighted" if len(confidences) == len(words) else "legacy"
            logger.debug(
                f"Score for '{name}': {score:.2f} "
                f"({len(words)} words, {sum(len(word) for word in words)} characters, "
                f"{confidence_summary})"
            )
            profile_results.append((name, words, confidences, score))

            if score > best_score:
                best_data = data
                best_score = score
                best_profile = name

        if best_data:
            logger.info(f"Profile '{best_profile}' selected — quality score: {best_score:.2f}")
            # Tesseract reports boxes in the resized image's coordinate space.
            # Convert them back to the original input image so callers can use
            # the geometry with captures and regions based on the source image.
            for field, scale in (("left", fx), ("width", fx), ("top", fy), ("height", fy)):
                values = best_data.get(field)
                if values is not None:
                    best_data[field] = [
                        int(round(float(value) / scale)) for value in values
                    ]
        else:
            logger.warning("No usable OCR data extracted from image")

        if profile_observer is not None:
            for name, words, confidences, score in profile_results:
                try:
                    profile_observer(
                        name, words, confidences, score, name == best_profile
                    )
                except Exception:
                    logger.exception(
                        "OCR profile observer failed for profile '%s'", name
                    )

        return best_data
