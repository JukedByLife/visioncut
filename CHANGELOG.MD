# Changelog

All notable changes to this project will be documented in this file.

This project follows [Semantic Versioning](https://semver.org/)
and the [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) format.

---

## [Unreleased]\n\n### Added\n- Added an opt-in file OCR API that returns results from every HSV profile with original-image coordinates.\n- Added tests for candidate profile retention and coordinate normalization.\n\n## [0.2.0] - 2026-12-10

### Changed
- Improved static-image OCR profile selection by weighting recognized character coverage with Tesseract word confidence.
- Retained the legacy character-count scoring fallback when confidence data is unavailable or incomplete.
- Added 2x default upscaling for file-based OCR, with `fx`/`fy` overrides for images that are already scaled.
- Preserved the OCR return-data structure.

### Tests
- Added unit coverage for confidence-weighted scoring and legacy fallback behavior.

---

## [0.1.0] - 2025-07-06

### Added
- 📦 `BoxCutter`: Easy screen region slicing with resolution awareness
- 📸 `Capture`: Save screen regions as images
- 🧠 `OCR`: Text extraction from images with:
  - HSV profile support for filtering noise
  - Flexible `read_meaningful_text_fast()` scoring logic
  - Exact string match search with region return
  - Anchor-text-based value extraction in multiple directions
  - Image-based OCR method (`read_from_image_path`)
- 🧪 Testing:
  - Pytest-based test for verifying OCR functionality
  - Static noise test image included
- 📄 Project files:
  - `README.md` with examples
  - `.gitignore` and `requirements.txt`
  - `LICENSE` (MIT)

---

