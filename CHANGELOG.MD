# Changelog

All notable changes to this project will be documented in this file.

This project follows [Semantic Versioning](https://semver.org/)
and the [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) format.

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

