# VisionCut 🧠📸

**VisionCut** is a modular Python toolkit for screen-based automation, OCR text extraction, and intelligent region analysis. It’s built for fast scripting, bot creation, and automated workflows using screen content.

---

## Features

- 📷 Screen capture & region slicing (`BoxCutter`)
- 🧾 OCR via Tesseract with HSV filtering and confidence-aware profile scoring
- 🧠 Intelligent search for text and values in screen regions
- 🔍 Directional matching & value association
- ⚡ Fast multi-profile filtering with meaningful text scoring
- 🧪 Optional Pytest integration for OCR validation

---

## Installation

```bash
pip install -r requirements.txt
```

Also install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and ensure it's on your system path.

---

## Example Usage

```python
from visioncut import BoxCutter, OCR

# Define a region of the screen to scan
region = BoxCutter().cut_area("tl")  # top-left quadrant

# OCR: Extract all meaningful text from the region
data = OCR.read_meaningful_text_fast(region)
print("Detected Text:", data["text"])

# Use the first entry as an anchor for demo purposes
anchor = data["text"][0] if data["text"] else None

if anchor:
    value = OCR.find_associated_value(region, anchor_text=anchor)
    print(f"Value next to '{anchor}':", value)
else:
    print("No text detected.")

```

---

## Folder Structure

```
visioncut/
├── boxcutter.py
├── ocr.py
├── screenutils.py
├── logger.py
tests/
└── test_ocr.py
```

---

## License

MIT License. Built with ❤️ for automation developers.
