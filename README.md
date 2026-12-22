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

## Selective OCR output

`OCR.mask_and_ocr()` keeps its legacy defaults. Use `return_only` when a
caller needs just one Tesseract result:

```python
text = OCR.mask_and_ocr(image, lower, upper)  # legacy text-only default
data = OCR.mask_and_ocr(image, lower, upper, return_only="data")
raw = OCR.mask_and_ocr(image, lower, upper, return_only="raw")
all_results = OCR.mask_and_ocr(image, lower, upper, return_data=True)
```

Supported `return_only` values are `"text"`, `"data"`, `"raw"`, and
`"all"`. The default remains text-only unless `return_data=True`, which
continues to return the legacy three-item tuple.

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
