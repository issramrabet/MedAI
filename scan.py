import os, re, sys, tempfile
from pathlib import Path

EASYOCR_OK = False
CV2_OK = False
_reader = None

try:
    import easyocr
    from PIL import Image, ImageEnhance, ImageFilter
    EASYOCR_OK = True
    print("[scan.py] easyocr ready")
except ImportError as e:
    print(f"[scan.py] MISSING: pip install easyocr pillow")

try:
    import cv2
    import numpy as np
    CV2_OK = True
except ImportError:
    pass

def load_model():
    global _reader
    if _reader is not None:
        return True
    if not EASYOCR_OK:
        return False
    try:
        print("[scan.py] Loading EasyOCR (~100MB one-time)...")
        _reader = easyocr.Reader(['en'], gpu=False, verbose=False)
        print("[scan.py] EasyOCR ready!")
        return True
    except Exception as e:
        print(f"[scan.py] load failed: {e}")
        return False

def ocr_from_bytes(data: bytes, filename: str = "upload.jpg") -> dict:
    suffix = Path(filename).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data); tmp = f.name
    try:
        return ocr_image(tmp)
    finally:
        try: os.unlink(tmp)
        except: pass

def ocr_image(path: str) -> dict:
    empty = {"success": False, "raw_text": "", "lines": [], "structured": {}}
    if not load_model():
        return {**empty, "error": "Run: pip install easyocr pillow"}
    try:
        if CV2_OK:
            img = cv2.imread(path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.fastNlMeansDenoising(gray, h=10)
            proc = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 4)
        else:
            proc = path
        results = _reader.readtext(proc, detail=1, paragraph=False)
        results.sort(key=lambda r: r[0][0][1])
        lines = [t for (_, t, c) in results if c > 0.2 and t.strip()]
        raw = "\n".join(lines)
        return {"success": True, "raw_text": raw, "lines": lines, "structured": parse_medical(raw)}
    except Exception as e:
        return {**empty, "error": str(e)}

def parse_medical(text):
    fields = {k: "" for k in ["symptoms","diagnosis","treatment","prescription","vitals","doctor_notes"]}
    kw = {
        "symptoms":     ["symptom","complaint","c/o","cc:","presents with","hx:"],
        "diagnosis":    ["diagnosis","dx:","dx ","impression","assessment"],
        "treatment":    ["treatment","tx:","plan","management"],
        "prescription": ["prescription","rx:","rx ","medication","mg","tablet","sig:"],
        "vitals":       ["vital","bp:","bp ","hr:","temp:","spo2","weight","pulse"],
        "doctor_notes": ["note","remark","follow","refer","advice","p/e:"],
    }
    cur = "doctor_notes"
    for line in text.split("\n"):
        ll = line.lower().strip()
        if not ll: continue
        matched = False
        for field, keys in kw.items():
            for k in keys:
                if ll.startswith(k) or f" {k}" in ll[:35]:
                    cur = field
                    clean = re.sub(r"^"+re.escape(k)+r"\s*[:\-]?\s*","",line,flags=re.I).strip()
                    if clean: fields[cur] += (" " if fields[cur] else "") + clean
                    matched = True; break
            if matched: break
        if not matched:
            fields[cur] += (" " if fields[cur] else "") + line.strip()
    return {k: v.strip() for k,v in fields.items()}