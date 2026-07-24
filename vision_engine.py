# -*- coding: utf-8 -*-
"""
vision_engine.py - Motor de visión para anonimización de documentos.

Pipeline:
  1. Preprocesamiento con OpenCV (binarización, denoise, deskew)
  2. OCR con EasyOCR (texto + bounding boxes)
  3. Matching de campos por regex + posición relativa
  4. Fallback a field_templates.json

Este módulo reemplaza la funcionalidad geométrica de ai_detector.py.
El LLM solo se usa para CLASIFICACIÓN, no para coordenadas.
"""

import os
import re
import json
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

from rgpd_rules import DOCUMENT_TYPES, DocumentType


# ============================================================
# Configuración
# ============================================================

_TEMPLATES_DIR = os.path.dirname(__file__)
_TEMPLATES_PATH = os.path.join(_TEMPLATES_DIR, "field_templates.json")

_reader = None  # Lazy init de EasyOCR


def _get_reader():
    """Lazy-init de EasyOCR reader (carga modelos una sola vez)."""
    global _reader
    if _reader is None and EASYOCR_AVAILABLE:
        _reader = easyocr.Reader(
            ['es', 'en'],
            gpu=False,
            verbose=False,
            model_storage_directory='/tmp/easyocr_models'
        )
    return _reader


# ============================================================
# Preprocesamiento OpenCV
# ============================================================

def preprocess_image(img: Image.Image) -> np.ndarray:
    """
    Preprocesa imagen para mejorar OCR.
    Pipeline: grayscale → denoise → adaptive threshold → morphological cleanup.
    """
    arr = np.array(img.convert('RGB'))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(gray, h=12, templateWindowSize=7,
                                         searchWindowSize=21)

    # Adaptive threshold (binarización)
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10
    )

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    return cleaned


def detect_document_border(img: Image.Image) -> Optional[np.ndarray]:
    """
    Detecta los bordes del documento en la imagen.
    Retorna los 4 corners del documento o None.
    """
    arr = np.array(img.convert('RGB'))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    img_area = arr.shape[0] * arr.shape[1]

    if cv2.contourArea(largest) < img_area * 0.1:
        return None

    epsilon = 0.02 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)

    if len(approx) == 4:
        return approx.reshape(4, 2)
    return None


def deskew_image(img: Image.Image) -> Image.Image:
    """Corrige la inclinación de la imagen del documento."""
    arr = np.array(img.convert('RGB'))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100,
                            minLineLength=100, maxLineGap=10)

    if lines is None:
        return img

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 15:
            angles.append(angle)

    if not angles:
        return img

    median_angle = np.median(angles)

    if abs(median_angle) < 0.5:
        return img

    h, w = arr.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(arr, M, (w, h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)

    return Image.fromarray(rotated)


# ============================================================
# OCR con EasyOCR
# ============================================================

@dataclass
class OCRWord:
    """Una palabra detectada por OCR con su bounding box."""
    text: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


def run_easyocr(img: Image.Image) -> List[OCRWord]:
    """
    Ejecuta EasyOCR sobre la imagen y retorna palabras con coordenadas.
    """
    reader = _get_reader()
    if reader is None:
        return []

    arr = np.array(img.convert('RGB'))
    results = reader.readtext(arr, detail=1, paragraph=False)

    words = []
    for (bbox, text, conf) in results:
        if not text.strip() or conf < 0.1:
            continue
        # EasyOCR retorna bbox como [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        words.append(OCRWord(
            text=text.strip(),
            x1=min(xs), y1=min(ys),
            x2=max(xs), y2=max(ys),
            confidence=conf
        ))

    return words


# ============================================================
# Detección de campos por contenido
# ============================================================

# Patrones de labels (etiquetas que preceden al valor)
FIELD_LABELS = {
    "dni_number": [
        r'DNI', r'DOCUMENTO', r'IDENTIDAD', r'ID\s*[Nn][úu]',
        r'N[úu]mero\s*(?:de\s*)?DNI',
    ],
    "nie_number": [
        r'NIE', r'EXTRANJERO', r'IDENTIDAD\s*EXTRANJER',
    ],
    "passport_number": [
        r'PASAPORTE', r'PASSPORT', r'N[úu]mero\s*Pasaporte',
        r'Document\s*N[uú]m',
    ],
    "license_number": [
        r'PERMISO', r'CONDUCIR', r'LICENCIA', r'LICENSE',
        r'DRIVING',
    ],
    "health_number": [
        r'SANITARIA', r'SEGURIDAD\s*SOCIAL', r'SNS', r'AFILIACI[OÓ]N',
        r'N[úu]mero\s*(?:de\s*)?Afiliaci',
    ],
    "card_number": [
        r'SOPORTE', r'TARJETA\s*DE\s*RESIDENCIA', r'RESIDENCIA',
        r'N[úu]mero\s*(?:de\s*)?Tarjeta',
    ],
    "support_number": [
        r'SOPORTE', r'N[UÚ]M\.?\s*SOP', r'Support',
    ],
    "dob": [
        r'NACIMIENTO', r'BIRTH', r'F[EÉ]\.?\s*NAC',
        r'Date\s*of\s*Birth', r'DOB',
    ],
    "address": [
        r'DOMICILIO', r'DIRECCI[OÓ]N', r'ADDRESS', r'CALLE', r'AVDA',
        r'C/', r'PLAZA', r'PASEO', r'CTRA', r'CARRETERA', r'RUA', r'CAMINO',
        r'LOCALIDAD', r'MUNICIPIO',
    ],
    "expiration_date": [
        r'CADUCIDAD', r'VALIDEZ', r'EXPIRY', r'EXPIRATION', r'F[EÉ]\.?\s*VAL',
        r'Date\s*of\s*Expiry', r'VALID\s*UNTIL',
    ],
    "issue_date": [
        r'EMISI[OÓ]N', r'EXPEDICI[OÓ]N', r'ISSUE', r'F[EÉ]CHA\s*EMISI',
        r'Date\s*of\s*Issue',
    ],
    "full_name": [
        r'APELLIDOS?\s*(?:Y\s*NOMBRE|NOMBRE)',
        r'NAME', r'NOMBRE\s*(?:COMPLETO)?',
    ],
    "gender": [
        r'SEXO', r'G[EÉ]NERO', r'Gender', r'Sex',
    ],
    "nationality": [
        r'NACIONALIDAD', r'NATIONALITY', r'Nacional',
    ],
    "father_name": [
        r'NOMBRE\s*(?:DEL\s*)?PADRE', r'Father',
    ],
    "mother_name": [
        r'NOMBRE\s*(?:DE\s*LA\s*)?MADRE', r'Mother',
    ],
    "signature": [
        r'FIRMA', r'SIGNATURE',
    ],
    "pob": [
        r'LUGAR\s*DE\s*NACIMIENTO', r'PLACE\s*OF\s*BIRTH', r'POB',
    ],
}

# Patrones de valores (el contenido del campo)
VALUE_PATTERNS = {
    "dni_number": re.compile(r'\d{7,8}[A-Za-z]'),
    "nie_number": re.compile(r'[XYZ]\d{7}[A-Za-z]'),
    "passport_number": re.compile(r'[A-Z]{3}\d{6}'),
    "license_number": re.compile(r'\d{8,10}'),
    "health_number": re.compile(r'\d{8,12}'),
    "card_number": re.compile(r'[A-Z]?\d{7,10}'),
    "support_number": re.compile(r'[A-Z]?\d{6,10}'),
    "dob": re.compile(r'\d{2}[/\-\.]\d{2}[/\-\.]\d{4}'),
    "expiration_date": re.compile(r'\d{2}[/\-\.]\d{2}[/\-\.]\d{4}'),
    "issue_date": re.compile(r'\d{2}[/\-\.]\d{2}[/\-\.]\d{4}'),
    "email": re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'),
    "phone": re.compile(r'(?:\+34|0034)?[\s\-]?[679]\d{2}[\s\-]?\d{3}[\s\-]?\d{3}'),
}

# Mapeo de tipo de contenido detectado a campo del sistema
CONTENT_TO_FIELD = {
    "dni_number": "dni_number",
    "nie_number": "nie_number",
    "passport_number": "passport_number",
    "license_number": "license_number",
    "health_number": "health_number",
    "card_number": "card_number",
    "support_number": "support_number",
    "dob": "dob",
    "address": "address",
    "email": "email",
    "phone": "phone",
    "full_name": "full_name",
    "gender": "gender",
    "nationality": "nationality",
    "father_name": "father_name",
    "mother_name": "mother_name",
    "signature": "signature",
    "pob": "pob",
}


def detect_fields_by_content(words: List[OCRWord], img_w: int, img_h: int) -> Dict[str, Dict[str, Any]]:
    """
    Detecta campos del documento buscando labels y valores en el OCR.
    Retorna dict con key → {x1, y1, x2, y2, text, confidence, method}.
    """
    result = {}
    used_words = set()

    # Paso 1: Buscar labels y asociar valores cercanos
    for field_name, label_patterns in FIELD_LABELS.items():
        label_indices = []
        for idx, word in enumerate(words):
            if idx in used_words:
                continue
            for pat in label_patterns:
                if re.search(pat, word.text, re.IGNORECASE):
                    label_indices.append(idx)
                    break

        if not label_indices:
            continue

        # Buscar valor candidato cerca del label
        value_candidates = []
        for li in label_indices:
            label = words[li]
            for j, wd in enumerate(words):
                if j == li or j in used_words:
                    continue

                # El valor debe estar a la misma altura o línea
                dy = abs(wd.y1 - label.y1)
                dx = wd.x1 - label.x2

                # Misma línea (dy < 30px) y a la derecha del label (dx > -15)
                if dy < 30 and dx >= -15:
                    value_candidates.append((dx, dy, j, wd))

        # Ordenar por cercanía
        value_candidates.sort(key=lambda c: (abs(c[1]), abs(c[0])))

        # Filtrar según tipo de campo
        picked = []
        for dx, dy, cj, cw in value_candidates[:5]:
            if field_name in ("dni_number", "nie_number", "passport_number",
                              "license_number", "health_number", "card_number",
                              "support_number"):
                if not re.search(r'\d', cw.text):
                    continue
            if field_name == "full_name":
                # El nombre debe tener al menos 2 palabras o ser largo
                if len(cw.text) < 3:
                    continue
            picked.append(cw)
            used_words.add(cj)
            if len(picked) >= 3:
                break

        if picked:
            xs = [cw.x1 for cw in picked]
            ys = [cw.y1 for cw in picked]
            x2s = [cw.x2 for cw in picked]
            y2s = [cw.y2 for cw in picked]
            result[field_name] = {
                "x1": min(xs) / img_w, "y1": min(ys) / img_h,
                "x2": max(x2s) / img_w, "y2": max(y2s) / img_h,
                "text": " ".join(cw.text for cw in picked),
                "confidence": max(cw.confidence for cw in picked),
                "method": "label_match",
            }

    # Paso 2: Buscar valores por patrón regex (sin label)
    for field_name, pattern in VALUE_PATTERNS.items():
        if field_name in result:
            continue
        for idx, wd in enumerate(words):
            if idx in used_words:
                continue
            if pattern.search(wd.text) and wd.confidence >= 0.3:
                result[field_name] = {
                    "x1": wd.x1 / img_w, "y1": wd.y1 / img_h,
                    "x2": wd.x2 / img_w, "y2": wd.y2 / img_h,
                    "text": wd.text,
                    "confidence": wd.confidence,
                    "method": "regex_match",
                }
                used_words.add(idx)
                break

    return result


def detect_text_zones(words: List[OCRWord], img_w: int, img_h: int) -> List[Dict[str, Any]]:
    """
    Detecta zonas de texto agrupadas por proximidad.
    Útil para identificar bloques de dirección, nombre, etc.
    """
    if not words:
        return []

    # Agrupar palabras por línea (similar y1)
    lines = []
    sorted_words = sorted(words, key=lambda w: (w.y1, w.x1))

    current_line = [sorted_words[0]]
    for w in sorted_words[1:]:
        if abs(w.y1 - current_line[-1].y1) < 20:
            current_line.append(w)
        else:
            lines.append(current_line)
            current_line = [w]
    lines.append(current_line)

    zones = []
    for line_words in lines:
        xs = [w.x1 for w in line_words]
        ys = [w.y1 for w in line_words]
        x2s = [w.x2 for w in line_words]
        y2s = [w.y2 for w in line_words]
        text = " ".join(w.text for w in line_words)

        zones.append({
            "x1": min(xs) / img_w,
            "y1": min(ys) / img_h,
            "x2": max(x2s) / img_w,
            "y2": max(y2s) / img_h,
            "text": text,
            "word_count": len(line_words),
        })

    return zones


# ============================================================
# Detección de tipo de documento
# ============================================================

def detect_document_type_vision(words: List[OCRWord], img_w: int, img_h: int) -> Tuple[Optional[DocumentType], float, str]:
    """
    Detecta tipo de documento usando palabras OCR y ratio de aspecto.
    Retorna (doc_type, confidence, evidence).
    """
    full_text = " ".join(w.text for w in words)
    best_match = None
    best_score = 0.0
    evidence = []

    for code, doc_type in DOCUMENT_TYPES.items():
        all_hits = []
        key_hits = []

        for keyword in doc_type.templates:
            if keyword.lower() in full_text.lower():
                all_hits.append(keyword)

        for term in doc_type.key_terms:
            if term.lower() in full_text.lower():
                key_hits.append(term)

        if all_hits or key_hits:
            n_templates = max(len(doc_type.templates), 1)
            n_keys = max(len(doc_type.key_terms), 1)

            term_score = len(all_hits) / (n_templates * 0.12)
            key_bonus = len(key_hits) / max(n_keys * 0.25, 1)
            score = min(term_score * 0.35 + key_bonus * 0.65, 1.0)

            if score > best_score:
                best_score = score
                best_match = doc_type
                evidence = all_hits + [f"★{k}" for k in key_hits]

    # Fallback: ratio de aspecto
    if best_match is None or best_score < 0.3:
        ratio = img_w / img_h if img_h > 0 else 0
        for code, doc_type in DOCUMENT_TYPES.items():
            rmin, rmax = doc_type.aspect_ratio_range
            if rmin <= ratio <= rmax:
                if best_match is None:
                    best_match = doc_type
                    best_score = 0.3
                    evidence.append(f"aspect_ratio({ratio:.2f})")
                elif best_score < 0.5:
                    best_score = max(best_score, 0.35)
                    evidence.append(f"aspect_ratio({ratio:.2f})")

    if best_match is None:
        return None, 0.0, "No se detectó tipo de documento. Texto OCR:\n" + full_text[:300]

    return best_match, best_score, f"Tipo: {best_match.name_es} | Confianza: {best_score*100:.0f}% | Evidencia: {', '.join(evidence[:5])}"


# ============================================================
# API Principal
# ============================================================

@dataclass
class VisionResult:
    """Resultado del análisis visual del documento."""
    doc_type: Optional[DocumentType]
    confidence: float
    evidence: str
    fields: Dict[str, Dict[str, Any]]
    words: List[OCRWord]
    zones: List[Dict[str, Any]]
    img_w: int
    img_h: int
    easyocr_used: bool


def analyze_document(image_path: str) -> VisionResult:
    """
    Analiza un documento usando OpenCV + EasyOCR.
    
    Pipeline:
    1. Cargar imagen
    2. Preprocesar (OpenCV)
    3. OCR con EasyOCR (texto + coordenadas)
    4. Detectar tipo de documento
    5. Detectar campos por contenido
    6. Retornar resultado estructurado
    """
    img = Image.open(image_path)
    img_w, img_h = img.size

    # Preprocesar
    processed = preprocess_image(img)
    processed_pil = Image.fromarray(processed)

    # OCR con EasyOCR
    words = []
    easyocr_used = False
    if EASYOCR_AVAILABLE:
        try:
            words = run_easyocr(processed_pil)
            easyocr_used = len(words) > 0
        except Exception:
            pass

    # Fallback: si EasyOCR no retornó nada, intentar con imagen original
    if not words and EASYOCR_AVAILABLE:
        try:
            words = run_easyocr(img)
            easyocr_used = len(words) > 0
        except Exception:
            pass

    # Detectar tipo de documento
    doc_type, confidence, evidence = detect_document_type_vision(words, img_w, img_h)

    # Detectar campos
    fields = detect_fields_by_content(words, img_w, img_h)

    # Detectar zonas de texto
    zones = detect_text_zones(words, img_w, img_h)

    return VisionResult(
        doc_type=doc_type,
        confidence=confidence,
        evidence=evidence,
        fields=fields,
        words=words,
        zones=zones,
        img_w=img_w,
        img_h=img_h,
        easyocr_used=easyocr_used,
    )


def get_field_boxes_from_vision(result: VisionResult, doc_type: DocumentType,
                                 fields_to_highlight: List[str]) -> Dict[str, Dict[str, int]]:
    """
    Genera bounding boxes para campos a resaltar.
    Usa coordenadas de EasyOCR si están disponibles, fallback a templates.
    """
    boxes = {}

    # Primero: usar campos detectados por OCR
    for field_key in fields_to_highlight:
        if field_key in result.fields:
            f = result.fields[field_key]
            boxes[field_key] = {
                "x1": int(f["x1"] * result.img_w),
                "y1": int(f["y1"] * result.img_h),
                "x2": int(f["x2"] * result.img_w),
                "y2": int(f["y2"] * result.img_h),
                "w": result.img_w, "h": result.img_h,
                "method": "ocr",
            }

    # Segundo: fallback a templates
    templates = _load_templates()
    doc_template = templates.get(doc_type.code, {}).get("fields", {})

    for field_key in fields_to_highlight:
        if field_key in boxes:
            continue
        if field_key in doc_template:
            coords = doc_template[field_key]
            if isinstance(coords, list) and len(coords) == 4:
                fx1, fy1, fx2, fy2 = coords
                boxes[field_key] = {
                    "x1": int(fx1 * result.img_w),
                    "y1": int(fy1 * result.img_h),
                    "x2": int(fx2 * result.img_w),
                    "y2": int(fy2 * result.img_h),
                    "w": result.img_w, "h": result.img_h,
                    "method": "template",
                }

    return boxes


def detect_excessive_fields_vision(result: VisionResult,
                                    doc_type: DocumentType) -> Tuple[List[tuple], List[str]]:
    """
    Detecta campos excesivos (a redactar) usando OCR + templates.
    Retorna (boxes_list, found_keys).
    """
    excessive_keys = set(doc_type.excessive_fields().keys())
    boxes = []
    found_keys = []

    # Usar campos detectados por OCR
    for content_type, content_data in result.fields.items():
        field_key = CONTENT_TO_FIELD.get(content_type)
        if field_key is None:
            continue
        if field_key in excessive_keys and field_key not in found_keys:
            bx1 = int(content_data["x1"] * result.img_w)
            by1 = int(content_data["y1"] * result.img_h)
            bx2 = int(content_data["x2"] * result.img_w)
            by2 = int(content_data["y2"] * result.img_h)
            margin = max(int(min(result.img_w, result.img_h) * 0.015), 3)
            bx1 = max(0, bx1 - margin)
            by1 = max(0, by1 - margin)
            bx2 = min(result.img_w, bx2 + margin)
            by2 = min(result.img_h, by2 + margin)
            boxes.append((bx1, by1, bx2, by2))
            found_keys.append(field_key)

    # Fallback a templates para campos no detectados
    templates = _load_templates()
    doc_template = templates.get(doc_type.code, {}).get("fields", {})

    for key in excessive_keys:
        if key in found_keys:
            continue
        if key in doc_template:
            coords = doc_template[key]
            if isinstance(coords, list) and len(coords) == 4:
                fx1, fy1, fx2, fy2 = coords
                # Ajustes específicos por tipo de campo
                if key == "signature":
                    fx1 = 0.5
                    fx2 = 0.95
                if key == "photo":
                    continue  # No redactar foto por template
                boxes.append((
                    int(fx1 * result.img_w), int(fy1 * result.img_h),
                    int(fx2 * result.img_w), int(fy2 * result.img_h)
                ))
                found_keys.append(key)

    return boxes, found_keys


# ============================================================
# Utilidades
# ============================================================

_templates_cache = None


def _load_templates() -> Dict:
    global _templates_cache
    if _templates_cache is not None:
        return _templates_cache
    if os.path.exists(_TEMPLATES_PATH):
        with open(_TEMPLATES_PATH, "r", encoding="utf-8") as f:
            _templates_cache = json.load(f)
    else:
        _templates_cache = {}
    return _templates_cache


def get_ocr_text(image_path: str) -> str:
    """Retorna el texto OCR completo de una imagen."""
    img = Image.open(image_path)
    result = analyze_document(image_path)
    return " ".join(w.text for w in result.words)
