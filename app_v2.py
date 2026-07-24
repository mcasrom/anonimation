# -*- coding: utf-8 -*-
"""
app_v2.py - Flask API para Anonimation (v2 - Vision Engine).

Nuevo pipeline:
  1. vision_engine (OpenCV + EasyOCR) -> Coordenadas geometricas
  2. llm_engine (LLM) -> Clasificacion + interpretacion
  3. rgpd_rules -> Reglas de minimizacion
  4. pdf_processor -> Procesamiento PDF
"""

import os
import uuid
import json
from flask import Flask, request, jsonify, render_template, send_file, url_for
from PIL import Image

from vision_engine import (
    analyze_document,
    get_field_boxes_from_vision,
    detect_excessive_fields_vision,
    VisionResult,
    EASYOCR_AVAILABLE,
)
from llm_engine import (
    classify_document,
    interpret_necessity,
    suggest_redactions,
    ai_available,
)
from rgpd_rules import DOCUMENT_TYPES, DocumentType, DocumentField, analyze_necessity
from pdf_processor import (
    pdf_to_images,
    redact_pdf_all_pages,
    PYMUPDF_AVAILABLE,
)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
app.config['JSON_AS_ASCII'] = False
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif', 'webp'}
ALLOWED_EXTENSIONS_PDF = ALLOWED_EXTENSIONS | {'pdf'}


def allowed_file(filename, pdf_ok=False):
    ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
    if pdf_ok:
        return ext in ALLOWED_EXTENSIONS_PDF
    return ext in ALLOWED_EXTENSIONS


def is_pdf(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() == 'pdf'


@app.route('/')
def index():
    doc_types_json = json.dumps({k: {"name": v.name_es, "fields": {
        fk: {"label": fv.label_es, "necessary": fv.strictly_necessary,
             "sensitivity": fv.sensitivity, "reason": fv.reason_if_excessive}
        for fk, fv in v.fields.items()
    }} for k, v in DOCUMENT_TYPES.items()})
    return render_template('index.html', doc_types=doc_types_json,
                           ai_available=ai_available(),
                           easyocr_available=EASYOCR_AVAILABLE)


@app.route('/api/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({"error": "No se envio ningun archivo"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Nombre de archivo vacio"}), 400
    if not allowed_file(file.filename, pdf_ok=True):
        return jsonify({"error": f"Formato no soportado."}), 400

    ext = file.filename.rsplit('.', 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    is_pdf_file = is_pdf(filename)
    if is_pdf_file:
        try:
            images = pdf_to_images(filepath, dpi=200)
            if not images:
                return jsonify({"success": False, "error": "No se pudieron leer las paginas del PDF."})
            first_page_img_path = filepath + "_page0.png"
            images[0].save(first_page_img_path)
            analyze_path = first_page_img_path
            page_count = len(images)
        except Exception as e:
            return jsonify({"success": False, "error": f"Error al procesar PDF: {str(e)}"})
    else:
        analyze_path = filepath
        page_count = 1

    vision_result = analyze_document(analyze_path)
    doc_type = vision_result.doc_type
    confidence = vision_result.confidence
    evidence = vision_result.evidence

    with open(analyze_path, 'rb') as f:
        img_bytes = f.read()

    llm_result = None
    if ai_available():
        try:
            llm_result = classify_document(img_bytes, ocr_text=vision_result.evidence)
            if llm_result and llm_result.get("document_type"):
                ai_doc_code = llm_result["document_type"]
                if ai_doc_code in DOCUMENT_TYPES:
                    llm_conf = llm_result.get("confidence", 0.5)
                    if llm_conf > confidence:
                        doc_type = DOCUMENT_TYPES[ai_doc_code]
                        confidence = llm_conf
                        evidence = "IA: " + llm_result.get("summary", "")
        except Exception:
            pass

    if doc_type is None:
        return jsonify({
            "success": False,
            "error": "No se pudo detectar el tipo de documento.",
            "ocr_evidence": evidence,
        })

    analysis = analyze_necessity(doc_type)
    necessary_keys = [k for k, v in doc_type.fields.items() if v.strictly_necessary]
    excessive_keys = [k for k, v in doc_type.fields.items() if not v.strictly_necessary]

    img = Image.open(analyze_path)
    img_w, img_h = img.size
    preview_boxes = get_field_boxes_from_vision(vision_result, doc_type, excessive_keys)

    result = {
        "success": True,
        "session_id": filename,
        "document_type": doc_type.code,
        "document_name": doc_type.name_es,
        "confidence": confidence,
        "evidence": evidence,
        "analysis": analysis,
        "necessary_fields": necessary_keys,
        "excessive_fields": excessive_keys,
        "preview_boxes": preview_boxes,
        "image_width": img_w,
        "image_height": img_h,
        "is_pdf": is_pdf_file,
        "page_count": page_count,
        "ocr_used": vision_result.easyocr_used,
        "llm_used": llm_result is not None,
    }

    if is_pdf_file:
        result["first_page_url"] = url_for('get_result', filename=os.path.basename(analyze_path))

    return jsonify(result)


@app.route('/api/preview', methods=['POST'])
def preview_boxes():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON invalido"}), 400
    session_id = data.get('session_id')
    doc_type_code = data.get('document_type')
    fields_to_show = data.get('fields_to_show', [])
    if not session_id or not doc_type_code:
        return jsonify({"error": "Faltan parametros"}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
    if not os.path.exists(filepath):
        return jsonify({"error": "Sesion no encontrada."}), 404

    analyze_path = filepath
    if is_pdf(session_id):
        page0_path = filepath + "_page0.png"
        if os.path.exists(page0_path):
            analyze_path = page0_path

    doc_type = DOCUMENT_TYPES.get(doc_type_code)
    if not doc_type:
        return jsonify({"error": "Tipo de documento no reconocido"}), 400

    vision_result = analyze_document(analyze_path)
    boxes = get_field_boxes_from_vision(vision_result, doc_type, fields_to_show)

    return jsonify({
        "success": True,
        "boxes": boxes,
        "image_width": vision_result.img_w,
        "image_height": vision_result.img_h,
    })


@app.route('/api/redact', methods=['POST'])
def redact():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON invalido"}), 400

    session_id = data.get('session_id')
    fields_to_redact = data.get('fields_to_redact', [])
    doc_type_code = data.get('document_type')
    mode = data.get('mode', 'watermark')

    if not session_id or not doc_type_code:
        return jsonify({"error": "Faltan parametros requeridos"}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
    if not os.path.exists(filepath):
        return jsonify({"error": "Sesion no encontrada."}), 404

    is_pdf_file = is_pdf(session_id)
    analyze_path = filepath
    if is_pdf_file:
        p0 = filepath + "_page0.png"
        if os.path.exists(p0):
            analyze_path = p0

    doc_type = DOCUMENT_TYPES.get(doc_type_code)
    if doc_type is None:
        return jsonify({"error": "Tipo de documento no reconocido"}), 400

    if mode not in ('blur', 'redact', 'watermark'):
        mode = 'watermark'

    vision_result = analyze_document(analyze_path)
    boxes_dict = get_field_boxes_from_vision(vision_result, doc_type, fields_to_redact)
    redact_boxes = [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in boxes_dict.values()]

    if is_pdf_file and PYMUPDF_AVAILABLE:
        page_boxes = {0: redact_boxes}
        result_path = filepath + "_redacted.pdf"
        redact_pdf_all_pages(filepath, page_boxes, mode=mode, output_path=result_path)
        return jsonify({
            "success": True,
            "result_url": url_for('get_result', filename=os.path.basename(result_path)),
            "redacted_fields": fields_to_redact,
            "preserved_fields": [k for k in doc_type.fields if k not in fields_to_redact],
        })

    from document_analyzer import redact_field_boxes
    img = Image.open(analyze_path)
    result_img = redact_field_boxes(img, redact_boxes, mode=mode)
    result_path = filepath + "_redacted.png"
    result_img.save(result_path)

    return jsonify({
        "success": True,
        "result_url": url_for('get_result', filename=os.path.basename(result_path)),
        "redacted_fields": fields_to_redact,
        "preserved_fields": [k for k in doc_type.fields if k not in fields_to_redact],
    })


@app.route('/api/auto-redact', methods=['POST'])
def auto_redact():
    if 'file' not in request.files:
        return jsonify({"error": "No se envio ningun archivo"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Nombre de archivo vacio"}), 400
    if not allowed_file(file.filename, pdf_ok=True):
        return jsonify({"error": f"Formato no soportado."}), 400

    ext = file.filename.rsplit('.', 1)[1].lower()
    session_id = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
    file.save(filepath)

    analyze_path = filepath
    if is_pdf(session_id):
        try:
            images = pdf_to_images(filepath, dpi=200)
            if not images:
                return jsonify({"success": False, "error": "No se pudieron leer las paginas del PDF."})
            analyze_path = filepath + "_page0.png"
            images[0].save(analyze_path)
        except Exception as e:
            return jsonify({"success": False, "error": f"Error al procesar PDF: {str(e)}"})

    img = Image.open(analyze_path)
    w, h = img.size

    vision_result = analyze_document(analyze_path)
    doc_type = vision_result.doc_type
    confidence = vision_result.confidence
    evidence = vision_result.evidence
    doc_name = doc_type.name_es if doc_type else "Documento"

    with open(analyze_path, 'rb') as f:
        img_bytes = f.read()

    if ai_available():
        try:
            llm_result = classify_document(img_bytes, ocr_text=vision_result.evidence)
            if llm_result and llm_result.get("document_type"):
                ai_doc_code = llm_result["document_type"]
                if ai_doc_code in DOCUMENT_TYPES:
                    doc_type = DOCUMENT_TYPES[ai_doc_code]
                    confidence = llm_result.get("confidence", 0.5)
                    doc_name = llm_result.get("document_name", doc_type.name_es)
                    evidence = "IA: " + llm_result.get("summary", "")
        except Exception:
            pass

    if doc_type is None:
        return jsonify({
            "success": False,
            "error": "No se pudo detectar el tipo de documento.",
            "ocr_evidence": evidence,
        })

    content_boxes, found_field_keys = detect_excessive_fields_vision(vision_result, doc_type)

    detected_fields = []
    redact_boxes = []

    if content_boxes:
        redact_boxes = content_boxes
        for key in found_field_keys:
            detected_fields.append({
                "key": key,
                "label": doc_type.fields.get(key, DocumentField(key, key, key, False, "medium")).label_es,
                "sensitive": True,
            })
    else:
        boxes_dict = get_field_boxes_from_vision(vision_result, doc_type, list(doc_type.excessive_fields().keys()))
        for key, b in boxes_dict.items():
            redact_boxes.append((b["x1"], b["y1"], b["x2"], b["y2"]))
            detected_fields.append({
                "key": key,
                "label": doc_type.fields.get(key, DocumentField(key, key, key, False, "medium")).label_es,
                "sensitive": True,
            })

    if not redact_boxes:
        result_path = filepath + "_redacted.png"
        img.save(result_path)
        return jsonify({
            "success": True,
            "result_url": url_for('get_result', filename=os.path.basename(result_path)),
            "document_name": doc_name,
            "redacted_fields": [],
            "detected_fields": [],
            "warning": "No se detectaron campos que redactar.",
        })

    from document_analyzer import redact_field_boxes
    result_img = redact_field_boxes(img, redact_boxes, mode='redact')
    result_path = filepath + "_redacted.png"
    result_img.save(result_path)

    return jsonify({
        "success": True,
        "result_url": url_for('get_result', filename=os.path.basename(result_path)),
        "document_name": doc_name,
        "document_type": doc_type.code if doc_type else None,
        "confidence": confidence,
        "evidence": evidence,
        "redacted_fields": [f["label"] or f["key"] for f in detected_fields],
        "detected_fields": detected_fields,
        "template_boxes": [
            {"key": f["key"], "label": f["label"],
             "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
            for f, b in zip(detected_fields, redact_boxes)
        ] if detected_fields else [],
    })


@app.route('/api/result/<filename>')
def get_result(filename):
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "Archivo no encontrado"}), 404
    mime = 'application/pdf' if filename.lower().endswith('.pdf') else 'image/png'
    return send_file(filepath, mimetype=mime)


@app.route('/api/analyze-general', methods=['POST'])
def analyze_general():
    if 'file' not in request.files:
        return jsonify({"error": "No se envio ningun archivo"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Nombre de archivo vacio"}), 400
    if not allowed_file(file.filename, pdf_ok=True):
        return jsonify({"error": f"Formato no soportado."}), 400

    ext = file.filename.rsplit('.', 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    is_pdf_file = is_pdf(filename)
    if is_pdf_file:
        try:
            images = pdf_to_images(filepath, dpi=200)
            if not images:
                return jsonify({"success": False, "error": "No se pudieron leer las paginas del PDF."})
            analyze_path = filepath + "_page0.png"
            images[0].save(analyze_path)
            page_count = len(images)
        except Exception as e:
            return jsonify({"success": False, "error": f"Error al procesar PDF: {str(e)}"})
    else:
        analyze_path = filepath
        page_count = 1

    vision_result = analyze_document(analyze_path)

    with open(analyze_path, 'rb') as f:
        img_bytes = f.read()

    llm_suggestions = None
    if ai_available():
        try:
            llm_suggestions = suggest_redactions(
                vision_result.doc_type.code if vision_result.doc_type else "other",
                list(vision_result.fields.keys()),
                ocr_text=vision_result.evidence,
            )
        except Exception:
            pass

    return jsonify({
        "success": True,
        "session_id": filename,
        "is_pdf": is_pdf_file,
        "page_count": page_count,
        "image_width": vision_result.img_w,
        "image_height": vision_result.img_h,
        "ocr_text": vision_result.evidence[:2000],
        "llm_suggestions": llm_suggestions,
        "ai_available": ai_available(),
        "easyocr_available": EASYOCR_AVAILABLE,
        "fields": [
            {"key": "full_document", "label": "Documento completo", "sensitive": False},
        ],
    })


@app.route('/api/redact-general', methods=['POST'])
def redact_general():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON invalido"}), 400

    session_id = data.get('session_id')
    regions = data.get('regions', [])
    mode = data.get('mode', 'watermark')

    if not session_id:
        return jsonify({"error": "Faltan parametros requeridos"}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
    if not os.path.exists(filepath):
        return jsonify({"error": "Sesion no encontrada."}), 404

    if mode not in ('blur', 'redact', 'watermark'):
        mode = 'watermark'

    is_pdf_file = is_pdf(session_id)

    if is_pdf_file and PYMUPDF_AVAILABLE:
        page_boxes = {}
        for r in regions:
            pn = r.get('page', 0)
            if pn not in page_boxes:
                page_boxes[pn] = []
            page_boxes[pn].append((r['x1'], r['y1'], r['x2'], r['y2']))
        result_path = filepath + "_redacted.pdf"
        redact_pdf_all_pages(filepath, page_boxes, mode=mode, output_path=result_path)
        return jsonify({
            "success": True,
            "result_url": url_for('get_result', filename=os.path.basename(result_path)),
            "regions_redacted": len(regions),
        })

    analyze_path = filepath
    if is_pdf_file:
        p0 = filepath + "_page0.png"
        if os.path.exists(p0):
            analyze_path = p0

    from document_analyzer import redact_field_boxes
    img = Image.open(analyze_path)
    boxes = [(r['x1'], r['y1'], r['x2'], r['y2']) for r in regions]
    result_img = redact_field_boxes(img, boxes, mode=mode)
    result_path = filepath + "_redacted.png"
    result_img.save(result_path)

    return jsonify({
        "success": True,
        "result_url": url_for('get_result', filename=os.path.basename(result_path)),
        "regions_redacted": len(regions),
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
