# -*- coding: utf-8 -*-
"""
llm_engine.py - Motor LLM para clasificación e interpretación de documentos.

IMPORTANTE: Este módulo NO provee coordenadas geométricas.
Su función es:
  1. Clasificar tipo de documento (confirmar/refutar OCR)
  2. Interpretar contexto (qué campos son sensibles en este caso)
  3. Validar si un campo detectado es realmente sensible
  4. Proporcionar explicaciones RGPD

Las coordenadas las provee vision_engine.py (OpenCV + EasyOCR).
"""

import os
import base64
import json
from typing import Optional, Dict, Any

import requests

from rgpd_rules import DOCUMENT_TYPES, DocumentType


# ============================================================
# Configuración
# ============================================================

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

GROQ_VISION_MODEL = "llama-3.2-90b-vision-preview"
GROQ_TEXT_MODEL = "llama-3.3-70b-versatile"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_FALLBACK_MODELS = ["gemini-2.0-flash", "gemini-2.5-flash", "gemini-3-flash-preview"]


# ============================================================
# Prompts (SIN pedir coordenadas)
# ============================================================

# Prompt para CLASIFICAR tipo de documento
CLASSIFY_PROMPT = """Analiza esta imagen de un documento de identidad.
Clasifica el tipo de documento y lista los campos visibles.

IMPORTANTE: NO necesito coordenadas ni posiciones.
Solo necesito:
1. Tipo de documento
2. Campos visibles (nombre, número, fecha, etc.)
3. Qué campos son sensibles según RGPD

Responde SOLO con JSON válido:
{
  "document_type": "dni|nie|passport|driving_license|residence_card|health_card|padron|invoice|contract|other",
  "document_name": "nombre descriptivo en español",
  "confidence": 0.0-1.0,
  "visible_fields": ["full_name", "dni_number", "dob", ...],
  "sensitive_fields": ["dni_number", "address", "dob", ...],
  "summary": "breve descripción del documento"
}

Campos posibles: full_name, dni_number, nie_number, card_number, passport_number,
license_number, health_number, support_number, address, dob, gender, nationality,
expiration_date, issue_date, signature, father_name, mother_name, pob, photo,
email, phone, document_type."""


# Prompt para INTERPRETAR contexto (qué campos son realmente sensibles)
INTERPRET_PROMPT = """Analiza este documento de identidad y su contexto de uso.
El usuario quiere compartir este documento para un trámite específico.

Determina qué campos SON NECESARIOS para el trámite y cuáles NO.
Según el principio de minimización de datos (RGPD Art. 5), solo se deben
compartir los datos estrictamente necesarios.

Responde SOLO con JSON válido:
{
  "necessary_fields": ["campo1", "campo2"],
  "unnecessary_fields": ["campo3", "campo4"],
  "reasons": {
    "campo3": "motivo por el cual no es necesario",
    "campo4": "motivo por el cual no es necesario"
  },
  "risk_level": "low|medium|high",
  "recommendation": "explicación breve"
}"""


# Prompt para VALIDAR si un campo detectado es correcto
VALIDATE_PROMPT = """Valida si este campo detectado en el documento es correcto.

Campo detectado: {field_key}
Texto encontrado: {field_text}
Tipo de documento: {doc_type}

Responde SOLO con JSON válido:
{{
  "is_valid": true|false,
  "field_type": "nombre|numero_documento|fecha|direccion|otro",
  "sensitivity": "low|medium|high",
  "reason": "explicación"
}}"""


# ============================================================
# Funciones auxiliares
# ============================================================

def _parse_json_response(text: str) -> dict:
    """Parsea respuesta JSON de LLM, manejando markdown code blocks."""
    t = text.strip()
    if t.startswith("```json"):
        t = t[7:]
    elif t.startswith("```"):
        t = t[3:]
    if t.endswith("```"):
        t = t[:-3]
    return json.loads(t.strip())


def _groq_available() -> bool:
    return bool(GROQ_API_KEY)


def _gemini_available() -> bool:
    if not GEMINI_API_KEY:
        return False
    try:
        import google.generativeai as genai
        return True
    except ImportError:
        return False


def ai_available() -> bool:
    """Retorna True si hay algún proveedor LLM disponible."""
    return _groq_available() or _gemini_available()


# ============================================================
# Proveedores LLM
# ============================================================

def _groq_chat(prompt: str, image_bytes: bytes = None,
               mime_type: str = "image/png", ocr_text: str = None) -> dict:
    """Llamada a Groq API."""
    if image_bytes is not None:
        model = GROQ_VISION_MODEL
        b64 = base64.b64encode(image_bytes).decode()
        msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}}
            ]
        }
    elif ocr_text is not None:
        model = GROQ_TEXT_MODEL
        msg = {"role": "user", "content": prompt + "\n\nTexto OCR:\n" + ocr_text}
    else:
        return {"error": "No input provided"}

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [msg],
            "temperature": 0.2,
            "max_tokens": 2048,
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return _parse_json_response(data["choices"][0]["message"]["content"])


def _gemini_chat(image_bytes: bytes, prompt: str, mime_type: str,
                 model_name: str = None) -> dict:
    """Llamada a Gemini API."""
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    if model_name is None:
        model_name = GEMINI_MODEL

    model = genai.GenerativeModel(
        model_name,
        generation_config={"response_mime_type": "application/json"},
        safety_settings={
            "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
            "HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE",
            "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_NONE",
        }
    )
    response = model.generate_content([
        {"inline_data": {"mime_type": mime_type, "data": base64.b64encode(image_bytes).decode()}},
        prompt,
    ])
    if not response.candidates:
        if response.prompt_feedback:
            raise ValueError(f"Bloqueado por safety filters: {response.prompt_feedback}")
        raise ValueError("No candidates returned")
    text = response.candidates[0].content.parts[0].text
    return _parse_json_response(text)


def _gemini_with_fallback(image_bytes: bytes, prompt: str, mime_type: str) -> dict:
    """Gemini con fallback entre modelos."""
    models_to_try = [GEMINI_MODEL] + [m for m in GEMINI_FALLBACK_MODELS if m != GEMINI_MODEL]
    last_error = ""
    for mn in models_to_try:
        try:
            return _gemini_chat(image_bytes, prompt, mime_type, model_name=mn)
        except Exception as e:
            last_error = str(e)
            if "quota" in last_error.lower() or "resource_exhausted" in last_error.lower():
                continue
            raise
    raise ValueError(f"Todos los modelos agotados. {last_error}")


# ============================================================
# API Pública: Clasificación
# ============================================================

def classify_document(image_bytes: bytes, mime_type: str = "image/png",
                      ocr_text: str = None) -> Optional[Dict[str, Any]]:
    """
    Clasifica el tipo de documento usando LLM.
    
    Args:
        image_bytes: Bytes de la imagen
        mime_type: Tipo MIME de la imagen
        ocr_text: Texto OCR pre-extraído (opcional, mejora clasificación)
    
    Returns:
        dict con document_type, confidence, visible_fields, sensitive_fields, summary
        o None si falla
    """
    if not ai_available():
        return None

    # Intentar con Gemini primero (mejor para vision)
    if _gemini_available():
        try:
            result = _gemini_with_fallback(image_bytes, CLASSIFY_PROMPT, mime_type)
            if result.get("document_type"):
                return result
        except Exception:
            pass

    # Fallback a Groq
    if _groq_available():
        try:
            result = _groq_chat(CLASSIFY_PROMPT, image_bytes=image_bytes, mime_type=mime_type)
            if result.get("document_type"):
                return result
        except Exception:
            if ocr_text:
                try:
                    result = _groq_chat(CLASSIFY_PROMPT, ocr_text=ocr_text)
                    if result.get("document_type"):
                        return result
                except Exception:
                    pass

    return None


# ============================================================
# API Pública: Interpretación de contexto
# ============================================================

def interpret_necessity(image_bytes: bytes, doc_type_code: str,
                        detected_fields: list, mime_type: str = "image/png",
                        ocr_text: str = None) -> Optional[Dict[str, Any]]:
    """
    Interpreta qué campos son necesarios según RGPD para un trámite.
    
    Args:
        image_bytes: Bytes de la imagen
        doc_type_code: Código del tipo de documento (dni, passport, etc.)
        detected_fields: Lista de campos detectados
        mime_type: Tipo MIME
        ocr_text: Texto OCR pre-extraído
    
    Returns:
        dict con necessary_fields, unnecessary_fields, reasons, risk_level, recommendation
    """
    if not ai_available():
        return None

    context_prompt = INTERPRET_PROMPT + f"\n\nTipo de documento: {doc_type_code}"
    context_prompt += f"\nCampos detectados: {json.dumps(detected_fields)}"

    if _gemini_available():
        try:
            return _gemini_with_fallback(image_bytes, context_prompt, mime_type)
        except Exception:
            pass

    if _groq_available():
        try:
            return _groq_chat(context_prompt, image_bytes=image_bytes, mime_type=mime_type)
        except Exception:
            if ocr_text:
                try:
                    return _groq_chat(context_prompt, ocr_text=ocr_text)
                except Exception:
                    pass

    return None


# ============================================================
# API Pública: Validación de campo
# ============================================================

def validate_field(image_bytes: bytes, field_key: str, field_text: str,
                   doc_type_code: str, mime_type: str = "image/png") -> Optional[Dict[str, Any]]:
    """
    Valida si un campo detectado es correcto y su nivel de sensibilidad.
    """
    if not ai_available():
        return None

    prompt = VALIDATE_PROMPT.format(
        field_key=field_key,
        field_text=field_text,
        doc_type=doc_type_code
    )

    if _groq_available():
        try:
            return _groq_chat(prompt, image_bytes=image_bytes, mime_type=mime_type)
        except Exception:
            pass

    if _gemini_available():
        try:
            return _gemini_with_fallback(image_bytes, prompt, mime_type)
        except Exception:
            pass

    return None


# ============================================================
# API Pública: Sugerencia de anonimización (texto)
# ============================================================

def suggest_redactions(doc_type_code: str, detected_fields: list,
                       ocr_text: str = None) -> Optional[Dict[str, Any]]:
    """
    Sugiere campos a anonimizar basado en el tipo de documento.
    Usa solo texto (no imagen), es más rápido.
    """
    if not ai_available():
        return None

    doc_type = DOCUMENT_TYPES.get(doc_type_code)
    if not doc_type:
        return None

    excessive = list(doc_type.excessive_fields().keys())
    necessary = list(doc_type.necessary_fields().keys())

    prompt = f"""Para un documento tipo {doc_type.name_es}, estos campos son excesivos:
{json.dumps(excessive, ensure_ascii=False)}

Estos campos son necesarios:
{json.dumps(necessary, ensure_ascii=False)}

Basado en el RGPD Art. 5 (minimización de datos), confirma qué campos redactar.
Responde SOLO con JSON:
{{
  "fields_to_redact": ["campo1", "campo2"],
  "reasons": {{"campo1": "motivo", "campo2": "motivo"}},
  "summary": "explicación breve"
}}"""

    if _groq_available():
        try:
            return _groq_chat(prompt, ocr_text=ocr_text or "")
        except Exception:
            pass

    return None
