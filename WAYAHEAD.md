# WAYAHEAD - Anonimation Project

## Estado Actual: Reestructuración en Curso

**Fecha:** 2026-07-24
**Servidor:** Hetzner 178.105.80.193
**URL:** https://anonimizacion.viajeinteligencia.com/
**Docker:** deploy-anonimation-1 (Puerto 5000)

---

## Problema Identificado

El sistema actual usa LLM como **detector geométrico** (pidiendo coordenadas bounding box), cuando debería limitarse a **clasificar/interpretar**. Esto causa:

- Alucinación de coordenadas por parte del LLM
- Cajas de redacción imprecisas
- Fallos con documentos reales (fotos móviles, fondos oscuros, ángulos)
- Baja puntuación en robustez (4/10)

### Puntuación Actual

| Componente | Score | Problema |
|------------|-------|----------|
| API Flask | 9/10 | OK |
| Separación módulos | 8/10 | OK |
| Flujo PDF | 7/10 | Mejorable |
| Reglas RGPD | 7/10 | OK |
| Uso OCR | 6/10 | pytesseract básico |
| IA localizar campos | 3/10 | **LLM como geométrico** |
| Robustez docs reales | 4/10 | **Falll con variaciones** |

---

## Nueva Arquitectura (Fase de Implementación)

```
┌─────────────┐     ┌──────────────────────┐
│  Frontend   │────▶│  Flask API (5000)     │
│  (HTML/JS)  │◀────│  app.py               │
└─────────────┘     └──────────────────────┘
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
┌─────────────────┐ ┌──────────────┐ ┌──────────────┐
│ vision_engine   │ │ llm_engine   │ │ rgpd_rules   │
│ .py             │ │ .py          │ │ .py          │
│                 │ │              │ │              │
│ • OpenCV        │ │ • Clasifica  │ │ • Dataclass  │
│ • EasyOCR       │ │ • Interpreta │ │ • Reglas     │
│ • Geometría     │ │ • NO coord.  │ │ • Campos     │
└─────────────────┘ └──────────────┘ └──────────────┘
          │
          ▼
┌─────────────────┐
│ pdf_processor   │
│ .py             │
│ (PyMuPDF)       │
└─────────────────┘
```

### Pipeline Nuevo

1. **IMAGEN → Preprocesamiento (OpenCV)**
   - Binarización adaptativa
   - Corrección de perspectiva
   - Detección de bordes

2. **IMAGEN PROCESADA → OCR Geométrico (EasyOCR)**
   - Lectura de texto + bounding boxes
   - Coordenadas absolutas (x1,y1,x2,y2)
   - Confianza por palabra

3. **OCR TEXT + COORDS → Matching de Campos**
   - Regex patterns (DNI, NIE, fechas, etc.)
   - Posiciones relativas (label → valor)
   - Detección de zonas sensibles

4. **DOCUMENTO CLASIFICADO → LLM (solo clasificación)**
   - Confirma tipo de documento
   - Sugiere campos sensibles
   - **NO provee coordenadas**

5. **CAMPOS DETECTADOS → Reglas RGPD**
   - Decide qué anonimizar
   - Genera preview + redacción

---

## Archivos del Proyecto (Docker Container)

```
/app/
├── app.py                    # Flask API principal
├── document_analyzer.py      # → Reemplazar por vision_engine.py
├── ai_detector.py            # → Reemplazar por llm_engine.py
├── rgpd_rules.py             # Mantener
├── pdf_processor.py          # Mantener/mejorar
├── field_templates.json      # Coordenadas por defecto (fallback)
├── requirements.txt          # Actualizar dependencias
├── static/                   # CSS, JS
├── templates/                # HTML
├── tests/                    # Tests
└── uploads/                  # Archivos temporales
```

---

## Pendiente (TODO)

### Fase 1: vision_engine.py ✅ EN PROGRESO
- [ ] OpenCV para preprocesamiento de imagen
- [ ] EasyOCR para detección de texto con coordenadas
- [ ] Matching de campos por regex + posición
- [ ] Fallback a field_templates.json

### Fase 2: llm_engine.py
- [ ] LLM solo para clasificar tipo documento
- [ ] LLM para interpretar contexto (qué campos son sensibles)
- [ ] Eliminar pedidos de coordenadas al LLM

### Fase 3: Adaptar app.py
- [ ] Cambiar imports
- [ ] Nuevo flujo de llamadas
- [ ] Mantener compatibilidad con endpoints existentes

### Fase 4: Tests + Validación
- [ ] Tests unitarios para vision_engine
- [ ] Tests con documentos DNI, pasaporte, etc.
- [ ] Validación manual con docs reales

### Fase 5: Deploy
- [ ] Actualizar requirements.txt
- [ ] Rebuild Docker image
- [ ] Deploy en producción

---

## Comandos Útiles

```bash
# SSH al servidor
ssh deploy@178.105.80.193

# Ver estado del contenedor
docker ps | grep anonimation

# Logs del contenedor
docker logs deploy-anonimation-1 --tail 50

# Entrar al contenedor
docker exec -it deploy-anonimation-1 bash

# Ver PM2
pm2 list

# Rebuild después de cambios
cd /home/deploy && docker compose -f docker-compose.anonimation.yml up -d --build
```

---

## Dependencias Nuevas

```txt
# Agregar
opencv-python-headless>=4.8.0
easyocr>=1.7.0

# Mantener
Flask==3.1.3
Pillow==10.2.0
PyMuPDF==1.25.5
google-generativeai==0.8.4
requests>=2.31.0

# Eliminar (reemplazado)
pytesseract==0.3.13
pdf2image==1.17.0
```

---

## Notas de Implementación

### EasyOCR vs PaddleOCR vs Tesseract

| Característica | EasyOCR | PaddleOCR | Tesseract |
|----------------|---------|-----------|-----------|
| Instalación | `pip install` | `pip install` | Sistema |
| Coordenadas | Sí | Sí | Sí (艰难) |
| Multi-idioma | Sí | Sí | Sí |
| Velocidad | Media | Rápida | Rápida |
| Calidad | Alta | Muy Alta | Media |
| GPU | Opcional | Opcional | No |

**Decisión:** EasyOCR por simplicidad de integración y buena calidad.

### OpenCV Preprocessing Pipeline

```python
# 1. Grayscale
# 2. Denoise (Non-local means)
# 3. Adaptive Threshold (binarización)
# 4. Morphological operations (limpiar ruido)
# 5. Deskew (corregir inclinación)
# 6. Border detection (encontrar documento)
```

---

## GitHub Repo

**Repo:** [mcasrom/anonimation](https://github.com/mcasrom/anonimation)
**Branch:** main
**Último commit:** Fase 1 en progreso

---

## Contacto

- **Servidor:** deploy@178.105.80.193
- **URL:** https://anonimizacion.viajeinteligencia.com/
