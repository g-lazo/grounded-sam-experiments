# Bitácora — Pipeline de Detección Automática de Productos

## Objetivo

Automatizar el etiquetado de productos (coca-cola, monster, sabritas, etc.) para revisión en Label Studio. El detector debe ser genérico — reconocer formas de productos sin necesitar reentrenamiento por cada SKU nuevo. La clase se asigna por carpeta/argumento, no por el detector.

## Contexto

- Las fotos son de productos en mano, tomadas desde 4 ángulos distintos frente a refrigeradores/anaqueles
- Cada carpeta contiene fotos de un solo producto (ej: `fotos-coca/` → todo es coca-cola-original-taste)
- Se exporta a Label Studio JSON para revisión humana + YOLO labels
- Entorno: RunPod con RTX 4090 (24GB VRAM)

---

## Camino 1: Grounding DINO + SAM3 (DESCARTADO)

**Idea:** Usar Grounding DINO (detección zero-shot por texto) para detectar productos con prompts genéricos como "botella de plástico", "lata de aluminio". SAM3 refina los bboxes con máscaras.

**Implementación:** `pipeline_gdino_sam.py`
- GroundingDINOBackend (HF Transformers, modelo `IDEA-Research/grounding-dino-base`)
- SAM3Backend con box prompts
- NMS, filtro de tamaño, top-k, crop por lado
- Export a Label Studio JSON + YOLO labels

### Experimentos realizados

#### Exp 1: grounding-dino-tiny, prompt "plastic bottle", thresholds default (0.3/0.25)
- **Resultado:** 2 detecciones en 436 imágenes
- **Problema:** Scores demasiado bajos (max ~0.20)

#### Exp 2: grounding-dino-tiny, múltiples prompts, threshold 0.1
- Prompts probados: "plastic bottle", "bottle", "coca cola", "beverage", "object", "product on shelf"
- **Resultado:** Scores entre 0.10-0.34, muchas detecciones pero todas de baja confianza
- **Conclusión:** Modelo tiny no es suficiente

#### Exp 3: grounding-dino-base, múltiples prompts, threshold 0.1
- **Resultado:** Mejor. "coca cola" dio score de 0.397, "hand holding bottle" 0.318
- Menos detecciones por imagen que tiny

#### Exp 4: grounding-dino-base, prompt "coca cola", threshold 0.35/0.2
- **Resultado:** 73 detecciones en 436 imágenes (17% coverage)
- **Problema:** Muy pocos

#### Exp 5: grounding-dino-base, prompt "coca cola", threshold 0.25/0.15
- **Resultado:** 430 detecciones, 352 imágenes con detección (80%)
- **Calidad:** Mixta — algunas bien, otras etiquetando fondo del refri, otras con bbox en anaquel

#### Exp 6: Con NMS + filtro de tamaño + top_k=1
- **Resultado:** 436 detecciones (1 por imagen)
- **Calidad:** ~60-70% etiqueta el fondo del refrigerador, ~20% bien, ~10% parcial
- **Problema principal:** DINO confunde el branding de Coca Cola en los refrigeradores con la botella real

#### Exp 7: Con crop (mantener mitad izquierda, descartar anaquel derecho)
- Pendiente de evaluar con los nuevos parámetros

### Por qué falló Grounding DINO

1. **Confunde branding con producto:** Los refrigeradores tienen logos/branding de Coca Cola. DINO detecta por texto y no distingue entre el logo del refri y la botella real.
2. **Scores bajos:** Para fotos de producto en mano con fondos complejos, los scores de confianza son muy bajos (0.15-0.40) incluso con el modelo base.
3. **Ángulo de cámara:** Las fotos tomadas de abajo hacia arriba muestran mucho fondo de refri, lo que confunde al modelo.
4. **No generaliza al dominio:** DINO fue entrenado para detectar objetos en escenas "normales", no productos en mano frente a refrigeradores con branding.

### Filtros implementados (útiles para cualquier pipeline futuro)

- **NMS:** Fusiona bboxes sobrelapados, parametrizable con `--nms_threshold`
- **Filtro de tamaño:** Descarta bboxes muy grandes o muy chicos (`--min_box_ratio`, `--max_box_ratio`)
- **Top-K:** Limita detecciones por imagen (`--top_k`)
- **Crop por lado:** Recorta lados de la imagen antes de detectar (`--crop_side left,right,top,bottom` + `--crop_pct`)

---

## Camino 2: YOLO (SKU-110k) + SAM3 (DESCARTADO)

**Idea:** Entrenar YOLO en el dataset SKU-110k (110k+ categorías de productos en anaquel) para que aprenda formas genéricas de producto. No detecta por texto sino por geometría visual.

**Dataset:** SKU-110k — 11,743 imágenes de anaqueles densamente empacados, una clase: "object"

### Resultados del entrenamiento

- Modelo: YOLO11n, 100 epochs, batch 32, RTX 4090
- **mAP50: 0.907, Precision: 0.906, Recall: 0.841** en el dataset de validación de SKU-110k
- El modelo aprendió muy bien a detectar productos en anaqueles

### Resultado con fotos de producto en mano

- **0 detecciones en 436 imágenes**, incluso con confidence threshold de 0.05
- El modelo no generaliza de "productos en anaquel" a "producto en mano"
- SKU-110k son fotos frontales de estantes densamente empacados, nuestras fotos son producto individual en mano con ángulos variados frente a refrigeradores

### Por qué falló

SKU-110k y nuestro dominio son visualmente incompatibles:
- SKU-110k: productos pequeños, alineados en filas, fondo uniforme de estante
- Nuestras fotos: un solo producto grande en mano, fondo complejo (refrigerador, exterior)
- El modelo aprendió a detectar "rectángulos pequeños alineados en estante", no "objeto en mano"

---

## Conclusión y siguiente paso

Ningún detector automático probado funciona para el dominio de "producto en mano con ángulos variados frente a refrigeradores":
- Grounding DINO: confunde branding del refri con el producto (~30% correcto)
- YOLO SKU-110k: no detecta nada (0% detección)

**Decisión:** Continuar con el **anotador Gradio + SAM3** (branch `gradio-annotator`). El usuario hace click en el producto, SAM3 segmenta con precisión, y se exporta a Label Studio. Es semi-manual pero funciona para cualquier producto y ángulo.

---

## Archivos en esta carpeta

| Archivo | Descripción |
|---|---|
| `pipeline_gdino_sam.py` | Pipeline Grounding DINO + SAM3 (Camino 1, descartado) |
| `setup_runpod.sh` | Script de setup para RunPod |
| `BITACORA.md` | Este archivo |

---

## Aprendizajes

1. **Grounding DINO no funciona para producto en mano frente a refrigeradores** — el branding en el fondo lo confunde
2. **Los thresholds de DINO son muy sensibles** — bajarlos da mucho ruido, subirlos pierde detecciones
3. **NMS + top-k + filtro de tamaño ayudan pero no resuelven el problema de fondo**
4. **Crop por lado ayuda cuando hay un fondo problemático fijo**, pero no escala a múltiples ángulos
5. **YOLO entrenado en SKU-110k no generaliza a producto en mano** — dominios visualmente incompatibles
6. **El modelo base de DINO es significativamente mejor que tiny**, pero sigue sin ser suficiente para este dominio
7. **Para fotos de producto en mano, la anotación semi-manual (click + SAM3) es más práctica que buscar detección automática**
