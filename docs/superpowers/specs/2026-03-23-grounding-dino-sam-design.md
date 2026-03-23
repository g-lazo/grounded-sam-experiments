# Pipeline Grounding DINO + SAM3 — Design Spec

## Problema

El pipeline actual (YOLO + SAM3) detecta ~25% de los productos en anaquel porque `best.pt` no generaliza a todos los SKUs. Se necesita detección zero-shot que no requiera entrenamiento por producto.

## Solución

Reemplazar YOLO con Grounding DINO. En lugar de reconocer marcas específicas, se usan prompts genéricos por tipo de envase ("botella de plástico", "lata de aluminio", "bolsa de papitas"). La clase del producto se asigna por contexto (carpeta o argumento CLI), no por el detector.

## Estructura de input

```
fotos-coca/          → clase: coca-cola-original-taste
fotos-monster/       → clase: monster-zero-ultra
fotos-sabritas/      → clase: sabritas-original
```

Cada carpeta contiene fotos de un solo producto. El prompt de Grounding DINO es genérico por tipo de envase.

## Flujo del pipeline

1. **Input**: carpeta de imágenes o video (→ extrae frames con filtro de blur y duplicados)
2. **Grounding DINO**: recibe prompt genérico → genera bounding boxes con scores
3. **SAM3**: toma los bboxes como prompts → genera máscaras → refina bboxes desde la máscara
4. **Asigna clase fija** a todas las detecciones (viene del argumento `--class_name`)
5. **Exporta**: Label Studio JSON (para revisión manual) + YOLO labels

## CLI

```bash
# Desde imágenes
python pipeline_gdino_sam.py \
  --image_dir ./fotos-coca \
  --prompt "botella de plástico" \
  --class_name coca-cola-original-taste \
  --output_dir ./output

# Desde video
python pipeline_gdino_sam.py \
  --video ./video-monster.mp4 \
  --prompt "lata de aluminio" \
  --class_name monster-zero-ultra \
  --output_dir ./output
```

### Parámetros

| Param | Default | Descripción |
|---|---|---|
| `--image_dir` | — | Carpeta con imágenes (mutualmente exclusivo con `--video`) |
| `--video` | — | Ruta al video |
| `--prompt` | requerido | Prompt de texto para Grounding DINO |
| `--class_name` | requerido | Clase a asignar a todas las detecciones |
| `--output_dir` | `./output` | Directorio de salida |
| `--box_threshold` | `0.3` | Umbral de confianza para bboxes de DINO |
| `--text_threshold` | `0.25` | Umbral de confianza para texto de DINO |
| `--frame_interval` | `0.5` | Segundos entre frames (solo video) |
| `--device` | `cuda` | Dispositivo (cuda/cpu) |

## Archivos

Todo en `files/grounded-sam/`:

- `pipeline_gdino_sam.py` — pipeline principal
- `setup_runpod.sh` — setup de dependencias para RunPod

## Componentes

### GroundingDINOBackend

Carga el modelo Grounding DINO. Recibe una imagen PIL + prompt de texto, retorna lista de bboxes con scores.

### SAM3Backend

Reutiliza la lógica existente de SAM3 pero acepta bboxes como input (en vez de puntos). Recibe imagen PIL + lista de bboxes, retorna bboxes refinados + máscaras.

### VideoFrameExtractor

Misma lógica que el pipeline actual: extrae frames de video filtrando borrosos y duplicados.

### AnnotationExporter

Misma lógica que el pipeline actual: exporta a Label Studio JSON y YOLO format.

## Output

```
output/
  frames/              # (solo si input es video)
  labels/              # YOLO format (.txt por imagen)
  label_studio_pack/
    images/            # copia de imágenes procesadas
    tasks.json         # para Label Studio con local storage
    tasks_upload.json  # para importar subiendo imágenes
```

## Dependencias

- `groundingdino` (del repo IDEA-Research/GroundingDINO)
- `transformers` (para SAM3)
- `torch`, `torchvision`
- `opencv-python-headless`
- `Pillow`
- `numpy`

## Entorno

RunPod con GPU. El setup script instalará las dependencias y descargará los checkpoints necesarios.
