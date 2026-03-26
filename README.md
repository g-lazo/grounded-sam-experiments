# Grounded SAM Experiments

Experimentos con deteccion automatica de productos (coca-cola, monster, sabritas, etc.) para generar pre-anotaciones y revisarlas en Label Studio.

**Resultado:** Ninguno de los enfoques automaticos funciono para el dominio de "producto en mano frente a refrigeradores". Ver [BITACORA.md](BITACORA.md) para el detalle de cada experimento.

## Pipelines probados

| Pipeline | Carpeta | Estado |
|---|---|---|
| Grounding DINO + SAM3 | [`pipelines/gdino-sam/`](pipelines/gdino-sam/) | Descartado - confunde branding del refri con el producto (~30% correcto) |
| YOLO (SKU-110k) + SAM | [`pipelines/yolo-sam/`](pipelines/yolo-sam/) | Descartado - no generaliza de anaquel a producto en mano (0% deteccion) |

## Siguiente paso

Anotador semi-manual con **Gradio + SAM3**: el usuario hace click en el producto, SAM3 segmenta, y se exporta a Label Studio.

## Setup (RunPod)

```bash
pip install -r requirements.txt
```

Cada pipeline tiene su propio `setup_runpod.sh` con instrucciones especificas.
