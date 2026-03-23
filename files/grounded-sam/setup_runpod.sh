#!/bin/bash
set -e

echo "=== Setup Pipeline Grounding DINO + SAM3 ==="
echo ""

WORKSPACE="/workspace"
cd "$WORKSPACE"

echo "[1/3] Instalando dependencias..."
pip install -q transformers torch torchvision accelerate
pip install -q opencv-python-headless Pillow numpy

echo "[2/3] Verificando archivos..."
if [ ! -f "pipeline_gdino_sam.py" ]; then
    echo "  FALTA: pipeline_gdino_sam.py"
    echo "  Sube el archivo con: scp -P <puerto> pipeline_gdino_sam.py root@<pod-ip>:/workspace/"
    exit 1
fi
echo "  pipeline_gdino_sam.py encontrado."

echo "[3/3] Verificando GPU..."
python3 -c "
import torch
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f'  GPU: {gpu_name} ({vram:.1f}GB VRAM)')
else:
    print('  ADVERTENCIA: No se detecto GPU.')
"

echo ""
echo "=== Setup completo ==="
echo ""
echo "Los modelos se descargan automaticamente en la primera ejecucion."
echo ""
echo "Ejemplo de uso:"
echo "  python3 pipeline_gdino_sam.py \\"
echo "    --image_dir ./fotos-coca \\"
echo "    --prompt 'botella de plastico' \\"
echo "    --class_name coca-cola-original-taste \\"
echo "    --output_dir ./output"
echo ""
echo "  python3 pipeline_gdino_sam.py \\"
echo "    --video ./video.mp4 \\"
echo "    --prompt 'lata de aluminio' \\"
echo "    --class_name monster-zero-ultra \\"
echo "    --output_dir ./output"
