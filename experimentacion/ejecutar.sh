#!/usr/bin/env bash
# =============================================================================
#  EJECUTA TODO EL EXPERIMENTO CON UN SOLO COMANDO (Ubuntu / Linux)
#
#     bash ejecutar.sh            experimento completo (20 entrenamientos, varias horas)
#     bash ejecutar.sh rapido     prueba corta para comprobar que todo funciona (minutos)
#     bash ejecutar.sh demo       demostración: 1 pliegue y pocas épocas (15-25 min)
#
#  Pasos: crea el entorno de Python (venv), instala las librerías, descarga y
#  prepara los datos, y entrena y evalúa los modelos. Los valores por defecto
#  están en configuracion.txt; los resultados quedan en outputs/.
#  Si se interrumpe, al volver a ejecutarlo continúa donde se quedó.
# =============================================================================
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

MODO="${1:-completo}"
case "$MODO" in
  completo) OPCION="" ;;
  rapido)   OPCION="--rapido" ;;
  demo)     OPCION="--demo" ;;
  *) echo "Modo no válido: $MODO  (use: completo, rapido o demo)"; exit 1 ;;
esac

mkdir -p outputs
LOG="outputs/ejecucion_${MODO}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "=== Experimento: modo $MODO | $(date) ==="

# 1. Python 3.9 a 3.13 (requisito de PyTorch 2.7.1)
if ! command -v python3 >/dev/null; then
  echo "ERROR: no se encontró python3. Instálelo con: sudo apt install python3 python3-venv"; exit 1
fi
python3 - <<'PY' || exit 1
import sys
if not ((3, 9) <= sys.version_info[:2] <= (3, 13)):
    sys.exit(f"ERROR: se necesita Python 3.9 a 3.13 (hay {sys.version.split()[0]}).")
PY
echo "Python: $(python3 --version)"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "[aviso] no se detectó GPU NVIDIA: se entrenará en CPU (mucho más lento)."
fi

# 2. Entorno virtual e instalación de librerías (solo la primera vez)
if [ ! -f venv/.instalado ]; then
  echo; echo "=== Creando el entorno de Python e instalando librerías (5-10 min) ==="
  rm -rf venv
  python3 -m venv venv || { echo "ERROR: falta venv. Instálelo con: sudo apt install python3-venv"; exit 1; }
  ./venv/bin/pip install --upgrade pip
  ./venv/bin/pip install -r requirements.txt
  touch venv/.instalado
fi
PY=./venv/bin/python

# 3. Descarga y preparación de los datos (solo la primera vez)
if [ ! -f data/inventario.csv ]; then
  echo; echo "=== Descargando y preparando los datos (10-20 min) ==="
  "$PY" 1_setup_data.py
else
  echo "[ok] datos ya preparados (data/inventario.csv)"
fi

# 4. Entrenamiento y evaluación
echo; echo "=== Entrenamiento y evaluación (modo $MODO) ==="
"$PY" 2_train.py $OPCION

echo; echo "=== Terminado: $(date) ==="
echo "Resultados en outputs/  |  registro de esta ejecución: $LOG"
