# Detección de la rancha en hojas de papa con EfficientNet-B0 y ResNet-50

**Tesis:** Detección y clasificación de severidad de la rancha (*Phytophthora infestans*) en papa Yungay mediante EfficientNet-B0 y ResNet-50 a partir de imágenes de campo en Anta, Cusco.
**Autoras:** Celia Quispe Quispe e Isel Yuliana Ticona Quispe — Seminario de investigación II.

## Qué hace el modelo

Clasifica fotos de hojas de papa en **hoja sana** y **hoja con rancha** (tizón tardío). Si el conjunto de datos incluye el archivo `etiquetado_severidad.csv` con las severidades llenas, clasifica en tres clases: **sana**, **severidad media** y **severidad alta**.

Se comparan dos redes convolucionales preentrenadas en ImageNet (transferencia de aprendizaje):

- **EfficientNet-B0** y **ResNet-50**. Primero se entrena solo la capa de clasificación y luego se hace un ajuste fino de las últimas capas.
- Optimizador Adam, entropía cruzada ponderada por clase, parada temprana según la pérdida de validación y semilla fija (42).
- **Partición:** el 10 % de las fotos de campo queda aislado para la prueba. El resto se usa en **validación cruzada estratificada de 5 pliegues**. Las fotos de laboratorio (PlantVillage) solo se suman al entrenamiento.
- Cada red se entrena **con y sin aumento de datos** (recorte, volteo, rotación, brillo y contraste).
- **Métricas:** exactitud, precisión, exhaustividad y F1 (global y por clase), además de la matriz de confusión.
- **Comparación estadística** de los modelos con una prueba *t* pareada sobre los 5 pliegues (Wilcoxon si las diferencias no son normales), con α = 0.05.

**Datos** (públicos, en Mendeley Data): fotos de campo de Cajamarca, Perú (doi:10.17632/kh8xjh2zyh.1) y de Java Central, Indonesia (doi:10.17632/ptz377bwb8.1), más fotos de laboratorio de PlantVillage (doi:10.17632/tywbtsjrjv.1).

## Cómo ejecutarlo

```bash
python3 -m venv venv_alumno
source venv_alumno/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python3 1_setup_data.py   # descarga de Google Drive, limpieza y preparación en ./data/
python3 2_train.py        # entrenamiento y evaluación; resultados en ./outputs/
```

Para hacer una prueba corta (1 pliegue, 1 época, pocas imágenes): `python3 2_train.py --rapido`.

## Límite de recursos

Está pensado para una Quadro P2000 de 5 GB y 62 GB de RAM:

- **GPU:** el proceso puede usar como máximo 4 GB de VRAM, con lote de 16 imágenes en fp32. Si falta memoria, el lote se reduce a la mitad automáticamente.
- **RAM:** las imágenes se leen del disco por lotes. El programa se detiene si supera los 16 GB.
- **CPU:** usa 4 hilos de cálculo y 4 procesos de lectura.
- **Versión de PyTorch:** se fijó `torch==2.7.1`, cuya versión para CUDA 12.6 todavía es compatible con las GPU Pascal como la P2000. Las versiones más nuevas ya no la soportan.

## Tiempo estimado de ejecución

| Paso | Tiempo aproximado |
|---|---|
| `pip install -r requirements.txt` | 5–10 min (PyTorch con CUDA pesa unos 3 GB) |
| `1_setup_data.py` (descarga de ~760 MB y preparación de ~2 200 imágenes) | 5–15 min, según la conexión |
| `2_train.py` en la GPU (2 redes × con y sin aumento × 5 pliegues = 20 entrenamientos) | 1.5–3 h |
| `2_train.py --rapido` | 2–5 min en GPU (unos 7 min en CPU) |

Sin GPU, el entrenamiento completo tarda muchas horas. Los tiempos son estimados; el tiempo real queda guardado en `outputs/entorno.json`.

## Resultados (`./outputs/`)

| Archivo | Contenido |
|---|---|
| `resumen_metricas.csv` | Media y desviación estándar de las métricas por modelo |
| `resultados_por_pliegue.csv` | Métricas de validación y prueba de cada entrenamiento |
| `pruebas_estadisticas.csv` | Prueba *t* pareada o Wilcoxon: EfficientNet-B0 frente a ResNet-50, y con frente a sin aumento |
| `matrices_confusion/`, `historial/` | Matriz de confusión y curvas de pérdida de cada entrenamiento |
| `predicciones_prueba.csv` | Predicción de cada imagen de prueba |
| `particion.csv` | Partición de cada imagen (prueba, pliegue o solo entrenamiento) |
| `modelos/*.pt` | Mejor modelo de cada arquitectura |
| `entorno.json` | GPU usada, versiones y tiempo total |
