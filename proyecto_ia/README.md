# Evaluación comparativa de EfficientNet-B0 y ResNet-50 en la clasificación de la severidad de la rancha en hojas de papa

**Tesis:** Evaluación comparativa de EfficientNet-B0 y ResNet-50 en la clasificación de la severidad de la rancha (*Phytophthora infestans*) en hojas de papa, Paucartambo - Cusco.
**Autora:** Celia Quispe Quispe — Seminario de investigación II.

## Qué hace el modelo

Clasifica fotos de hojas de papa en las **tres categorías del estudio**: **hoja sana**, **severidad media** y **severidad alta**.

Los conjuntos públicos solo distinguen sana / rancha. Mientras no existan las fotos de Paucartambo etiquetadas por el especialista, `1_setup_data.py` divide las hojas con rancha en media y alta con un **etiquetado automático provisional**: estima el porcentaje de área con lesiones por color y, dentro de cada conjunto, la mitad con más área afectada pasa a severidad alta (`data/etiquetado_severidad_automatico.csv`). Si existe `etiquetado_severidad.csv` (especialista) o fotos de Paucartambo, se usan esas etiquetas.

Compara dos redes convolucionales preentrenadas en ImageNet (transferencia de aprendizaje), **EfficientNet-B0** y **ResNet-50**, cada una **con y sin aumento de datos**:

- **Datos** (públicos, en Mendeley Data): fotos de campo de Cajamarca, Perú (doi:10.17632/kh8xjh2zyh.1) y de Java Central, Indonesia (doi:10.17632/ptz377bwb8.1), y fotos de laboratorio de PlantVillage (doi:10.17632/tywbtsjrjv.1). `1_setup_data.py` los descarga de Google Drive, elimina las imágenes repetidas y los deja en `./data/`.
- **Partición:** el 10 % de las fotos de campo queda aislado para la prueba y el 90 % se reparte en **validación cruzada estratificada de 5 pliegues**. PlantVillage solo se suma al entrenamiento.
- **Preprocesamiento:** corrección de iluminación (CLAHE), recorte central a 224 × 224 px y normalización de ImageNet. **Aumento de datos:** recorte aleatorio, volteo, rotación, brillo y contraste.
- **Entrenamiento:** primero la capa de clasificación y luego ajuste fino de las últimas capas; Adam, entropía cruzada ponderada por clase, parada temprana y semilla fija (42).
- **Métricas:** exactitud, precisión, exhaustividad y F1 (global y por clase) y matriz de confusión.
- **Hipótesis:** general (exactitud y F1 macro > 85 %), específica 2 (con frente a sin aumento) y específica 3 (EfficientNet-B0 frente a ResNet-50), con prueba *t* pareada sobre los 5 pliegues (Wilcoxon si las diferencias no son normales), α = 0.05.

## Cómo ejecutarlo

```bash
python3 -m venv venv_alumno
source venv_alumno/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python3 1_setup_data.py   # descarga desde Google Drive y prepara ./data/
python3 2_train.py        # entrena y evalúa; resultados en ./outputs/
```

Prueba corta para comprobar que todo funciona (1 pliegue, 1 época, pocas imágenes): `python3 2_train.py --rapido`. Demostración con todos los datos (1 pliegue, pocas épocas, unos 15–25 min): `python3 2_train.py --demo`.

## Límite de recursos

Configurado para la computadora del profesor (Quadro P2000 de 5 GB, 62 GB de RAM, 8 hilos):

- **GPU:** el proceso usa como máximo **4 GB de VRAM** (`torch.cuda.set_per_process_memory_fraction`), con lote de 16 imágenes. Si aun así falta memoria, el lote se reduce a la mitad automáticamente.
- **RAM:** las imágenes se leen del disco por lotes; el programa se detiene si supera **11 GB**.
- **CPU:** 4 hilos de cálculo y 4 procesos de lectura.
- **PyTorch 2.7.1** (CUDA 12.6), compatible con las GPU Pascal como la P2000.

## Tiempo estimado de ejecución (Quadro P2000)

| Paso | Tiempo aproximado |
|---|---|
| `pip install -r requirements.txt` | 5–10 min (PyTorch con CUDA pesa unos 3 GB) |
| `1_setup_data.py` (descarga de ~800 MB y preparación de ~4 700 imágenes) | 10–20 min, según la conexión |
| `2_train.py --rapido` | 3–8 min |
| `2_train.py` (2 redes × con y sin aumento × 5 pliegues = 20 entrenamientos) | 4–7 h |

El tiempo real queda guardado en `outputs/entorno.json`. Si la ejecución se interrumpe, al volver a ejecutar `2_train.py` continúa desde el último entrenamiento terminado.

## Resultados (`./outputs/`)

| Archivo | Contenido |
|---|---|
| `resumen_metricas.csv` | Media y desviación estándar de las métricas por arquitectura, con y sin aumento |
| `resultados_por_pliegue.csv` | Métricas de validación y prueba de cada entrenamiento |
| `verificacion_hipotesis.csv` | Hipótesis general (umbral 85 %) por arquitectura |
| `pruebas_estadisticas.csv` | Hipótesis específicas 2 (con frente a sin aumento) y 3 (EfficientNet-B0 frente a ResNet-50) |
| `matrices_confusion/`, `historial/` | Matriz de confusión y curvas de pérdida de cada entrenamiento |
| `predicciones_prueba.csv` | Predicción de cada imagen de prueba |
| `particion.csv` | Partición de cada imagen (prueba, pliegue o solo entrenamiento) |
| `modelos/*.pt` | Mejor modelo de cada arquitectura (con aumento) |
| `entorno.json` | GPU, versiones, tiempo y decisión sobre cada hipótesis |
