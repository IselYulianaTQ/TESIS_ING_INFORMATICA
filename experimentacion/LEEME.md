# Experimentación: severidad de la rancha con EfficientNet-B0 y ResNet-50

Experimento preliminar de la tesis (Capítulo IV), listo para ejecutarse con un solo comando y con la configuración por defecto en un archivo aparte. Sigue el mismo procedimiento que los programas de [`proyecto_ia/`](../proyecto_ia/) y los cuadernos de [`codigo/`](../codigo/).

Tesistas: Celia Quispe Quispe · Isel Yuliana Ticona Quispe. Asesor: Msc. Raul Huillca Huallparimachi.

## Cómo ejecutarlo (Ubuntu / Linux)

Abra una terminal en esta carpeta y ejecute:

```bash
bash ejecutar.sh
```

Ese único comando hace todo:

1. crea el entorno de Python (`venv/`);
2. instala las librerías de `requirements.txt`;
3. descarga los conjuntos públicos y los prepara en `data/`;
4. entrena y evalúa los modelos, y guarda los resultados en `outputs/`.

También acepta un modo:

| Comando | Qué hace | Tiempo aproximado |
|---|---|---|
| `bash ejecutar.sh rapido` | Prueba corta con pocas imágenes (1 pliegue, 1 época); solo comprueba que todo funciona | 3–8 min |
| `bash ejecutar.sh demo` | Demostración con todos los datos (1 pliegue, pocas épocas) | 15–25 min |
| `bash ejecutar.sh` | Experimento completo: 2 redes × con y sin aumento × 5 pliegues = 20 entrenamientos | 4–7 h con una Quadro P2000; 69 min con una Tesla T4 |

La primera vez se suman la instalación (5–10 min) y la descarga de los datos (10–20 min). Si la ejecución se interrumpe, al volver a ejecutar el mismo comando continúa desde el último entrenamiento terminado.

**Requisitos:** Python 3.9 a 3.13 con `venv` (`sudo apt install python3 python3-venv`), conexión a internet la primera vez y, de preferencia, una GPU NVIDIA con su controlador instalado. Sin GPU también funciona, pero mucho más lento.

## Configuración por defecto

Todos los valores del experimento están en **`configuracion.txt`**: semilla, partición, tamaño de entrada, aumento de datos, épocas, tasas de aprendizaje, umbral del 85 %, nivel de significancia, límites de memoria y enlaces de descarga. Para cambiar el experimento basta con editar ese archivo; no hace falta tocar el código.

## Archivos

| Archivo | Contenido |
|---|---|
| `ejecutar.sh` | Ejecuta todo el experimento con un solo comando |
| `configuracion.txt` | Configuración por defecto del experimento |
| `configuracion.py` | Lee `configuracion.txt` |
| `1_setup_data.py` | Descarga los datos, quita las imágenes dañadas y repetidas, etiqueta la severidad y escribe `data/inventario.csv` |
| `2_train.py` | Entrena EfficientNet-B0 y ResNet-50, calcula las métricas y hace las pruebas estadísticas |
| `requirements.txt` | Versiones exactas de las librerías (PyTorch 2.7.1) |

## Datos

Los datos se descargan solos desde Google Drive. Son copias de tres conjuntos públicos de Mendeley Data:

| Conjunto | Tipo | DOI |
|---|---|---|
| Hojas de papa de Cajamarca, Perú (Sanchez-Sanchez et al., 2026) | Campo | 10.17632/kh8xjh2zyh.1 |
| *Potato Leaf Disease Dataset in Uncontrolled Environment*, Java Central, Indonesia (Shabrina et al., 2023) | Campo | 10.17632/ptz377bwb8.1 |
| PlantVillage (Pandian y Gopal, 2019) | Laboratorio | 10.17632/tywbtsjrjv.1 |

Las imágenes de campo se usan en la validación y la prueba; PlantVillage solo en el entrenamiento. Como los conjuntos públicos solo distinguen hoja sana y hoja con rancha, las hojas con rancha se dividen en severidad media y alta con un etiquetado automático provisional, basado en el porcentaje de lesión estimado por color.

## Resultados (`outputs/`)

| Archivo | Contenido |
|---|---|
| `resumen_metricas.csv` | Media y desviación estándar de las métricas por arquitectura, con y sin aumento |
| `resultados_por_pliegue.csv` | Métricas de validación y prueba de cada entrenamiento |
| `pruebas_estadisticas.csv` | Pruebas *t* pareadas (o Wilcoxon): EfficientNet-B0 frente a ResNet-50, y con frente a sin aumento |
| `verificacion_umbral.csv` | Exactitud y F1 macro de cada arquitectura frente al umbral del 85 % |
| `matrices_confusion/`, `historial/`, `predicciones_prueba.csv` | Matriz de confusión, curvas de pérdida y predicción de cada imagen de prueba |
| `modelos/*.pt` | Mejor modelo de cada arquitectura (con aumento) |
| `entorno.json` | GPU, versiones, tiempo, configuración usada y decisión de cada prueba |
| `ejecucion_*.log` | Registro completo de lo que se mostró en pantalla |

El programa hace tres pruebas: si alguna arquitectura supera el 85 %, si el aumento de datos mejora el desempeño y si EfficientNet-B0 y ResNet-50 difieren. Cada una corresponde a una de las hipótesis del Capítulo I.
