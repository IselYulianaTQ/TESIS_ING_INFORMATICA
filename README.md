# Evaluación comparativa de EfficientNet-B0 y ResNet-50 en la clasificación de la severidad de la rancha (*Phytophthora infestans*) en hojas de papa, Paucartambo - Cusco

Trabajo de investigación para optar al grado académico de **Bachiller en Ingeniería Informática y de Sistemas**
Universidad Nacional de San Antonio Abad del Cusco (UNSAAC) · Facultad de Ingeniería Eléctrica, Electrónica, Informática y Mecánica · Escuela Profesional de Ingeniería Informática y de Sistemas

| | |
|---|---|
| **Tesista** | Br. Celia Quispe Quispe |
| **Asesor** | Msc. Raul Huillca Huallparimachi |
| **Estado** | En elaboración: introducción, capítulos I a IV (experimentación preliminar con conjuntos públicos), conclusiones y recomendaciones |

## Resumen del trabajo

La rancha es la enfermedad más destructiva del cultivo de papa, y en la provincia de Paucartambo, donde la papa es el principal producto agrícola, su severidad se sigue evaluando a simple vista. El trabajo evalúa comparativamente dos redes convolucionales preentrenadas, **EfficientNet-B0** (ligera) y **ResNet-50** (de mayor tamaño), al clasificar fotografías de hojas de papa en tres niveles (**hoja sana**, **severidad media** y **severidad alta**), aplicando transferencia de aprendizaje y aumento de datos.

> Esta es la rama **`evaluacion-paucartambo`**, con el trabajo individual de Celia Quispe Quispe. La rama `main` contiene otro trabajo.

## Contenido del repositorio

| Carpeta o archivo | Contenido |
|---|---|
| [`main.tex`](main.tex) | Documento principal: datos del trabajo (título, autora y asesor) y orden de las partes |
| [`partes/`](partes/) | Preámbulo, carátula, dedicatoria, agradecimiento, resumen, *abstract*, índices, abreviaturas, símbolos, glosario, introducción, conclusiones, recomendaciones y referencias |
| [`capitulos/`](capitulos/) | Capítulos I (Introducción), II (Marco teórico), III (Metodología de la investigación) y IV (Resultados y discusión) |
| [`anexos/`](anexos/) | Anexos (código y figuras complementarias del análisis exploratorio) |
| [`imagenes/`](imagenes/) | Logo de la universidad y figuras del análisis exploratorio (`imagenes/eda/`) |
| [`codigo/`](codigo/) | Cuadernos de Google Colab (ver abajo) |
| [`proyecto_ia/`](proyecto_ia/) | Programas de preparación de datos y entrenamiento ([instrucciones](proyecto_ia/README.md)) |
| [`fuentes/`](fuentes/) | Documento de consulta citado en el trabajo (MIDAGRI) |
| [`experimentacion/`](experimentacion/) | Archivo de experimentación: configuración por defecto y archivos de ejecución y entrenamiento de los modelos (`experimentacion.tex`) |
| [`SUSTENTACION/`](SUSTENTACION/) | Presentación de sustentación (8 diapositivas, HTML editable y su PDF; ver su [README](SUSTENTACION/README.md)) |

## Cómo generar el PDF

Requisitos: una distribución de LaTeX (MiKTeX o TeX Live) con `latexmk` y `biber`.

```bash
latexmk -pdf main.tex
```

En VS Code, con la extensión *LaTeX Workshop*, el PDF se genera al guardar. El PDF y los archivos temporales de LaTeX no se suben al repositorio.

- **Referencias:** formato APA 7 con `biblatex-apa` y `biber`; la bibliografía está en [`partes/Bibliografia.bib`](partes/Bibliografia.bib).
- **Abreviaturas y glosario:** `\sig{...}` y `\gl{...}{...}` enlazan cada término con su definición.
- **Formato:** el del modelo de la escuela, con la introducción en negro. Para ver los colores de las partes de la introducción, cambiar `\introcoloresfalse` por `\introcolorestrue` en [`partes/00preambulo.tex`](partes/00preambulo.tex).

## Código

| Cuaderno | Qué hace |
|---|---|
| [`codigo/01_EDA_COMPLETO.ipynb`](codigo/01_EDA_COMPLETO.ipynb) | Análisis exploratorio de las imágenes, ejecutado en Colab: inventario, imágenes repetidas, resolución, estadística descriptiva, correlaciones y pruebas de diferencias |
| [`codigo/02_entrenamiento_COMPLETO.ipynb`](codigo/02_entrenamiento_COMPLETO.ipynb) | Entrenamiento completo de EfficientNet-B0 y ResNet-50, ejecutado en Colab (2 redes × con y sin aumento × 5 pliegues) |
| [`codigo/03_proyecto_ia_demo.ipynb`](codigo/03_proyecto_ia_demo.ipynb) | Demostración corta del entrenamiento (la versión `_ejecutado` incluye los resultados) |

Los programas de [`proyecto_ia/`](proyecto_ia/) hacen el mismo procedimiento fuera de Colab; sus instrucciones, requisitos y tiempos están en su [README](proyecto_ia/README.md). Las salidas guardadas de los cuadernos ejecutados son el registro original de la ejecución y no se modificaron.

## Datos

Las imágenes **no están en el repositorio** por su tamaño. Son conjuntos públicos de Mendeley Data:

| Conjunto | Tipo | DOI |
|---|---|---|
| Hojas de papa de Cajamarca, Perú (Sanchez-Sanchez et al., 2026) | Campo | [10.17632/kh8xjh2zyh.1](https://doi.org/10.17632/kh8xjh2zyh.1) |
| *Potato Leaf Disease Dataset in Uncontrolled Environment*, Java Central, Indonesia (Shabrina et al., 2023) | Campo | [10.17632/ptz377bwb8.1](https://doi.org/10.17632/ptz377bwb8.1) |
| PlantVillage (Pandian y Gopal, 2019) | Laboratorio | [10.17632/tywbtsjrjv.1](https://doi.org/10.17632/tywbtsjrjv.1) |

Los cuadernos y `proyecto_ia/1_setup_data.py` descargan y preparan las imágenes automáticamente. Las fotografías propias de Paucartambo se agregarán cuando se recolecten en campo.
