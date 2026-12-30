# Clasificación de la severidad de la rancha (*Phytophthora infestans*) en papa mediante EfficientNet-B0 y ResNet-50 en imágenes de campo, Anta - Cusco

Tesis para optar al título profesional de **Ingeniero Informático y de Sistemas**
Universidad Nacional de San Antonio Abad del Cusco (UNSAAC) · Facultad de Ingeniería Eléctrica, Electrónica, Informática y Mecánica · Escuela Profesional de Ingeniería Informática y de Sistemas

| | |
|---|---|
| **Tesistas** | Br. Celia Quispe Quispe · Br. Isel Yuliana Ticona Quispe |
| **Asesor** | Msc. Raul Huillca Huallparimachi |
| **Estado** | En elaboración: introducción y capítulos I a IV (experimentación preliminar con conjuntos públicos) |

## Resumen del trabajo

La rancha es la enfermedad más destructiva del cultivo de papa, y en el campo su severidad se sigue evaluando a simple vista. La tesis propone un modelo que clasifica fotografías de hojas de papa en tres niveles (**hoja sana**, **severidad media** y **severidad alta**) y compara dos redes convolucionales preentrenadas, **EfficientNet-B0** y **ResNet-50**, aplicando transferencia de aprendizaje y aumento de datos.

## Contenido del repositorio

| Carpeta o archivo | Contenido |
|---|---|
| [`main.tex`](main.tex) | Documento principal: datos de la tesis (título, autoras, asesor) y orden de las partes |
| [`partes/`](partes/) | Preámbulo, carátula, resumen, *abstract*, índices, abreviaturas, glosario, introducción, referencias |
| [`capitulos/`](capitulos/) | Capítulos I (Generalidades), II (Marco teórico), III (Metodología) y IV (Experimentación) |
| [`anexos/`](anexos/) | Anexos (código y figuras complementarias del análisis exploratorio) |
| [`imagenes/`](imagenes/) | Logo de la universidad y figuras del análisis exploratorio (`imagenes/eda/`) |
| [`codigo/`](codigo/) | Cuadernos de Google Colab (ver abajo) |
| [`proyecto_ia/`](proyecto_ia/) | Programas de preparación de datos y entrenamiento ([instrucciones](proyecto_ia/README.md)) |
| [`experimentacion/`](experimentacion/) | El mismo experimento con un solo comando (`bash ejecutar.sh`) y la configuración por defecto en `configuracion.txt` ([instrucciones](experimentacion/LEEME.md)) |
| [`fuentes/`](fuentes/) | Documentos de consulta citados en la tesis (MIDAGRI, SIEA) |

## Cómo generar el PDF

Requisitos: una distribución de LaTeX (MiKTeX o TeX Live) con `latexmk` y `biber`.

```bash
latexmk -pdf main.tex
```

En VS Code, con la extensión *LaTeX Workshop*, el PDF se genera al guardar. El PDF y los archivos temporales de LaTeX no se suben al repositorio.

- **Referencias:** formato APA 7 con `biblatex-apa` y `biber`; la bibliografía está en [`partes/Bibliografia.bib`](partes/Bibliografia.bib).
- **Abreviaturas y glosario:** `\sig{...}` y `\gl{...}{...}` enlazan cada término con su definición.
- **Colores indicados por el asesor:** los del título, los problemas, los objetivos y las hipótesis (`\PP`, `\TT`, `\CC`) y los de las partes de la introducción. Para imprimir la introducción en negro, cambiar `\introcolorestrue` por `\introcoloresfalse` en [`partes/00preambulo.tex`](partes/00preambulo.tex).

## Código

| Cuaderno | Qué hace |
|---|---|
| [`codigo/01_EDA_COMPLETO.ipynb`](codigo/01_EDA_COMPLETO.ipynb) | Análisis exploratorio de las imágenes, ejecutado en Colab: inventario, imágenes repetidas, resolución, estadística descriptiva, correlaciones y pruebas de diferencias |
| [`codigo/02_entrenamiento_COMPLETO.ipynb`](codigo/02_entrenamiento_COMPLETO.ipynb) | Entrenamiento completo de EfficientNet-B0 y ResNet-50, ejecutado en Colab (2 redes × con y sin aumento × 5 pliegues) |
| [`codigo/03_proyecto_ia_demo.ipynb`](codigo/03_proyecto_ia_demo.ipynb) | Demostración corta del entrenamiento (la versión `_ejecutado` incluye los resultados) |

Los programas de [`proyecto_ia/`](proyecto_ia/) hacen el mismo procedimiento fuera de Colab; sus instrucciones, requisitos y tiempos están en su [README](proyecto_ia/README.md).

## Datos

Las imágenes **no están en el repositorio** por su tamaño. Son conjuntos públicos de Mendeley Data:

| Conjunto | Tipo | DOI |
|---|---|---|
| Hojas de papa de Cajamarca, Perú (Sanchez-Sanchez et al., 2026) | Campo | [10.17632/kh8xjh2zyh.1](https://doi.org/10.17632/kh8xjh2zyh.1) |
| *Potato Leaf Disease Dataset in Uncontrolled Environment*, Java Central, Indonesia (Shabrina et al., 2023) | Campo | [10.17632/ptz377bwb8.1](https://doi.org/10.17632/ptz377bwb8.1) |
| PlantVillage (Pandian y Gopal, 2019) | Laboratorio | [10.17632/tywbtsjrjv.1](https://doi.org/10.17632/tywbtsjrjv.1) |

Los cuadernos y `proyecto_ia/1_setup_data.py` descargan y preparan las imágenes automáticamente.
