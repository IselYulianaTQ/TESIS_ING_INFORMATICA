"""
1_setup_data.py - Descarga y preparación del conjunto de datos
==============================================================
Tesis: Detección y clasificación de severidad de la rancha (Phytophthora infestans)
en papa Yungay mediante EfficientNet-B0 y ResNet-50.

Qué hace este script:
  1. Descarga los .zip del conjunto de datos desde Google Drive (con gdown).
  2. Los descomprime en ./data/
  3. Hace la limpieza del análisis exploratorio:
       - retira imágenes dañadas (que no se pueden abrir),
       - retira imágenes repetidas (exactas: MD5; casi iguales: huella perceptual dHash),
         y de cada grupo conserva la de mayor resolución.
  4. Guarda una copia reducida de cada imagen (lado menor de 256 px) en ./data/preparadas/
     para que el entrenamiento sea rápido y use poca memoria.
  5. Escribe ./data/inventario.csv con la ruta, el origen y la etiqueta de cada imagen.

Todas las rutas son relativas a la carpeta del proyecto.
Uso:  python3 1_setup_data.py
"""
import hashlib
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# CONFIGURACIÓN: enlaces (o ID) de los .zip en Google Drive.
# Cada archivo debe estar compartido como "Cualquier persona con el enlace" (Lector).
# Se puede pegar el enlace completo o solo el ID.
# ---------------------------------------------------------------------------
DRIVE_ARCHIVOS = {
    'dataset.zip': 'PEGAR_AQUI_ENLACE_O_ID_DE_dataset_(1).zip',                      # Cajamarca (Perú)
    'PlantVillage_papa.zip': 'PEGAR_AQUI_ENLACE_O_ID_DE_PlantVillage_papa.zip',     # PlantVillage
    'Potato_Uncontrolled.zip': 'PEGAR_AQUI_ENLACE_O_ID_DE_Potato_Leaf_Disease.zip',  # Java Central (Indonesia)
}

BASE = Path(__file__).resolve().parent      # carpeta del proyecto
DATA = BASE / 'data'
ZIPS = DATA / 'zips'
PREP = DATA / 'preparadas'
LADO_MENOR = 256          # tamaño de las copias reducidas (luego se recorta a 224)
UMBRAL_CASI_IGUAL = 4     # bits de diferencia de dHash para considerar dos fotos casi iguales
EXT = {'.jpg', '.jpeg', '.png'}

# Carpeta original -> (conjunto, tipo de imagen, clase)
# tipo: 'campo' (fotos de campo) o 'laboratorio' (PlantVillage; solo se usa en entrenamiento)
CAJ, IND, PV = 'Cajamarca (Peru)', 'Java Central (Indonesia)', 'PlantVillage'
CARPETAS = [
    (CAJ, 'campo', 'dataset/Health', 'sana'),
    (CAJ, 'campo', 'dataset/Phytophthora', 'rancha'),
    (IND, 'campo', 'Potato Leaf Disease Dataset in Uncontrolled Environment/Healthy', 'sana'),
    (IND, 'campo', 'Potato Leaf Disease Dataset in Uncontrolled Environment/Phytopthora', 'rancha'),
    (PV, 'laboratorio', 'PlantVillage_papa/Potato___healthy', 'sana'),
    (PV, 'laboratorio', 'PlantVillage_papa/Potato___Late_blight', 'rancha'),
]


def id_de_drive(texto):
    """Acepta un enlace de Drive o un ID y devuelve el ID."""
    for patron in (r'/d/([\w-]{20,})', r'[?&]id=([\w-]{20,})'):
        m = re.search(patron, texto)
        if m:
            return m.group(1)
    return texto.strip()


def descargar():
    import gdown
    ZIPS.mkdir(parents=True, exist_ok=True)
    for nombre, enlace in DRIVE_ARCHIVOS.items():
        destino = ZIPS / nombre
        if destino.exists() and zipfile.is_zipfile(destino):
            print(f'[ok] {nombre} ya estaba descargado')
            continue
        if enlace.startswith('PEGAR_AQUI'):
            sys.exit(f'ERROR: falta el enlace de Drive de {nombre} en DRIVE_ARCHIVOS.')
        print(f'Descargando {nombre} ...')
        gdown.download(id=id_de_drive(enlace), output=str(destino), quiet=False)
        if not destino.exists() or not zipfile.is_zipfile(destino):
            sys.exit(f'ERROR: no se pudo descargar {nombre}. Revise que el archivo esté '
                     'compartido como "Cualquier persona con el enlace" (Lector).')


def descomprimir():
    for z in sorted(ZIPS.glob('*.zip')):
        marca = DATA / f'.{z.stem}.descomprimido'
        if marca.exists():
            continue
        print(f'Descomprimiendo {z.name} ...')
        with zipfile.ZipFile(z) as zf:
            zf.extractall(DATA)
        marca.touch()


def inventario():
    filas = []
    for conjunto, tipo, rel, clase in CARPETAS:
        hallada = [p for p in DATA.rglob(Path(rel).name)
                   if p.is_dir() and p.as_posix().endswith(rel) and PREP not in p.parents]
        if not hallada:
            print(f'[aviso] no se encontró la carpeta {rel}')
            continue
        for f in sorted(hallada[0].iterdir()):
            if f.suffix.lower() in EXT:
                filas.append({'conjunto': conjunto, 'tipo': tipo, 'clase': clase, 'origen': f})
    if not filas:
        sys.exit('ERROR: no se encontraron imágenes en ./data/')
    return pd.DataFrame(filas)


def dhash(img, n=8):
    g = np.asarray(img.convert('L').resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


def procesar(fila):
    """Abre la imagen, calcula sus huellas y guarda la copia reducida."""
    ruta = fila['origen']
    try:
        md5 = hashlib.md5(ruta.read_bytes()).hexdigest()
        with Image.open(ruta) as im:
            im.draft('RGB', (LADO_MENOR * 2, LADO_MENOR * 2))   # lectura JPEG más rápida
            im = ImageOps.exif_transpose(im).convert('RGB')
            ancho, alto = im.size
            escala = LADO_MENOR / min(ancho, alto)
            if escala < 1:
                im = im.resize((round(ancho * escala), round(alto * escala)), Image.BICUBIC)
            destino = PREP / f'{md5}.jpg'
            if not destino.exists():
                im.save(destino, quality=95)
            return {'md5': md5, 'huella': dhash(im), 'pixeles': ancho * alto,
                    'archivo': ruta.name, 'ruta': destino.relative_to(DATA).as_posix()}
    except Exception as e:
        print(f'[dañada] {ruta.name}: {e}')
        return None


def quitar_repetidas(df):
    padre = list(range(len(df)))

    def raiz(x):
        while padre[x] != x:
            padre[x] = padre[padre[x]]
            x = padre[x]
        return x

    # repetidas exactas (mismo MD5)
    for _, idx in df.groupby('md5').indices.items():
        for j in idx[1:]:
            padre[raiz(j)] = raiz(idx[0])
    # casi repetidas (distancia de Hamming entre huellas dHash)
    h = np.array(df['huella'].tolist(), dtype=np.uint64)
    bits = np.unpackbits(h.view(np.uint8).reshape(-1, 8), axis=1)
    for i in range(len(bits) - 1):
        d = (bits[i + 1:] != bits[i]).sum(axis=1)
        for j in np.where(d <= UMBRAL_CASI_IGUAL)[0]:
            padre[raiz(i + 1 + j)] = raiz(i)
    df['grupo'] = [raiz(i) for i in range(len(df))]

    # un grupo con clases distintas es ambiguo: se descarta entero
    ambiguos = df.groupby('grupo')['clase'].nunique()
    ambiguos = ambiguos[ambiguos > 1].index
    # se prefiere conservar la foto de campo y, después, la de mayor resolución
    df['prioridad'] = (df['tipo'] == 'campo').astype(int)
    limpio = (df[~df['grupo'].isin(ambiguos)]
              .sort_values(['prioridad', 'pixeles'], ascending=False)
              .drop_duplicates('grupo').sort_index())
    return limpio.drop(columns=['grupo', 'prioridad']), len(ambiguos)


def etiquetas_de_severidad(df):
    """Si existe ./data/**/etiquetado_severidad.csv con la columna 'severidad' llena
    (media / alta), las hojas con rancha pasan a esas dos clases. Si no, se usa
    la clasificación binaria sana / rancha."""
    csv = next(DATA.rglob('etiquetado_severidad.csv'), None)
    df['etiqueta'] = df['clase']
    if csv is None:
        print('No hay etiquetado de severidad: clasificación binaria (sana / rancha).')
        return df
    sev = pd.read_csv(csv, dtype=str).fillna('')
    sev['severidad'] = sev['severidad'].str.strip().str.lower()
    sev = sev[sev['severidad'].isin(['media', 'alta'])]
    if sev.empty:
        print(f'{csv.name} no tiene severidades llenas: clasificación binaria (sana / rancha).')
        return df
    mapa = dict(zip(sev['archivo'], sev['severidad']))
    es_rancha = df['clase'] == 'rancha'
    df.loc[es_rancha, 'etiqueta'] = df.loc[es_rancha, 'archivo'].map(mapa)
    sin = df['etiqueta'].isna().sum()
    df = df.dropna(subset=['etiqueta'])
    df['etiqueta'] = df['etiqueta'].replace({'media': 'severidad_media', 'alta': 'severidad_alta'})
    print(f'Etiquetado de severidad aplicado ({sin} imágenes con rancha sin etiqueta se descartan).')
    return df


def main():
    DATA.mkdir(exist_ok=True)
    PREP.mkdir(parents=True, exist_ok=True)
    descargar()
    descomprimir()

    inv = inventario()
    print(f'Imágenes encontradas: {len(inv)}. Calculando huellas y copias reducidas ...')
    medidas = [procesar(f) for f in inv.to_dict('records')]
    ok = [m is not None for m in medidas]
    danadas = len(ok) - sum(ok)
    df = pd.concat([inv[ok].reset_index(drop=True),
                    pd.DataFrame([m for m in medidas if m])], axis=1)

    antes = len(df)
    df, ambiguos = quitar_repetidas(df)
    df = etiquetas_de_severidad(df)
    df = df.drop(columns=['origen', 'huella'])
    df.to_csv(DATA / 'inventario.csv', index=False)

    print('\nRESUMEN DE LA PREPARACIÓN')
    print(f'  Imágenes dañadas retiradas:        {danadas}')
    print(f'  Repetidas o casi iguales retiradas: {antes - len(df)} '
          f'(grupos con clases distintas descartados: {ambiguos})')
    print(f'  Conjunto final: {len(df)} imágenes')
    print(pd.crosstab([df['tipo'], df['conjunto']], df['etiqueta'], margins=True, margins_name='Total'))
    print('\nListo: ./data/inventario.csv y ./data/preparadas/')


if __name__ == '__main__':
    main()
