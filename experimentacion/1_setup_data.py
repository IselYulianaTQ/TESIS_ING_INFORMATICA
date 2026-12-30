"""
1_setup_data.py - Preparación del conjunto de datos
===================================================
Experimento: severidad de la rancha (Phytophthora infestans) en hojas de papa con
EfficientNet-B0 y ResNet-50 (proyecto de tesis, Cusco).
Los valores por defecto se leen de configuracion.txt.

Qué hace este script:
  1. Descarga los .zip del conjunto de datos desde Google Drive con gdown (IDs en
     configuracion.txt; archivos compartidos como "Cualquier persona con el enlace", Lector)
     y los guarda en ./data/zips/. Todas las rutas son relativas a la carpeta del proyecto.
     (Opcional: si se define la variable de entorno ZIPS_DIR, los copia desde esa carpeta
     en lugar de descargarlos.)
  2. Los descomprime en ./data/
  3. Hace la limpieza del análisis exploratorio (capítulo IV):
       - retira imágenes dañadas (que no se pueden abrir),
       - retira imágenes repetidas (exactas: MD5; casi iguales: huella perceptual dHash).
         De cada grupo conserva primero la propia, luego la de campo y, al final,
         la de mayor resolución.
  4. Guarda una copia reducida de cada imagen (lado menor de 256 px) en ./data/preparadas/
     para que el entrenamiento sea rápido y use poca memoria.
  5. Escribe ./data/inventario.csv con la ruta, el origen y la etiqueta de cada imagen.

Imágenes propias de campo (cuando existan): una carpeta data/Propias con esta estructura
    Propias/sana/...           Propias/severidad_media/...     Propias/severidad_alta/...
Ya vienen etiquetadas en las tres categorías del estudio. Si no hay imágenes propias,
el script sigue funcionando solo con los conjuntos públicos.

Uso:  python3 1_setup_data.py
"""
import hashlib
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import configuracion

# ---------------------------------------------------------------------------
# CONFIGURACIÓN: se lee de configuracion.txt
# ---------------------------------------------------------------------------
CONF = configuracion.leer()
DRIVE_ARCHIVOS = {
    'dataset.zip': CONF['DRIVE_CAJAMARCA'],                  # Cajamarca (Perú)
    'PlantVillage_papa.zip': CONF['DRIVE_PLANTVILLAGE'],     # PlantVillage
    'Potato_Uncontrolled.zip': CONF['DRIVE_JAVA_CENTRAL'],   # Java Central (Indonesia)
}

BASE = Path(__file__).resolve().parent      # carpeta del proyecto
DATA = BASE / 'data'
ZIPS = DATA / 'zips'
PREP = DATA / 'preparadas'
LADO_MENOR = CONF['LADO_MENOR']          # tamaño de las copias reducidas (luego se lleva a 224)
UMBRAL_CASI_IGUAL = CONF['UMBRAL_CASI_IGUAL']     # bits de diferencia de dHash para considerar dos fotos casi iguales
EXT = {'.jpg', '.jpeg', '.png'}

# Carpeta original -> (conjunto, tipo de imagen, clase)
# tipo: 'propias'     imágenes propias; son las únicas que se usan en validación y prueba
#       'campo'       conjuntos públicos de campo (solo entrenamiento si hay imágenes propias)
#       'laboratorio' PlantVillage (siempre solo entrenamiento)
PROP, CAJ, IND, PV = 'Propias (Cusco)', 'Cajamarca (Peru)', 'Java Central (Indonesia)', 'PlantVillage'
CARPETAS = [
    (PROP, 'propias', 'Propias/sana', 'sana'),
    (PROP, 'propias', 'Propias/severidad_media', 'severidad_media'),
    (PROP, 'propias', 'Propias/severidad_alta', 'severidad_alta'),
    (CAJ, 'campo', 'dataset/Health', 'sana'),
    (CAJ, 'campo', 'dataset/Phytophthora', 'rancha'),
    (IND, 'campo', 'Potato Leaf Disease Dataset in Uncontrolled Environment/Healthy', 'sana'),
    (IND, 'campo', 'Potato Leaf Disease Dataset in Uncontrolled Environment/Phytopthora', 'rancha'),
    (PV, 'laboratorio', 'PlantVillage_papa/Potato___healthy', 'sana'),
    (PV, 'laboratorio', 'PlantVillage_papa/Potato___Late_blight', 'rancha'),
]
PRIORIDAD = {'propias': 2, 'campo': 1, 'laboratorio': 0}   # qué copia se conserva en un grupo repetido
# Mientras no haya fotos propias ni etiquetado del especialista, las hojas con rancha de los
# conjuntos públicos se dividen en severidad media / alta de forma automática y provisional.
ETIQUETADO_AUTOMATICO = CONF['ETIQUETADO_AUTOMATICO']


def id_de_drive(texto):
    """Acepta un enlace de Drive o un ID y devuelve el ID."""
    for patron in (r'/d/([\w-]{20,})', r'[?&]id=([\w-]{20,})'):
        m = re.search(patron, texto)
        if m:
            return m.group(1)
    return texto.strip()


def reunir_zips():
    ZIPS.mkdir(parents=True, exist_ok=True)
    origen = os.environ.get('ZIPS_DIR')
    if origen:                                   # Colab: los zips están en una carpeta de Drive
        zips = sorted(Path(origen).glob('*.zip'))
        if not zips:
            sys.exit(f'ERROR: no hay archivos .zip en {origen}')
        for z in zips:
            destino = ZIPS / z.name
            if destino.exists() and destino.stat().st_size == z.stat().st_size:
                print(f'[ok] {z.name} ya estaba copiado')
                continue
            print(f'Copiando {z.name} desde Drive ...')
            shutil.copy2(z, destino)
        return

    import gdown                                 # sin ZIPS_DIR: descarga con gdown
    for nombre, enlace in DRIVE_ARCHIVOS.items():
        destino = ZIPS / nombre
        if destino.exists() and zipfile.is_zipfile(destino):
            print(f'[ok] {nombre} ya estaba descargado')
            continue
        if enlace.startswith('PEGAR_AQUI'):
            sys.exit(f'ERROR: falta el enlace de Drive de {nombre} en DRIVE_ARCHIVOS '
                     '(o defina ZIPS_DIR con la carpeta que contiene los zips).')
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
            if tipo != 'propias':                 # las fotos propias son opcionales mientras no existan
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
    # ('rancha' sin nivel y un nivel de severidad no se consideran clases distintas)
    sana = df['clase'].eq('sana')
    ambiguos = df.assign(es_sana=sana).groupby('grupo')['es_sana'].nunique()
    ambiguos = ambiguos[ambiguos > 1].index
    # se conserva primero la foto propia, luego la de campo y, después, la de mayor resolución
    df['prioridad'] = df['tipo'].map(PRIORIDAD)
    limpio = (df[~df['grupo'].isin(ambiguos)]
              .sort_values(['prioridad', 'pixeles'], ascending=False)
              .drop_duplicates('grupo').sort_index())
    return limpio.drop(columns=['grupo', 'prioridad']), len(ambiguos)


def porcentaje_lesion(ruta):
    """Estima el porcentaje del tejido de la hoja con lesiones, por color (espacio HSV):
    tejido verde = tono 33-90; lesión = tonos pardos, amarillentos o muy oscuros, dentro de
    la región de la hoja (lo verde, cerrado morfológicamente para incluir las manchas)."""
    import cv2
    hsv = cv2.cvtColor(cv2.imread(str(ruta)), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    verde = (h >= 33) & (h <= 90) & (s >= 40) & (v >= 40)
    lesion = (((h < 33) | (h > 160)) & (s >= 45) & (v >= 25)) | ((v < 60) & (s >= 35))
    hoja = cv2.morphologyEx(verde.astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    hoja = cv2.dilate(hoja, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)
    les = lesion & hoja
    tejido = (verde | les).sum()
    return 100.0 * les.sum() / tejido if tejido else 0.0


def severidad_automatica(df):
    """Etiquetado PROVISIONAL de severidad para las hojas con rancha de los conjuntos públicos,
    que solo distinguen sana / rancha. Se estima el porcentaje de área con lesiones de cada hoja
    y, dentro de cada conjunto, la mitad con más área afectada se etiqueta como severidad alta
    y la otra mitad como severidad media. Se reemplaza por el etiquetado del especialista
    (etiquetado_severidad.csv) o por las fotos propias ya etiquetadas."""
    rancha = df[df['clase'] == 'rancha'].copy()
    print(f'Etiquetado automático provisional de severidad: {len(rancha)} hojas con rancha ...')
    rancha['porcentaje_lesion'] = [porcentaje_lesion(DATA / r) for r in rancha['ruta']]
    mediana = rancha.groupby('conjunto')['porcentaje_lesion'].transform('median')
    rancha['severidad'] = np.where(rancha['porcentaje_lesion'] > mediana, 'alta', 'media')
    rancha[['conjunto', 'archivo', 'porcentaje_lesion', 'severidad']].to_csv(
        DATA / 'etiquetado_severidad_automatico.csv', index=False)
    return {a: f'severidad_{s}' for a, s in zip(rancha['archivo'], rancha['severidad'])}


def etiquetas_de_severidad(df):
    """Asigna la etiqueta final de cada imagen en las tres categorías del estudio.

    - Las imágenes propias ya vienen en las tres categorías (sana, severidad_media, severidad_alta).
    - Las hojas con rancha de los conjuntos públicos no indican su nivel. Si existe
      ./data/**/etiquetado_severidad.csv (columnas 'archivo' y 'severidad' = media / alta,
      llenado por el especialista), se usa ese etiquetado.
    - Si no existe y aún no hay fotos propias, se usa el etiquetado automático provisional
      (severidad_automatica). Con ETIQUETADO_AUTOMATICO = False se trabaja en dos clases.
    - Las hojas con rancha que quedan sin nivel se descartan."""
    df['etiqueta'] = df['clase']
    csv = next(DATA.rglob('etiquetado_severidad.csv'), None)
    hay_propias = (df['tipo'] == 'propias').any()
    if csv is None and not hay_propias and ETIQUETADO_AUTOMATICO:
        mapa = severidad_automatica(df)
        es_rancha = df['clase'] == 'rancha'
        df.loc[es_rancha, 'etiqueta'] = df.loc[es_rancha, 'archivo'].map(mapa).fillna('rancha')
    if csv is not None:
        sev = pd.read_csv(csv, dtype=str).fillna('')
        sev['severidad'] = sev['severidad'].str.strip().str.lower()
        sev = sev[sev['severidad'].isin(['media', 'alta'])]
        mapa = {a: f'severidad_{s}' for a, s in zip(sev['archivo'], sev['severidad'])}
        es_rancha = df['clase'] == 'rancha'
        df.loc[es_rancha, 'etiqueta'] = df.loc[es_rancha, 'archivo'].map(mapa).fillna('rancha')
        print(f'Etiquetado de {csv.name}: {len(mapa)} imágenes con nivel de severidad.')

    if df['etiqueta'].isin(['severidad_media', 'severidad_alta']).any():
        sin_nivel = (df['etiqueta'] == 'rancha').sum()
        df = df[df['etiqueta'] != 'rancha'].copy()
        print(f'Clasificación en tres categorías ({sin_nivel} hojas con rancha sin nivel se descartan).')
    else:
        print('Aún no hay imágenes con nivel de severidad: clasificación binaria (sana / rancha), '
              'solo para el análisis preliminar.')
    return df


def main():
    DATA.mkdir(exist_ok=True)
    PREP.mkdir(parents=True, exist_ok=True)
    reunir_zips()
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
    repetidas = antes - len(df)
    df = etiquetas_de_severidad(df)
    df = df.drop(columns=['origen', 'huella'])
    df.to_csv(DATA / 'inventario.csv', index=False)

    print('\nRESUMEN DE LA PREPARACIÓN')
    print(f'  Imágenes dañadas retiradas:        {danadas}')
    print(f'  Repetidas o casi iguales retiradas: {repetidas} '
          f'(grupos con clases distintas descartados: {ambiguos})')
    print(f'  Conjunto final: {len(df)} imágenes')
    print(pd.crosstab([df['tipo'], df['conjunto']], df['etiqueta'],
                      margins=True, margins_name='Total').to_string())
    if (df['etiqueta'] == 'severidad_media').any() and not (df['tipo'] == 'propias').any():
        print('\n[aviso] Severidad media / alta de los conjuntos públicos: etiquetado automático '
              'PROVISIONAL (ver data/etiquetado_severidad_automatico.csv).')
    if not (df['tipo'] == 'propias').any():
        print('\n[aviso] Todavía no hay imágenes propias: la validación y la prueba se harán con las '
              'imágenes de campo públicas (resultado preliminar).')
    print('\nListo: ./data/inventario.csv y ./data/preparadas/')


if __name__ == '__main__':
    main()
