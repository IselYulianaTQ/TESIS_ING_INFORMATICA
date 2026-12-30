"""
2_train.py - Entrenamiento y comparación de EfficientNet-B0 y ResNet-50
=======================================================================
Experimento: severidad de la rancha (Phytophthora infestans) en hojas de papa con
EfficientNet-B0 y ResNet-50 (proyecto de tesis, Cusco).
Los valores por defecto se leen de configuracion.txt.

Lee los datos desde ./data/ (generada por 1_setup_data.py). Los resultados se guardan en
./outputs/ (o en la carpeta indicada por la variable de entorno opcional SALIDAS_DIR,
por ejemplo, una carpeta de Google Drive en Colab).

Procedimiento (capítulo III de la tesis):
  - Partición: las imágenes propias de campo se dividen en prueba (10 %, aislada) y validación
    cruzada estratificada k-fold (k = 5) con el resto. Las imágenes de los conjuntos
    públicos (Cajamarca, Java Central y PlantVillage) solo se suman al entrenamiento.
    Mientras no haya imágenes propias, las de campo públicas ocupan su lugar y
    PlantVillage queda solo para entrenamiento (resultado preliminar).
  - Preprocesamiento: corrección de iluminación (CLAHE en el canal de luminosidad),
    recorte central a 224 x 224 px y normalización con la media y la desviación de ImageNet.
  - Aumento de datos, solo en entrenamiento: recorte aleatorio, volteo horizontal,
    rotación y cambios de brillo y contraste. Ambas arquitecturas usan el mismo aumento.
    Cada arquitectura se entrena con y sin aumento de datos; las comparaciones entre
    arquitecturas y el umbral se evalúan con los modelos con aumento.
  - Transferencia de aprendizaje desde ImageNet: 1) se congela la red base y se entrena
    la capa de clasificación; 2) ajuste fino de las últimas capas.
  - Adam, entropía cruzada ponderada por clase (desbalance), parada temprana según la
    pérdida de validación y semilla fija.
  - Métricas: exactitud, precisión, exhaustividad y F1 (global y por clase) y matriz de
    confusión.
  - Tres pruebas (cada tesis las numera según su propio capítulo de hipótesis):
      umbral: ¿alguna arquitectura supera el 85 % en exactitud y F1 macro?;
      aumento de datos: ¿con aumento es mejor que sin aumento?;
      comparación de arquitecturas: ¿difieren EfficientNet-B0 y ResNet-50?
    Las dos últimas, con prueba t pareada sobre los cinco pliegues (o Wilcoxon si las
    diferencias no son normales), alfa = 0.05.

Si la ejecución se interrumpe, al volver a ejecutar el script se retoma desde el último pliegue
terminado (los resultados se guardan después de cada pliegue).

Uso:  python3 2_train.py            (experimento completo)
      python3 2_train.py --rapido   (prueba corta para comprobar que todo funciona)
      python3 2_train.py --demo     (demostración: 1 pliegue, pocas épocas, solo con aumento)
"""
import argparse
import json
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
OUT = Path(os.environ.get('SALIDAS_DIR', BASE / 'outputs'))
# los pesos preentrenados de ImageNet se guardan dentro del proyecto, no en el sistema
os.environ.setdefault('TORCH_HOME', str(DATA / 'pesos_preentrenados'))

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from scipy import stats
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

import configuracion

cv2.setNumThreads(0)      # OpenCV sin hilos propios: el paralelismo lo dan los lectores

# ---------------------------------------------------------------------------
# CONFIGURACIÓN: se lee de configuracion.txt (valores por defecto del experimento)
# ---------------------------------------------------------------------------
CONF = configuracion.leer()
SEMILLA = CONF['SEMILLA']
K_PLIEGUES = CONF['K_PLIEGUES']
PROPORCION_PRUEBA = CONF['PROPORCION_PRUEBA']
TAM_ENTRADA = CONF['TAM_ENTRADA']
LOTE = CONF['LOTE']                     # si falta memoria de GPU se reduce solo
VRAM_MAX_GB = CONF['VRAM_MAX_GB']
RAM_MAX_GB = CONF['RAM_MAX_GB']
HILOS_CPU = CONF['HILOS_CPU']
LECTORES = min(CONF['LECTORES'], os.cpu_count() or 1)
ETAPA1 = {'epocas': CONF['ETAPA1_EPOCAS'], 'lr': CONF['ETAPA1_LR']}   # solo la capa de clasificación
ETAPA2 = {'epocas': CONF['ETAPA2_EPOCAS'], 'lr': CONF['ETAPA2_LR']}   # ajuste fino de las últimas capas
PACIENCIA = CONF['PACIENCIA']
COMPARAR_SIN_AUMENTO = CONF['COMPARAR_SIN_AUMENTO']
ARQUITECTURAS = list(CONF['ARQUITECTURAS'])
ALFA = CONF['ALFA']
UMBRAL = CONF['UMBRAL']
MEDIA_IMAGENET, DE_IMAGENET = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def fijar_semilla(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def ram_usada_gb():
    """RAM (RSS) del proceso principal y de sus procesos hijos. Solo en Linux."""
    if not Path('/proc/self/status').exists():
        return None
    yo, total_kb = os.getpid(), 0
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():
            continue
        try:
            st = (d / 'status').read_text()
        except OSError:
            continue
        campos = dict(l.split(':', 1) for l in st.splitlines() if ':' in l)
        if d.name == str(yo) or campos.get('PPid', '').strip() == str(yo):
            total_kb += int(campos.get('VmRSS', '0 kB').split()[0])
    return total_kb / 1024 ** 2


def controlar_ram():
    usada = ram_usada_gb()
    if usada is not None and usada > RAM_MAX_GB:
        sys.exit(f'ERROR: se superó el límite de RAM ({usada:.1f} GB > {RAM_MAX_GB} GB).')


def configurar_dispositivo():
    torch.set_num_threads(HILOS_CPU)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        disp = torch.device('cuda')
        total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        if VRAM_MAX_GB:
            fraccion = min(0.95, VRAM_MAX_GB / total)
            torch.cuda.set_per_process_memory_fraction(fraccion, 0)
            print(f'GPU: {torch.cuda.get_device_name(0)} ({total:.1f} GB); '
                  f'límite para este proceso: {fraccion * total:.1f} GB')
        else:
            print(f'GPU: {torch.cuda.get_device_name(0)} ({total:.1f} GB)')
    else:
        disp = torch.device('cpu')
        print('No hay GPU disponible: se entrena en CPU (mucho más lento). '
              'En Colab: Entorno de ejecución > Cambiar tipo de entorno de ejecución > GPU.')
    return disp


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
class Imagenes(Dataset):
    def __init__(self, tabla, clases, transformacion):
        self.rutas = [DATA / r for r in tabla['ruta']]
        self.y = [clases.index(e) for e in tabla['etiqueta']]
        self.t = transformacion

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        with Image.open(self.rutas[i]) as im:
            return self.t(im.convert('RGB')), self.y[i]


class CorreccionIluminacion:
    """Corrige las diferencias de luz natural: ecualización adaptativa del histograma
    (CLAHE) aplicada solo al canal de luminosidad del espacio de color Lab, de modo que
    el color de las lesiones no se altera."""

    def __init__(self, limite=CONF['CLAHE_LIMITE'], celdas=8):
        self.limite, self.celdas = limite, celdas

    def __call__(self, im):
        lab = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=self.limite, tileGridSize=(self.celdas, self.celdas))
        lab[..., 0] = clahe.apply(lab[..., 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def transformaciones(aumento):
    """Transformaciones de entrenamiento (con o sin aumento de datos) y de evaluación."""
    normalizar = [transforms.ToTensor(), transforms.Normalize(MEDIA_IMAGENET, DE_IMAGENET)]
    evaluacion = transforms.Compose([
        CorreccionIluminacion(),
        transforms.Resize(TAM_ENTRADA),          # lado menor a 224 px, sin deformar la hoja
        transforms.CenterCrop(TAM_ENTRADA),      # recorte central a 224 x 224 px
    ] + normalizar)
    if not aumento:
        return evaluacion, evaluacion
    entrenamiento = transforms.Compose([
        CorreccionIluminacion(),
        transforms.RandomResizedCrop(TAM_ENTRADA, scale=(CONF['AUMENTO_RECORTE_MIN'], 1.0)),  # recorte aleatorio
        transforms.RandomHorizontalFlip(),                                                 # volteo horizontal
        transforms.RandomRotation(CONF['AUMENTO_ROTACION']),                               # rotación
        transforms.ColorJitter(brightness=CONF['AUMENTO_BRILLO'],
                               contrast=CONF['AUMENTO_CONTRASTE']),                        # brillo y contraste
    ] + normalizar)
    return entrenamiento, evaluacion


def particionar(inv, rapido):
    """Prueba (10 %) + k pliegues estratificados con las imágenes de evaluación.
    Imágenes de evaluación: las propias de campo; si aún no hay, las de campo públicas."""
    rng = np.random.default_rng(SEMILLA)
    hay_propias = bool((inv['tipo'] == 'propias').any())
    if hay_propias:
        evaluacion = inv[inv['tipo'] == 'propias'].copy()
        solo_ent = inv[inv['tipo'] != 'propias'].copy()
    else:
        evaluacion = inv[inv['tipo'] == 'campo'].copy()
        solo_ent = inv[inv['tipo'] == 'laboratorio'].copy()

    evaluacion['particion'] = ''
    for _, idx in evaluacion.groupby('etiqueta').indices.items():
        idx = rng.permutation(idx)
        n_prueba = round(len(idx) * PROPORCION_PRUEBA)
        evaluacion.iloc[idx[:n_prueba], evaluacion.columns.get_loc('particion')] = 'prueba'
        for k, j in enumerate(idx[n_prueba:]):
            evaluacion.iloc[j, evaluacion.columns.get_loc('particion')] = f'pliegue_{k % K_PLIEGUES + 1}'
    solo_ent['particion'] = 'solo_entrenamiento'
    tabla = pd.concat([evaluacion, solo_ent], ignore_index=True)

    if rapido:   # muestra pequeña para comprobar el funcionamiento
        tabla = tabla.groupby(['particion', 'etiqueta']).head(4)
    return tabla, hay_propias


def semilla_lector(w):
    np.random.seed(SEMILLA + w)


def cargador(tabla, clases, t, lote, barajar, disp):
    g = torch.Generator().manual_seed(SEMILLA)
    return DataLoader(Imagenes(tabla, clases, t), batch_size=lote, shuffle=barajar,
                      num_workers=LECTORES, pin_memory=disp.type == 'cuda', generator=g,
                      worker_init_fn=semilla_lector)


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
def crear_modelo(nombre, n_clases):
    if nombre == 'efficientnet_b0':
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_clases)
        cabeza, ultimas = m.classifier, m.features[-3:]       # últimos bloques MBConv + conv final
    else:
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n_clases)
        cabeza, ultimas = m.fc, m.layer4                       # último bloque residual
    return m, cabeza, ultimas


def entrenables(modelo, partes):
    for p in modelo.parameters():
        p.requires_grad = False
    for parte in partes:
        for p in parte.parameters():
            p.requires_grad = True


def modo_entrenamiento(modelo):
    """train(), pero las capas BatchNorm congeladas siguen con sus estadísticas de ImageNet."""
    modelo.train()
    for mod in modelo.modules():
        if isinstance(mod, nn.BatchNorm2d) and not any(p.requires_grad for p in mod.parameters()):
            mod.eval()


@torch.no_grad()
def predecir(modelo, datos, disp, perdida=None):
    modelo.eval()
    ys, ps, total, n = [], [], 0.0, 0
    for x, y in datos:
        x, y = x.to(disp, non_blocking=True), y.to(disp, non_blocking=True)
        salida = modelo(x)
        if perdida is not None:
            total += perdida(salida, y).item() * len(y)
            n += len(y)
        ys.append(y.cpu())
        ps.append(salida.argmax(1).cpu())
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), (total / n if n else None)


def entrenar_etapa(modelo, partes, etapa, ent, val, perdida, disp, historial, nombre_etapa, rapido):
    entrenables(modelo, partes)
    opt = torch.optim.Adam([p for p in modelo.parameters() if p.requires_grad], lr=etapa['lr'])
    mejor, mejor_estado, sin_mejora = float('inf'), None, 0
    for epoca in range(1 if rapido else etapa['epocas']):
        modo_entrenamiento(modelo)
        suma, n = 0.0, 0
        for b, (x, y) in enumerate(ent):
            x, y = x.to(disp, non_blocking=True), y.to(disp, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            l = perdida(modelo(x), y)
            l.backward()
            opt.step()
            suma += l.item() * len(y)
            n += len(y)
            if b % 25 == 0:
                controlar_ram()
        _, _, l_val = predecir(modelo, val, disp, perdida)
        historial.append({'etapa': nombre_etapa, 'epoca': epoca + 1,
                          'perdida_entrenamiento': suma / n, 'perdida_validacion': l_val})
        print(f'      {nombre_etapa} época {epoca + 1}: pérdida ent. {suma / n:.4f} | val. {l_val:.4f}')
        if l_val < mejor - 1e-4:
            mejor, sin_mejora = l_val, 0
            mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= PACIENCIA:
                print('      parada temprana')
                break
    modelo.load_state_dict(mejor_estado)


# ---------------------------------------------------------------------------
# Métricas y pruebas estadísticas
# ---------------------------------------------------------------------------
def metricas(y, p, clases):
    k = len(clases)
    mc = np.zeros((k, k), dtype=int)
    for a, b in zip(y, p):
        mc[a, b] += 1
    r = {'exactitud': np.trace(mc) / mc.sum()}
    prec, exh, f1 = [], [], []
    for i, c in enumerate(clases):
        tp = mc[i, i]
        pr = tp / mc[:, i].sum() if mc[:, i].sum() else 0.0
        ex = tp / mc[i, :].sum() if mc[i, :].sum() else 0.0
        f = 2 * pr * ex / (pr + ex) if pr + ex else 0.0
        r[f'precision_{c}'], r[f'exhaustividad_{c}'], r[f'f1_{c}'] = pr, ex, f
        prec.append(pr); exh.append(ex); f1.append(f)
    r['precision_macro'], r['exhaustividad_macro'], r['f1_macro'] = map(np.mean, (prec, exh, f1))
    return r, mc


def comparar(a, b, nombre_a, nombre_b, metrica):
    """Prueba t pareada (o Wilcoxon si las diferencias no son normales)."""
    d = np.asarray(a) - np.asarray(b)
    fila = {'comparacion': f'{nombre_a} vs {nombre_b}', 'metrica': metrica,
            'media_A': np.mean(a), 'media_B': np.mean(b), 'diferencia_media': d.mean(), 'n': len(d)}
    if len(d) < 3 or np.allclose(d, d[0]):
        return {**fila, 'prueba': 'no aplicable (pocos pliegues o diferencias constantes)'}
    p_normal = stats.shapiro(d).pvalue
    if p_normal >= ALFA:
        res, prueba = stats.ttest_rel(a, b), 't pareada'
    else:
        res, prueba = stats.wilcoxon(a, b), 'Wilcoxon'
    return {**fila, 'p_shapiro_diferencias': p_normal, 'prueba': prueba,
            'estadistico': res.statistic, 'p_valor': res.pvalue,
            'decision': 'se rechaza H0' if res.pvalue < ALFA else 'no se rechaza H0'}


def verificar_hipotesis(res, clases, pruebas, pruebas_aumento):
    """Umbral: con al menos una arquitectura (con aumento), exactitud y F1 macro > 85 %
    (media de los pliegues, en validación y en prueba).
    Aumento de datos: con aumento > sin aumento (prueba t pareada o Wilcoxon).
    Comparación de arquitecturas: H0/H1, EfficientNet-B0 frente a ResNet-50."""
    filas = []
    con = res[res['aumento']]
    for arq in ARQUITECTURAS:
        r = con[con['arquitectura'] == arq]
        if r.empty:
            continue
        glob = {f'{m}_{p}': r[f'{m}_{p}'].mean()
                for m in ('exactitud', 'f1_macro') for p in ('val', 'prueba')}
        por_clase = {f'f1_{c}_{p}': r[f'f1_{c}_{p}'].mean() for c in clases for p in ('val', 'prueba')}
        filas.append({'arquitectura': arq, **glob, **por_clase,
                      'supera_umbral': min(glob.values()) > UMBRAL})
    tabla = pd.DataFrame(filas)

    def he2(p):   # mejora si con aumento es significativamente MAYOR que sin aumento
        if 'p_valor' not in p:
            return p['prueba']
        return ('mejora significativa (se rechaza H0)' if p['p_valor'] < ALFA and p['diferencia_media'] > 0
                else 'sin mejora significativa (no se rechaza H0)')

    decision = {
        f'umbral_{UMBRAL:.0%}': ('alguna arquitectura lo supera en validación y prueba (se rechaza H0)'
                                 if tabla['supera_umbral'].any()
                                 else 'ninguna arquitectura lo supera en validación y prueba (no se rechaza H0)'),
        'aumento_de_datos': {f"{p['comparacion']} ({p['metrica']})": he2(p) for p in pruebas_aumento},
        'comparacion_de_arquitecturas': {p['metrica']: p.get('decision', p['prueba']) for p in pruebas},
    }
    return tabla, decision


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def un_entrenamiento(arq, aumento, pliegue, tabla, clases, disp, lote, rapido):
    fijar_semilla(SEMILLA + pliegue)
    t_ent, t_eval = transformaciones(aumento)
    ent_tabla = tabla[(tabla['particion'].str.startswith('pliegue_')
                       & (tabla['particion'] != f'pliegue_{pliegue}'))
                      | (tabla['particion'] == 'solo_entrenamiento')]
    val_tabla = tabla[tabla['particion'] == f'pliegue_{pliegue}']
    pru_tabla = tabla[tabla['particion'] == 'prueba']
    ent = cargador(ent_tabla, clases, t_ent, lote, True, disp)
    val = cargador(val_tabla, clases, t_eval, lote, False, disp)
    pru = cargador(pru_tabla, clases, t_eval, lote, False, disp)

    # pesos por clase (inversos a la frecuencia) para compensar el desbalance
    frec = ent_tabla['etiqueta'].value_counts().reindex(clases).fillna(0).to_numpy()
    pesos = torch.tensor(frec.sum() / (len(clases) * np.maximum(frec, 1)), dtype=torch.float32)
    perdida = nn.CrossEntropyLoss(weight=pesos.to(disp))

    modelo, cabeza, ultimas = crear_modelo(arq, len(clases))
    modelo.to(disp)
    hist = []
    entrenar_etapa(modelo, [cabeza], ETAPA1, ent, val, perdida, disp, hist, 'etapa1_cabeza', rapido)
    entrenar_etapa(modelo, [cabeza, ultimas], ETAPA2, ent, val, perdida, disp, hist,
                   'etapa2_ajuste_fino', rapido)

    yv, pv, _ = predecir(modelo, val, disp)
    yt, pt, _ = predecir(modelo, pru, disp)
    m_val, _ = metricas(yv, pv, clases)
    m_pru, mc = metricas(yt, pt, clases)
    pred = pru_tabla[['ruta', 'conjunto', 'etiqueta']].assign(
        prediccion=[clases[i] for i in pt])
    return modelo, hist, m_val, m_pru, mc, pred, len(ent_tabla)


def main():
    global OUT, ETAPA1, ETAPA2
    ap = argparse.ArgumentParser()
    ap.add_argument('--rapido', action='store_true', help='prueba corta (1 pliegue, 1 época)')
    ap.add_argument('--demo', action='store_true',
                    help='demostración con todos los datos: 1 pliegue, 2 + 3 épocas, solo con aumento')
    args = ap.parse_args()
    if args.rapido:   # la prueba rápida siempre empieza de cero, en su propia carpeta
        OUT = OUT / 'prueba_rapida'
        shutil.rmtree(OUT, ignore_errors=True)
    elif args.demo:   # demostración: todos los datos limpios, pero 1 pliegue y pocas épocas
        OUT = OUT / 'demo'
        shutil.rmtree(OUT, ignore_errors=True)
        ETAPA1 = {**ETAPA1, 'epocas': 2}
        ETAPA2 = {**ETAPA2, 'epocas': 3}

    inventario = DATA / 'inventario.csv'
    if not inventario.exists():
        sys.exit('ERROR: falta ./data/inventario.csv. Ejecute primero: python3 1_setup_data.py')
    for sub in ('modelos', 'historial', 'matrices_confusion', 'predicciones'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    fijar_semilla(SEMILLA)
    disp = configurar_dispositivo()
    inv = pd.read_csv(inventario)
    orden = ['sana', 'severidad_media', 'severidad_alta', 'rancha']
    clases = sorted(inv['etiqueta'].unique(), key=lambda c: orden.index(c) if c in orden else 9)
    tabla, hay_propias = particionar(inv, args.rapido)

    # Si ya hay resultados de una ejecución anterior con la MISMA partición, se retoma.
    archivo_part, archivo_res = OUT / 'particion.csv', OUT / 'resultados_por_pliegue.csv'
    filas = []
    if archivo_part.exists() and archivo_res.exists():
        previa = pd.read_csv(archivo_part)
        misma = (len(previa) == len(tabla)
                 and (previa[['ruta', 'particion']].to_numpy() == tabla[['ruta', 'particion']].to_numpy()).all())
        if not misma:
            sys.exit(f'ERROR: {OUT} tiene resultados de otro conjunto de datos. '
                     'Use otra carpeta de resultados (SALIDAS_DIR) o borre la anterior.')
        filas = pd.read_csv(archivo_res).to_dict('records')
        print(f'Se retoma la ejecución anterior: {len(filas)} entrenamientos ya terminados.')
    tabla.to_csv(archivo_part, index=False)

    print('Clases:', clases)
    print('Imágenes de evaluación:', 'propias de campo' if hay_propias else
          'campo públicas (aún no hay imágenes propias; resultado preliminar)')
    print(pd.crosstab(tabla['particion'], tabla['etiqueta'], margins=True, margins_name='Total'))

    pliegues = [1] if (args.rapido or args.demo) else list(range(1, K_PLIEGUES + 1))
    aumentos = [True, False] if COMPARAR_SIN_AUMENTO and not args.demo else [True]
    hechos = {(f['arquitectura'], bool(f['aumento']), int(f['pliegue'])) for f in filas}
    mejores = {}
    for f in filas:
        if bool(f['aumento']):
            mejores[f['arquitectura']] = max(mejores.get(f['arquitectura'], -1), f['f1_macro_val'])
    lote, inicio = LOTE, time.time()

    for arq in ARQUITECTURAS:
        for aumento in aumentos:
            for pliegue in pliegues:
                etiqueta = f"{arq}_{'con' if aumento else 'sin'}_aumento_pliegue{pliegue}"
                if (arq, aumento, pliegue) in hechos:
                    print(f'\n=== {etiqueta}: ya terminado, se omite ===')
                    continue
                print(f'\n=== {etiqueta} (lote {lote}) ===')
                t0 = time.time()
                while True:
                    try:
                        modelo, hist, m_val, m_pru, mc, pred, n_ent = un_entrenamiento(
                            arq, aumento, pliegue, tabla, clases, disp, lote, args.rapido)
                        break
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if lote <= 2:
                            raise
                        lote //= 2
                        print(f'   sin memoria de GPU: se repite con lote {lote}')
                minutos = (time.time() - t0) / 60
                fila = {'arquitectura': arq, 'aumento': aumento, 'pliegue': pliegue,
                        'imagenes_entrenamiento': n_ent, 'lote': lote, 'minutos': minutos}
                fila.update({f'{k}_val': v for k, v in m_val.items()})
                fila.update({f'{k}_prueba': v for k, v in m_pru.items()})
                filas.append(fila)
                pd.DataFrame(filas).to_csv(archivo_res, index=False)
                pd.DataFrame(hist).to_csv(OUT / 'historial' / f'{etiqueta}.csv', index=False)
                pd.DataFrame(mc, index=[f'real_{c}' for c in clases],
                             columns=[f'pred_{c}' for c in clases]).to_csv(
                    OUT / 'matrices_confusion' / f'{etiqueta}.csv')
                pred.assign(modelo=etiqueta).to_csv(OUT / 'predicciones' / f'{etiqueta}.csv', index=False)
                print(f'   val: exactitud {m_val["exactitud"]:.3f}, F1 {m_val["f1_macro"]:.3f} | '
                      f'prueba: exactitud {m_pru["exactitud"]:.3f}, F1 {m_pru["f1_macro"]:.3f} '
                      f'({minutos:.1f} min)')
                # se guarda el mejor pliegue (F1 macro de validación) de cada arquitectura con aumento
                if aumento and m_val['f1_macro'] >= mejores.get(arq, -1):
                    mejores[arq] = m_val['f1_macro']
                    torch.save({'arquitectura': arq, 'clases': clases, 'pliegue': pliegue,
                                'estado': modelo.state_dict()},
                               OUT / 'modelos' / f'{arq}.pt')
                del modelo
                if disp.type == 'cuda':
                    torch.cuda.empty_cache()

    res = pd.DataFrame(filas)
    res['aumento'] = res['aumento'].astype(bool)
    pd.concat([pd.read_csv(p) for p in sorted((OUT / 'predicciones').glob('*.csv'))]).to_csv(
        OUT / 'predicciones_prueba.csv', index=False)
    cols = ['exactitud_val', 'f1_macro_val', 'exactitud_prueba', 'precision_macro_prueba',
            'exhaustividad_macro_prueba', 'f1_macro_prueba']
    resumen = res.groupby(['arquitectura', 'aumento'])[cols].agg(['mean', 'std'])
    resumen.to_csv(OUT / 'resumen_metricas.csv')

    def serie(arq, aum, m):
        return res[(res['arquitectura'] == arq) & (res['aumento'] == aum)].sort_values('pliegue')[m].to_numpy()

    # Comparación de arquitecturas (H0/H1): EfficientNet-B0 frente a ResNet-50, ambas con aumento
    pruebas = [comparar(serie(ARQUITECTURAS[0], True, m), serie(ARQUITECTURAS[1], True, m),
                        f'{ARQUITECTURAS[0]} (con aumento)', f'{ARQUITECTURAS[1]} (con aumento)', m)
               for m in ('exactitud_val', 'f1_macro_val')]
    # Aumento de datos: cada arquitectura con frente a sin aumento
    pruebas_aumento = []
    if len(aumentos) == 2:
        pruebas_aumento = [comparar(serie(arq, True, m), serie(arq, False, m),
                                    f'{arq} con aumento', f'{arq} sin aumento', m)
                           for arq in ARQUITECTURAS for m in ('exactitud_val', 'f1_macro_val')]
    pd.DataFrame(pruebas_aumento + pruebas).to_csv(OUT / 'pruebas_estadisticas.csv', index=False)

    # Decisión sobre el umbral del 85 %, el aumento de datos y la comparación de arquitecturas
    verificacion, decision = verificar_hipotesis(res, clases, pruebas, pruebas_aumento)
    verificacion.to_csv(OUT / 'verificacion_umbral.csv', index=False)

    total_min = (time.time() - inicio) / 60
    json.dump({'clases': clases, 'imagenes_de_evaluacion': 'propias de campo' if hay_propias else 'campo publicas',
               'dispositivo': torch.cuda.get_device_name(0) if disp.type == 'cuda' else 'CPU',
               'python': platform.python_version(), 'torch': torch.__version__,
               'torchvision': torchvision.__version__, 'opencv': cv2.__version__,
               'lote_final': lote, 'semilla': SEMILLA, 'pliegues': len(pliegues),
               'minutos_esta_sesion': round(total_min, 1), 'modo_rapido': args.rapido,
               'configuracion': CONF, 'decision': decision},
              open(OUT / 'entorno.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False)

    pd.set_option('display.width', 160)
    print('\nRESUMEN (media y desviación estándar de los pliegues)')
    print(resumen.round(3))
    print('\nCOMPARACIÓN DE ARQUITECTURAS: EfficientNet-B0 frente a ResNet-50 (con aumento)')
    print(pd.DataFrame(pruebas).round(4).to_string(index=False))
    if pruebas_aumento:
        print('\nAUMENTO DE DATOS: con frente a sin aumento')
        print(pd.DataFrame(pruebas_aumento).round(4).to_string(index=False))
    print(f'\nUMBRAL DEL {UMBRAL:.0%} (modelos con aumento) Y DECISIÓN FINAL')
    print(verificacion.round(3).to_string(index=False))
    print(json.dumps(decision, indent=2, ensure_ascii=False))
    print(f'\nTiempo de esta sesión: {total_min:.1f} min. Resultados en {OUT}')


if __name__ == '__main__':
    main()
