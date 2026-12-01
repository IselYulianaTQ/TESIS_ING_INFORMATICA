"""
2_train.py - Entrenamiento y comparación de EfficientNet-B0 y ResNet-50
=======================================================================
Tesis: Detección y clasificación de severidad de la rancha (Phytophthora infestans)
en papa Yungay mediante EfficientNet-B0 y ResNet-50.

Lee los datos SOLO desde ./data/ (generada por 1_setup_data.py) y guarda todo en ./outputs/.

Procedimiento (capítulo III de la tesis):
  - Imágenes de campo: 10 % para la prueba (aislada) y el resto en validación cruzada
    estratificada k-fold (k = 5). Las imágenes de PlantVillage (laboratorio) solo se
    suman al entrenamiento de cada pliegue; validación y prueba son solo de campo.
  - Transferencia de aprendizaje desde ImageNet: 1) se congela la red base y se entrena
    la capa de clasificación; 2) ajuste fino de las últimas capas.
  - Adam, entropía cruzada (ponderada por clase por el desbalance), parada temprana
    según la pérdida de validación y semilla fija.
  - Cada arquitectura se entrena con y sin aumento de datos (hipótesis específica 2).
  - Métricas: exactitud, precisión, exhaustividad y F1 (global y por clase) y matriz de
    confusión. Comparación de modelos: prueba t pareada sobre los cinco pliegues
    (o Wilcoxon si las diferencias no son normales), alfa = 0.05.

Límite de recursos (equipo del profesor: Quadro P2000 de 5 GB, 62 GB de RAM):
  - VRAM: el proceso no puede usar más de VRAM_MAX_GB (set_per_process_memory_fraction).
    Si aun así falta memoria, el tamaño de lote se reduce a la mitad automáticamente.
  - RAM: las imágenes se leen del disco por lotes (no se cargan todas en memoria) y un
    control detiene el programa si el proceso supera RAM_MAX_GB.
  - CPU: como máximo 4 hilos de cálculo y 4 procesos de lectura de datos.

Uso:  python3 2_train.py            (experimento completo)
      python3 2_train.py --rapido   (prueba corta para comprobar que todo funciona)
"""
import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
OUT = BASE / 'outputs'
# los pesos preentrenados de ImageNet se guardan dentro del proyecto, no en el sistema
os.environ.setdefault('TORCH_HOME', str(DATA / 'pesos_preentrenados'))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy import stats
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# ---------------------------------------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------------------------------------
SEMILLA = 42
K_PLIEGUES = 5
PROPORCION_PRUEBA = 0.10
TAM_ENTRADA = 224
LOTE = 16                 # tamaño de lote inicial (cabe en 5 GB con ResNet-50 en fp32)
VRAM_MAX_GB = 4.0         # tope de memoria de GPU (la Quadro P2000 tiene 5 GB)
RAM_MAX_GB = 16.0         # tope de RAM del proceso y sus lectores de datos
HILOS_CPU = 4
LECTORES = 4              # procesos que leen imágenes en paralelo
ETAPA1 = {'epocas': 8, 'lr': 1e-3}    # solo la capa de clasificación
ETAPA2 = {'epocas': 20, 'lr': 1e-4}   # ajuste fino de las últimas capas
PACIENCIA = 4             # parada temprana: épocas sin mejorar la pérdida de validación
EQUILIBRAR_PLANTVILLAGE = True   # mismo número de imágenes de PlantVillage por clase
COMPARAR_SIN_AUMENTO = True      # entrena también sin aumento de datos (hipótesis 2)
ARQUITECTURAS = ['efficientnet_b0', 'resnet50']
ALFA = 0.05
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
        fraccion = min(0.95, VRAM_MAX_GB / total)
        torch.cuda.set_per_process_memory_fraction(fraccion, 0)
        print(f'GPU: {torch.cuda.get_device_name(0)} ({total:.1f} GB); '
              f'límite para este proceso: {fraccion * total:.1f} GB')
    else:
        disp = torch.device('cpu')
        print('No hay GPU disponible: se entrena en CPU (mucho más lento).')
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


def transformaciones(aumento):
    normalizar = [transforms.ToTensor(), transforms.Normalize(MEDIA_IMAGENET, DE_IMAGENET)]
    fija = transforms.Compose([transforms.Resize((TAM_ENTRADA, TAM_ENTRADA))] + normalizar)
    if not aumento:
        return fija, fija
    con_aumento = transforms.Compose([
        transforms.RandomResizedCrop(TAM_ENTRADA, scale=(0.7, 1.0)),   # recorte aleatorio
        transforms.RandomHorizontalFlip(),                              # volteo horizontal
        transforms.RandomRotation(20),                                  # rotación
        transforms.ColorJitter(brightness=0.3, contrast=0.3),           # brillo y contraste
    ] + normalizar)
    return con_aumento, fija


def particionar(inv, rapido):
    """Prueba (10 % de campo) + k pliegues estratificados con el resto de campo."""
    rng = np.random.default_rng(SEMILLA)
    campo = inv[inv['tipo'] == 'campo'].copy()
    lab = inv[inv['tipo'] == 'laboratorio'].copy()

    if EQUILIBRAR_PLANTVILLAGE and len(lab):
        n = lab['etiqueta'].value_counts().min()
        lab = lab.groupby('etiqueta').sample(n=n, random_state=SEMILLA)

    campo['particion'] = ''
    for _, idx in campo.groupby('etiqueta').indices.items():
        idx = rng.permutation(idx)
        n_prueba = round(len(idx) * PROPORCION_PRUEBA)
        campo.iloc[idx[:n_prueba], campo.columns.get_loc('particion')] = 'prueba'
        for k, j in enumerate(idx[n_prueba:]):
            campo.iloc[j, campo.columns.get_loc('particion')] = f'pliegue_{k % K_PLIEGUES + 1}'
    lab['particion'] = 'solo_entrenamiento'
    tabla = pd.concat([campo, lab], ignore_index=True)

    if rapido:   # muestra pequeña para comprobar el funcionamiento
        tabla = tabla.groupby(['particion', 'etiqueta']).head(4)
    return tabla


def semilla_lector(w):
    np.random.seed(SEMILLA + w)


def cargador(tabla, clases, t, lote, barajar, disp):
    g = torch.Generator().manual_seed(SEMILLA)
    lectores = LECTORES if disp.type == 'cuda' else min(LECTORES, 2)
    return DataLoader(Imagenes(tabla, clases, t), batch_size=lote, shuffle=barajar,
                      num_workers=lectores, pin_memory=disp.type == 'cuda', generator=g,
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--rapido', action='store_true', help='prueba corta (1 pliegue, 1 época)')
    args = ap.parse_args()

    inventario = DATA / 'inventario.csv'
    if not inventario.exists():
        sys.exit('ERROR: falta ./data/inventario.csv. Ejecute primero: python3 1_setup_data.py')
    for sub in ('modelos', 'historial', 'matrices_confusion'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    fijar_semilla(SEMILLA)
    disp = configurar_dispositivo()
    inv = pd.read_csv(inventario)
    clases = sorted(inv['etiqueta'].unique(), key=lambda c: (c != 'sana', c))
    tabla = particionar(inv, args.rapido)
    tabla.to_csv(OUT / 'particion.csv', index=False)
    print('Clases:', clases)
    print(pd.crosstab(tabla['particion'], tabla['etiqueta'], margins=True, margins_name='Total'))

    pliegues = [1] if args.rapido else list(range(1, K_PLIEGUES + 1))
    aumentos = [True, False] if COMPARAR_SIN_AUMENTO and not args.rapido else [True]
    filas, preds, mejores = [], [], {}
    lote, inicio = LOTE, time.time()

    for arq in ARQUITECTURAS:
        for aumento in aumentos:
            for pliegue in pliegues:
                etiqueta = f"{arq}_{'con' if aumento else 'sin'}_aumento_pliegue{pliegue}"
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
                pd.DataFrame(filas).to_csv(OUT / 'resultados_por_pliegue.csv', index=False)
                pd.DataFrame(hist).to_csv(OUT / 'historial' / f'{etiqueta}.csv', index=False)
                pd.DataFrame(mc, index=[f'real_{c}' for c in clases],
                             columns=[f'pred_{c}' for c in clases]).to_csv(
                    OUT / 'matrices_confusion' / f'{etiqueta}.csv')
                preds.append(pred.assign(modelo=etiqueta))
                print(f'   val: exactitud {m_val["exactitud"]:.3f}, F1 {m_val["f1_macro"]:.3f} | '
                      f'prueba: exactitud {m_pru["exactitud"]:.3f}, F1 {m_pru["f1_macro"]:.3f} '
                      f'({minutos:.1f} min)')
                # se guarda el mejor pliegue (F1 de validación) de cada arquitectura con aumento
                clave = arq if aumento else None
                if clave and m_val['f1_macro'] >= mejores.get(clave, -1):
                    mejores[clave] = m_val['f1_macro']
                    torch.save({'arquitectura': arq, 'clases': clases, 'pliegue': pliegue,
                                'estado': modelo.state_dict()},
                               OUT / 'modelos' / f'{arq}.pt')
                del modelo
                if disp.type == 'cuda':
                    torch.cuda.empty_cache()

    res = pd.DataFrame(filas)
    pd.concat(preds).to_csv(OUT / 'predicciones_prueba.csv', index=False)
    cols = ['exactitud_val', 'f1_macro_val', 'exactitud_prueba', 'precision_macro_prueba',
            'exhaustividad_macro_prueba', 'f1_macro_prueba']
    resumen = res.groupby(['arquitectura', 'aumento'])[cols].agg(['mean', 'std'])
    resumen.to_csv(OUT / 'resumen_metricas.csv')

    # Pruebas de hipótesis sobre los pliegues
    pruebas = []

    def serie(arq, aum, m):
        return res[(res['arquitectura'] == arq) & (res['aumento'] == aum)].sort_values('pliegue')[m].to_numpy()

    for m in ('f1_macro_val', 'exactitud_val'):
        for aum in aumentos:   # hipótesis general: EfficientNet-B0 frente a ResNet-50
            pruebas.append(comparar(serie(ARQUITECTURAS[0], aum, m), serie(ARQUITECTURAS[1], aum, m),
                                    f"{ARQUITECTURAS[0]} ({'con' if aum else 'sin'} aumento)",
                                    f"{ARQUITECTURAS[1]} ({'con' if aum else 'sin'} aumento)", m))
        if len(aumentos) == 2:   # hipótesis específica 2: con frente a sin aumento
            for arq in ARQUITECTURAS:
                pruebas.append(comparar(serie(arq, True, m), serie(arq, False, m),
                                        f'{arq} con aumento', f'{arq} sin aumento', m))
    pd.DataFrame(pruebas).to_csv(OUT / 'pruebas_estadisticas.csv', index=False)

    total_min = (time.time() - inicio) / 60
    json.dump({'clases': clases, 'dispositivo': torch.cuda.get_device_name(0) if disp.type == 'cuda' else 'CPU',
               'python': platform.python_version(), 'torch': torch.__version__,
               'lote_final': lote, 'semilla': SEMILLA, 'pliegues': len(pliegues),
               'minutos_totales': round(total_min, 1), 'modo_rapido': args.rapido},
              open(OUT / 'entorno.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False)

    pd.set_option('display.width', 160)
    print('\nRESUMEN (media y desviación estándar de los pliegues)')
    print(resumen.round(3))
    print('\nPRUEBAS ESTADÍSTICAS')
    print(pd.DataFrame(pruebas).round(4).to_string(index=False))
    print(f'\nTiempo total: {total_min:.1f} min. Resultados en ./outputs/')


if __name__ == '__main__':
    main()
