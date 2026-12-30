"""Lee configuracion.txt (líneas NOMBRE = valor) y devuelve un diccionario."""
import ast
from pathlib import Path

ARCHIVO = Path(__file__).resolve().parent / 'configuracion.txt'


def leer(archivo=ARCHIVO):
    conf = {}
    for n, linea in enumerate(Path(archivo).read_text(encoding='utf-8').splitlines(), 1):
        texto = linea.split('#', 1)[0].strip()
        if not texto:
            continue
        if '=' not in texto:
            raise SystemExit(f'ERROR en {Path(archivo).name}, línea {n}: falta "=" ({linea.strip()})')
        nombre, valor = (p.strip() for p in texto.split('=', 1))
        try:
            conf[nombre] = ast.literal_eval(valor)
        except (ValueError, SyntaxError):
            conf[nombre] = valor
    return conf
