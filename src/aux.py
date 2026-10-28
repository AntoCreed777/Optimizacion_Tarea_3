import json
from pathlib import Path


def cargar_instancia(ruta: Path) -> dict:

    with open(ruta, 'r') as archivo:
        instancia = json.load(archivo)

    instancia.setdefault("nombre", ruta.stem)

    return instancia
