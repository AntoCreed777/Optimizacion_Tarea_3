import json
from pathlib import Path
from typing import Any
from .constants import DIR_RESULTADOS
from .schemas import DatosModeloDict


def cargar_instancia(ruta: Path) -> DatosModeloDict:

    with open(ruta, 'r') as archivo:
        instancia = json.load(archivo)

    instancia.setdefault("nombre", ruta.stem)

    return instancia


def guardar_resultados(
    resultados: list[dict[str, Any]],
    nombre_archivo: str = "resultados.json",
) -> None:
    """Guarda los resultados de los experimentos en formato JSON."""
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    ruta = DIR_RESULTADOS / nombre_archivo

    with ruta.open("w", encoding="utf-8") as archivo:
        json.dump(resultados, archivo, indent=2, ensure_ascii=False)
        archivo.write("\n")
