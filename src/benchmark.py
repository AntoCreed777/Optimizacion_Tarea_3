"""Repite la resolución de un modelo N veces y guarda estadísticas de tiempo.

Uso:
    python3 -m src.benchmark --solver gurobi --instancia instancia_1 -n 10 [--relajacion]

Genera resultados/<instancia>_<solver>[_lp]_<N>.csv con las
columnas N, media_s, p25_s, p50_s, p75_s, desv_est_s.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.aux import cargar_instancia
from src.constants import DIR_INSTANCIAS, DIR_RESULTADOS, Optimizer
from src.experiments import (
    _EXCEPCIONES_SOLVER,
    _cerrar_modelo,
    relajacion,
    resolver_modelo,
)
from src.make_models import construir_modelo


def _resolver_ruta_instancia(instance_path: str) -> Path:
    """Acepta una ruta a un .json de una instancia del problema"""
    ruta = Path(instance_path)
    if ruta.is_file():
        return ruta

    candidata = DIR_INSTANCIAS / f"{ruta.stem}.json"
    if candidata.is_file():
        return candidata

    raise argparse.ArgumentTypeError(
        f"no se encontró la instancia '{instance_path}'."
    )


def _entero_positivo(valor: str) -> int:
    n = int(valor)
    if n < 1:
        raise argparse.ArgumentTypeError("debe ser un entero >= 1")
    return n


def _parsear_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mide el tiempo de resolución del modelo en N corridas."
    )
    parser.add_argument(
        "--solver",
        required=True,
        choices=[o.name.lower() for o in Optimizer],
        help="solver a utilizar",
    )
    parser.add_argument(
        "--instancia",
        required=True,
        type=_resolver_ruta_instancia,
        help="nombre de la instancia en instancias/ (ej. instancia_1) o ruta a un .json",
    )
    parser.add_argument(
        "-n",
        "--repeticiones",
        required=True,
        type=_entero_positivo,
        help="número de veces que se repite el experimento",
    )
    parser.add_argument(
        "--relajacion",
        action="store_true",
        help="resolver la relajación lineal (LP) en lugar del modelo entero",
    )
    return parser.parse_args()


def medir_tiempos(
    ruta_instancia: Path, optimizer: Optimizer, n: int, relajacion_LP: bool
) -> list[float]:
    """Construye y resuelve el modelo n veces; devuelve los tiempos del solver.

    Con relajacion_LP=True se resuelve la relajación lineal del modelo.
    """
    instancia = cargar_instancia(ruta_instancia)
    tiempos: list[float] = []

    for i in range(1, n + 1):
        modelo = None
        modelo_relajado = None
        try:
            modelo = construir_modelo(instancia, optimizer)
            if relajacion_LP:
                modelo_relajado, metricas = relajacion(modelo, optimizer)
            else:
                metricas = resolver_modelo(modelo, optimizer)
        finally:
            _cerrar_modelo(modelo_relajado, optimizer)
            _cerrar_modelo(modelo, optimizer)

        tiempos.append(metricas["tiempo_s"])
        print(
            f"[{i}/{n}] estado={metricas['estado']} "
            f"tiempo={metricas['tiempo_s']:.3f}s objetivo={metricas['objetivo']}"
        )

    return tiempos


def estadisticas(tiempos: list[float]) -> dict[str, float]:
    arr = np.asarray(tiempos, dtype=float)
    p25, p50, p75 = np.percentile(arr, [25, 50, 75])
    return {
        "N": len(arr),
        "media_s": float(arr.mean()),
        "p25_s": float(p25),
        "p50_s": float(p50),
        "p75_s": float(p75),
        # Desviación estándar muestral; indefinida (vacía en el CSV) si N = 1.
        "desv_est_s": float(arr.std(ddof=1)) if len(arr) > 1 else float("nan"),
    }


def main() -> int:
    args = _parsear_argumentos()
    optimizer = Optimizer[args.solver.upper()]
    ruta_instancia: Path = args.instancia

    tipo = "relajación LP" if args.relajacion else "entero"
    print(
        f"Instancia: {ruta_instancia.name} | solver: {optimizer} | "
        f"modelo: {tipo} | N = {args.repeticiones}"
    )
    try:
        tiempos = medir_tiempos(
            ruta_instancia, optimizer, args.repeticiones, args.relajacion
        )
    except _EXCEPCIONES_SOLVER as error:
        print(f"Error del solver: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    sufijo = "_lp" if args.relajacion else ""
    nombre = f"{ruta_instancia.stem}_{args.solver}{sufijo}_{args.repeticiones}.csv"
    ruta_csv = DIR_RESULTADOS / nombre
    pd.DataFrame([estadisticas(tiempos)]).to_csv(ruta_csv, index=False)

    print(f"Resultados guardados en {ruta_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
