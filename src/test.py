from pathlib import Path
from typing import cast

import gurobipy as gp

from src.aux import cargar_instancia
from src.constants import Optimizer
from src.make_models import construir_modelo

if __name__ == "__main__":
    ruta_instancia = Path("instancias/instancia_1.json")
    instancia = cargar_instancia(ruta=ruta_instancia)

    optimizer = Optimizer.GUROBI

    modelo = construir_modelo(
        instancia=instancia,
        optimizer=optimizer,
        params=None
        )

    if optimizer == Optimizer.GUROBI:
        modelo = cast(gp.Model, modelo)
        modelo.optimize()

        hay_solucion = modelo.SolCount > 0
        objetivo = float(modelo.ObjVal) if hay_solucion else None

        print(f"Optimizador: {optimizer}")
        print(f"Hay solución: {hay_solucion}")
        print(f"Valor objetivo: {objetivo}")
