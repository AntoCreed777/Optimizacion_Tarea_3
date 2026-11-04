from pathlib import Path
from typing import Any, TypedDict, cast

import gurobipy as gp
from gurobipy import GRB
from cplex.exceptions.errors import CplexSolverError
from docplex.mp.model import Model as CModel
from docplex.mp.relax_linear import LinearRelaxer
from docplex.mp.utils import DOcplexException

from src.aux import cargar_instancia
from src.constants import Optimizer, DIR_LOGS
from src.make_models import construir_modelo


class Metricas(TypedDict):
    solver: str
    estado: str
    objetivo: float | None
    tiempo_s: float
    nodos: float | None
    gap_pct: float | None


_EXCEPCIONES_SOLVER = (gp.GurobiError, CplexSolverError, DOcplexException)


def _estado_gurobi(status: int) -> str:
    estados = {
        gp.GRB.OPTIMAL: "OPTIMAL",
        gp.GRB.TIME_LIMIT: "TIME_LIMIT",
        gp.GRB.INFEASIBLE: "INFEASIBLE",
        gp.GRB.INF_OR_UNBD: "INF_OR_UNBD",
        gp.GRB.UNBOUNDED: "UNBOUNDED",
        gp.GRB.INTERRUPTED: "INTERRUPTED",
        gp.GRB.SUBOPTIMAL: "SUBOPTIMAL",
        gp.GRB.NUMERIC: "NUMERIC",
    }
    return estados.get(status, f"STATUS_{status}")


def _metricas_gurobi(model: gp.Model, incluir_gap: bool) -> Metricas:
    hay_solucion = model.SolCount > 0

    return {
        "solver": str(Optimizer.GUROBI),
        "estado": _estado_gurobi(model.Status),
        "objetivo": float(model.ObjVal) if hay_solucion else None,
        "tiempo_s": float(model.Runtime),
        "nodos": float(model.NodeCount),
        "gap_pct": float(model.MIPGap * 100) if incluir_gap and hay_solucion else None,
    }


def _metricas_cplex(model: CModel, incluir_gap: bool) -> Metricas:
    detalles = model.solve_details
    if detalles is None:
        raise RuntimeError("CPLEX no produjo detalles de resolución")

    solucion = model.solution
    hay_solucion = solucion is not None

    return {
        "solver": str(Optimizer.CPLEX),
        "estado": str(detalles.status),
        "objetivo": float(model.objective_value) if hay_solucion else None,
        "tiempo_s": float(detalles.time),
        "nodos": float(detalles.nb_nodes_processed),
        "gap_pct": float(detalles.mip_relative_gap * 100) if incluir_gap and hay_solucion else None,
    }


def _metricas(
    model: gp.Model | CModel, optimizer: Optimizer, incluir_gap: bool
) -> Metricas:
    match optimizer:
        case Optimizer.GUROBI:
            return _metricas_gurobi(cast(gp.Model, model), incluir_gap)
        case Optimizer.CPLEX:
            return _metricas_cplex(cast(CModel, model), incluir_gap)
        case _:
            raise ValueError(f"Optimizador no soportado: {optimizer!r}")


def _resultado_error(
    instancia: str, tipo_modelo: str, optimizer: Optimizer, error: Exception
) -> dict[str, Any]:
    return {
        "instancia": instancia,
        "tipo_modelo": tipo_modelo,
        "solver": str(optimizer),
        "estado": "ERROR",
        "objetivo": None,
        "tiempo_s": None,
        "nodos": None,
        "gap_pct": None,
        "error": f"{type(error).__name__}: {error}",
    }


def _cerrar_modelo(model: gp.Model | CModel | None, optimizer: Optimizer) -> None:
    if model is None:
        return
    match optimizer:
        case Optimizer.GUROBI:
            cast(gp.Model, model).dispose()
        case Optimizer.CPLEX:
            cast(CModel, model).end()
        case _:
            raise ValueError(f"Optimizador no soportado: {optimizer!r}")


def _ruta_log(prefix: str, nombre_modelo: str) -> Path:
    DIR_LOGS.mkdir(parents=True, exist_ok=True)
    base = DIR_LOGS / f"{prefix}_{nombre_modelo}.log"
    ruta = base
    indice = 2

    while ruta.exists():
        ruta = base.with_name(f"{base.stem}_{indice}{base.suffix}")
        indice += 1

    return ruta


def _ejecutar_y_guardar_log(
    model: gp.Model | CModel, optimizer: Optimizer, prefix: str
) -> None:
    match optimizer:
        case Optimizer.GUROBI:
            model = cast(gp.Model, model)

            path_log = _ruta_log(f"{prefix}_gurobi", model.ModelName)
            model.setParam(GRB.Param.LogToConsole, 0)
            model.setParam(GRB.Param.LogFile, str(path_log))
            model.optimize()

        case Optimizer.CPLEX:
            model = cast(CModel, model)

            path_log = _ruta_log(f"{prefix}_cplex", model.name)
            with path_log.open("w") as log_file:
                model.solve(log_output=log_file)

        case _:
            raise ValueError(f"Optimizador no soportado: {optimizer!r}")


def relajacion(
    model: gp.Model | CModel, optimizer: Optimizer
) -> tuple[gp.Model | CModel, Metricas]:
    """Resuelve la relajación continua y devuelve el modelo y sus métricas."""
    match optimizer:
        case Optimizer.GUROBI:
            model = cast(gp.Model, model)
            model_relaxed = model.relax()
        case Optimizer.CPLEX:
            model = cast(CModel, model)
            model_relaxed = LinearRelaxer.make_relaxed_model(model)
        case _:
            raise ValueError(f"Optimizador no soportado: {optimizer!r}")

    _ejecutar_y_guardar_log(model_relaxed, optimizer, "relajacion")
    return model_relaxed, _metricas(model_relaxed, optimizer, incluir_gap=False)


def resolver_modelo(model: gp.Model | CModel, optimizer: Optimizer) -> Metricas:
    """Resuelve un modelo entero y devuelve las métricas comparables."""
    _ejecutar_y_guardar_log(model, optimizer, "resolver_modelo")
    return _metricas(model, optimizer, incluir_gap=True)


def ejecutar_comparacion(
    ruta_instancia: Path,
) -> list[dict[str, Any]]:
    """Ejecuta relajación y modelo entero en ambos solvers por instancia.

    Cada corrida construye un modelo nuevo para evitar que la solución o el
    estado de un solver afecte la corrida del otro.
    """
    resultados: list[dict[str, Any]] = []
    instancia = cargar_instancia(ruta_instancia)

    for optimizer in (Optimizer.GUROBI, Optimizer.CPLEX):
        nombre = str(instancia["nombre"])
        modelo: gp.Model | CModel | None = None
        modelo_relajado: gp.Model | CModel | None = None

        try:
            modelo = construir_modelo(instancia, optimizer)
            modelo_relajado, relajacion_resultado = relajacion(
                modelo, optimizer
            )
            resultados.append({
                "instancia": nombre,
                "tipo_modelo": "relajacion_continua",
                **relajacion_resultado,
            })
        except _EXCEPCIONES_SOLVER as error:
            resultados.append(
                _resultado_error(
                    nombre, "relajacion_continua", optimizer, error
                )
            )
        finally:
            _cerrar_modelo(modelo_relajado, optimizer)
            _cerrar_modelo(modelo, optimizer)

        modelo_entero: gp.Model | CModel | None = None
        try:
            modelo_entero = construir_modelo(instancia, optimizer)
            entero_resultado = resolver_modelo(modelo_entero, optimizer)
            resultados.append({
                "instancia": nombre,
                "tipo_modelo": "entero",
                **entero_resultado,
            })
        except _EXCEPCIONES_SOLVER as error:
            resultados.append(
                _resultado_error(nombre, "entero", optimizer, error)
            )
        finally:
            _cerrar_modelo(modelo_entero, optimizer)

    return resultados
