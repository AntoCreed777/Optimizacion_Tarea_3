"""
modelo_gurobi.py
Implementación exacta en Gurobi (gurobipy) del modelo PLEM conVRP-SLA
según la formulación algebraica definida en main.tex.

Incluye:
  - Construcción del modelo (con arco vacío (0, n+1, t) y filtros en (7) y (8)).
  - Punto 1: relajación continua y brecha de integralidad.
  - Punto 2: comparación de configuraciones del solver.
  - Punto 3: ajuste automático con model.tune().
  - Punto 4: sensibilidad con Model.fixed() y barrido paramétrico de Q.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, TypedDict

import gurobipy as gp
import pandas as pd
from gurobipy import GRB

DIR_BASE = Path(__file__).parent
DIR_INSTANCIAS = DIR_BASE / "instancias"
DIR_RESULTADOS = DIR_BASE / "resultados"

SEED = 0
TUNE_TIME_LIMIT = 1800                    # segundos totales de tuning


# =============================================================
# 1. Construcción del modelo
# =============================================================

def construir_modelo(datos, params=None):
    """
    Construye y configura el modelo de optimización conVRP-SLA a partir de los datos.

    Parámetros:
    -----------
    datos: dict con los datos de la instancia (leído de JSON)
    params: dict opcional con parámetros para Gurobi (ej. Cuts, Presolve, MIPFocus, etc.)

    Retorna:
    --------
    model: instancia de gp.Model configurada y lista para optimizar
    variables: diccionario con las variables de decisión (X, Z, W, dW, rW)
    restricciones: diccionario con referencias a grupos de restricciones clave (capacidad)
    """
    m = gp.Model(datos.get("nombre", "conVRP_SLA"))

    # -------------------------------------------------------------
    # 1.1 Conjuntos e índices
    # -------------------------------------------------------------
    D = datos["dias"]                           # Días: [1, 2, 3]
    R = datos["rutas"]                          # Rutas / Conductores: [1, 2, 3]
    n_clientes = datos["n_clientes"]            # 15
    N_C = list(range(1, n_clientes + 1))        # Clientes: 1..15
    depot_out = 0                               # Nodo ficticio de salida del depósito
    depot_in = n_clientes + 1                   # Nodo ficticio de retorno al depósito (16)
    N_TW = set(datos["N_TW"])                   # Clientes con ventana estricta

    # Pedidos activos (i, t)
    pedidos_dias = {int(k): v for k, v in datos["pedidos_dias"].items()}
    O = [(c, t) for t in D for c in pedidos_dias.get(t, [])]

    # Arcos A: depósito -> activos, activos <-> activos, activos -> depósito,
    # y arco vacío (0, n+1, t) para cada día
    arcos = []
    for t in D:
        activos_t = pedidos_dias.get(t, [])
        for j in activos_t:
            arcos.append((depot_out, j, t))
        for i in activos_t:
            for j in activos_t:
                if i != j:
                    arcos.append((i, j, t))
        for i in activos_t:
            arcos.append((i, depot_in, t))
        arcos.append((depot_out, depot_in, t))   # ruta sin pedidos en el día t

    # Adyacencia precomputada
    entrantes: dict[tuple[int, int], list[int]] = {}
    salientes: dict[tuple[int, int], list[int]] = {}
    for (i, j, t) in arcos:
        salientes.setdefault((i, t), []).append(j)
        entrantes.setdefault((j, t), []).append(i)

    # Parámetros
    td = {tuple(map(int, k.split(','))): v for k, v in datos["td"].items()}
    tt = {tuple(map(int, k.split(','))): v for k, v in datos["tt"].items()}
    st = {tuple(map(int, k.split(','))): v for k, v in datos["st"].items()}
    q = {tuple(map(int, k.split(','))): v for k, v in datos["q"].items()}
    ventanas = {int(k): v for k, v in datos["ventanas"].items()}

    # td y tt del arco (0, n+1) son 0
    td[(depot_out, depot_in)] = 0.0
    tt[(depot_out, depot_in)] = 0.0

    aW = float(datos["aW"])
    bW = float(datos["bW"])
    Q = float(datos["Q"])
    M = float(datos["M"])

    # -------------------------------------------------------------
    # 1.2 Variables de decisión
    # -------------------------------------------------------------
    # X^r_{ijt} in {0, 1}
    X = {}
    for r in R:
        for (i, j, t) in arcos:
            X[r, i, j, t] = m.addVar(vtype=GRB.BINARY, name=f"X_{r}_{i}_{j}_{t}")

    # Z^r_i in {0, 1}
    Z = {}
    for r in R:
        for i in N_C:
            Z[r, i] = m.addVar(vtype=GRB.BINARY, name=f"Z_{r}_{i}")

    # W_{it} >= 0: hora de llegada al cliente i en día t
    W = {}
    for (i, t) in O:
        W[i, t] = m.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=bW, name=f"W_{i}_{t}")

    # dW^r >= 0: hora de salida de la ruta r desde el depósito
    dW = {}
    for r in R:
        dW[r] = m.addVar(vtype=GRB.CONTINUOUS, lb=aW, ub=bW, name=f"dW_{r}")

    # rW^r_t >= 0: hora de retorno de la ruta r al depósito en el día t
    rW = {}
    for r in R:
        for t in D:
            rW[r, t] = m.addVar(vtype=GRB.CONTINUOUS, lb=aW, ub=bW, name=f"rW_{r}_{t}")

    # -------------------------------------------------------------
    # 1.3 Función objetivo
    # -------------------------------------------------------------
    m.setObjective(
        gp.quicksum(td[(i, j)] * X[r, i, j, t] for r in R for (i, j, t) in arcos),
        GRB.MINIMIZE,
    )

    # -------------------------------------------------------------
    # 1.4 Restricciones
    # -------------------------------------------------------------
    # (1) Asignación única cliente-ruta
    for i in N_C:
        m.addConstr(
            gp.quicksum(Z[r, i] for r in R) == 1,
            name=f"AsignacionRuta_{i}",
        )

    # (2) Flujo entrante
    for (j, t) in O:
        for r in R:
            m.addConstr(
                gp.quicksum(X[r, i, j, t] for i in entrantes[j, t]) == Z[r, j],
                name=f"FlujoEntrante_{j}_{t}_{r}",
            )

    # (3) Flujo saliente
    for (i, t) in O:
        for r in R:
            m.addConstr(
                gp.quicksum(X[r, i, j, t] for j in salientes[i, t]) == Z[r, i],
                name=f"FlujoSaliente_{i}_{t}_{r}",
            )

    # (4) Salida única del depósito por día y ruta (incluye arco vacío)
    for t in D:
        for r in R:
            m.addConstr(
                gp.quicksum(X[r, depot_out, j, t] for j in salientes[depot_out, t]) == 1,
                name=f"SalidaDepot_{r}_{t}",
            )

    # (5) Propagación de tiempos y Big-M entre clientes (subtour elimination)
    for (i, j, t) in arcos:
        if i in N_C and j in N_C:
            for r in R:
                m.addConstr(
                    W[i, t] + st[(i, t)] + tt[(i, j)] <= W[j, t] + M * (1 - X[r, i, j, t]),
                    name=f"BigM_{i}_{j}_{t}_{r}",
                )

    # (6) Ventanas de tiempo
    for (i, t) in O:
        if i in N_TW:
            a_i, b_i = ventanas[i]
            m.addConstr(W[i, t] >= a_i, name=f"TW_Min_{i}_{t}")
            m.addConstr(W[i, t] <= b_i, name=f"TW_Max_{i}_{t}")

    # (7) Salida del depósito -> primer cliente (solo j cliente)
    for (orig, j, t) in arcos:
        if orig == depot_out and j in N_C:
            for r in R:
                m.addConstr(
                    dW[r] + tt[(depot_out, j)] <= W[j, t] + M * (1 - X[r, depot_out, j, t]),
                    name=f"SalidaDepotTiempo_{j}_{t}_{r}",
                )

    # (8) Último cliente -> retorno al depósito (solo i cliente)
    for (i, dest, t) in arcos:
        if dest == depot_in and i in N_C:
            for r in R:
                m.addConstr(
                    W[i, t] + st[(i, t)] + tt[(i, depot_in)] <= rW[r, t] + M * (1 - X[r, i, depot_in, t]),
                    name=f"RetornoDepotTiempo_{i}_{t}_{r}",
                )

    # (9) Horario mínimo de apertura del depósito
    for r in R:
        m.addConstr(dW[r] >= aW, name=f"AperturaDepot_{r}")

    # (10) Horario máximo de cierre del depósito
    for t in D:
        for r in R:
            m.addConstr(rW[r, t] <= bW, name=f"CierreDepot_{r}_{t}")

    # (11) Capacidad por ruta y día
    constrs_capacidad = {}
    for r in R:
        for t in D:
            activos_t = pedidos_dias.get(t, [])
            constrs_capacidad[r, t] = m.addConstr(
                gp.quicksum(q[(i, t)] * Z[r, i] for i in activos_t) <= Q,
                name=f"Capacidad_{r}_{t}",
            )

    # -------------------------------------------------------------
    # 1.5 Parámetros de configuración
    # -------------------------------------------------------------
    # Configuración base exigida por pauta: 1 solo hilo y 10 minutos
    m.setParam("Threads", 1)
    m.setParam("TimeLimit", 600)
    m.setParam("Seed", SEED)

    if params:
        for param_name, param_val in params.items():
            m.setParam(param_name, param_val)

    m.update()

    variables = {"X": X, "Z": Z, "W": W, "dW": dW, "rW": rW}
    restricciones = {"capacidad": constrs_capacidad}

    return m, variables, restricciones


# =============================================================
# 2. Estructuras y utilidades de resultados
# =============================================================

ParametrosSolver = dict[str, Any]


class ResultadoExperimento(TypedDict):
    """Estructura tipada de los resultados de una corrida."""

    instancia: str
    experimento: str
    parametros: str
    estado: str
    soluciones: int
    objetivo: float | None
    cota: float | None
    gap_pct: float | None
    tiempo_s: float
    nodos: float


def nombre_estado(status: int) -> str:
    """Convierte el código de estado de Gurobi en texto."""
    estados: dict[int, str] = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INTERRUPTED: "INTERRUPTED",
        GRB.SUBOPTIMAL: "SUBOPTIMAL",
        GRB.NUMERIC: "NUMERIC",
    }
    return estados.get(status, f"STATUS_{status}")


def recopilar_resultados(
    modelo: gp.Model,
    instancia: str,
    experimento: str,
    parametros: ParametrosSolver | str | None = None,
) -> ResultadoExperimento:
    """
    Recopila las métricas de una optimización.
    objetivo y gap_pct quedan en None si no existe solución factible.
    """
    hay_solucion = modelo.SolCount > 0
    objetivo = float(modelo.ObjVal) if hay_solucion else None

    try:
        cota = float(modelo.ObjBound)
    except gp.GurobiError:
        cota = None

    # Gap explícito, controlando obj = 0
    gap_pct = None
    if objetivo is not None and cota is not None:
        if abs(objetivo) > 1e-9:
            gap_pct = abs(objetivo - cota) / abs(objetivo) * 100
        else:
            gap_pct = 0.0 if abs(cota) < 1e-9 else None

    if isinstance(parametros, str):
        parametros_txt = parametros
    else:
        parametros_txt = json.dumps(parametros or {}, sort_keys=True, ensure_ascii=False)

    return ResultadoExperimento(
        instancia=instancia,
        experimento=experimento,
        parametros=parametros_txt,
        estado=nombre_estado(modelo.Status),
        soluciones=int(modelo.SolCount),
        objetivo=objetivo,
        cota=cota,
        gap_pct=gap_pct,
        tiempo_s=float(modelo.Runtime),
        nodos=float(modelo.NodeCount),
    )


def optimizar_datos(
    datos: dict[str, Any],
    experimento: str = "Baseline",
    params: ParametrosSolver | None = None,
    post: Callable[[gp.Model, dict], Any] | None = None,
) -> tuple[ResultadoExperimento, Any]:
    """
    Construye y optimiza un modelo a partir de un dict de datos.
    `post(modelo, variables)` se ejecuta ANTES del dispose (útil para fixed()).
    Retorna (resultado, salida_de_post).
    """
    modelo, variables, _ = construir_modelo(datos, params=params)
    try:
        modelo.optimize()
        resultado = recopilar_resultados(
            modelo, str(datos.get("nombre", "instancia")), experimento, params
        )
        salida = post(modelo, variables) if post else None
        return resultado, salida
    finally:
        modelo.dispose()


def correr_experimento(
    instancia_json: str | Path,
    experimento: str = "Baseline",
    params: ParametrosSolver | None = None,
    post: Callable[[gp.Model, dict], Any] | None = None,
) -> tuple[ResultadoExperimento, Any]:
    """Carga una instancia JSON y la optimiza con los parámetros indicados."""
    with Path(instancia_json).open("r", encoding="utf-8") as f:
        datos: dict[str, Any] = json.load(f)
    datos.setdefault("nombre", Path(instancia_json).stem)
    return optimizar_datos(datos, experimento, params, post)


def guardar_resultados(resultados: dict[str, Any], archivo_salida: str | Path) -> None:
    """Agrega una fila al CSV; escribe la cabecera solo si el archivo es nuevo o está vacío."""
    ruta = Path(archivo_salida)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    escribir_cabecera = not ruta.exists() or ruta.stat().st_size == 0
    pd.DataFrame([resultados]).to_csv(
        ruta, mode="a", header=escribir_cabecera, index=False, encoding="utf-8"
    )


# =============================================================
# 3. Punto 1: relajación continua
# =============================================================

def resolver_relajacion(datos: dict[str, Any], z_milp: float | None) -> dict[str, Any]:
    """Relaja X y Z a [0,1] y calcula la brecha de integralidad."""
    m, _, _ = construir_modelo(datos)
    try:
        r = m.relax()
        r.optimize()
        z_lp = float(r.ObjVal) if r.Status == GRB.OPTIMAL else None

        brecha = None
        if z_lp is not None and z_milp is not None and abs(z_milp) > 1e-9:
            brecha = (z_milp - z_lp) / z_milp * 100

        return {
            "instancia": str(datos.get("nombre", "instancia")),
            "estado_lp": nombre_estado(r.Status),
            "objetivo_lp": z_lp,
            "objetivo_milp": z_milp,
            "brecha_integralidad_pct": brecha,
            "tiempo_lp_s": float(r.Runtime),
        }
    finally:
        m.dispose()


# =============================================================
# 4. Punto 2: configuraciones del solver
# =============================================================

def ejecutar_comparacion(
    instancia_json: str | Path,
    archivo_salida: str | Path,
) -> list[ResultadoExperimento]:
    """Ejecuta el baseline y las cinco configuraciones solicitadas."""
    experimentos: list[tuple[str, ParametrosSolver]] = [
        ("Baseline", {}),
        ("Cuts=0", {"Cuts": 0}),
        ("Presolve=0", {"Presolve": 0}),
        ("MIPFocus=1", {"MIPFocus": 1}),
        ("MIPFocus=3", {"MIPFocus": 3}),
        ("Heuristics=0", {"Heuristics": 0}),
    ]

    resultados: list[ResultadoExperimento] = []
    for nombre, parametros in experimentos:
        print(f"\nEjecutando {nombre}...")
        res, _ = correr_experimento(instancia_json, nombre, parametros)
        guardar_resultados(res, archivo_salida)
        resultados.append(res)
        print(
            f"Estado: {res['estado']} | "
            f"Objetivo: {res['objetivo']} | "
            f"Gap: {res['gap_pct']}% | "
            f"Tiempo: {res['tiempo_s']:.2f} s"
        )
    return resultados


def mejor_manual(resultados: list[ResultadoExperimento]) -> ResultadoExperimento | None:
    """Mejor configuración manual (sin baseline): menor objetivo; en empate, menor tiempo."""
    con_sol = [
        r for r in resultados
        if r["objetivo"] is not None and r["experimento"] != "Baseline"
    ]
    return min(con_sol, key=lambda r: (r["objetivo"], r["tiempo_s"])) if con_sol else None


# =============================================================
# 5. Punto 3: ajuste automático con tune()
# =============================================================

def correr_tune(
    datos: dict[str, Any],
    tune_time: int = TUNE_TIME_LIMIT,
    dir_salida: Path = DIR_RESULTADOS,
) -> ResultadoExperimento | None:
    """Ejecuta tune(), carga el mejor resultado, lo re-optimiza y guarda el .prm."""
    nombre = str(datos.get("nombre", "instancia"))
    m, _, _ = construir_modelo(datos)
    try:
        m.setParam("TuneTimeLimit", tune_time)
        t0 = time.perf_counter()
        m.tune()
        t_tune = time.perf_counter() - t0

        if m.TuneResultCount == 0:
            print("tune() no devolvió configuraciones.")
            return None

        m.getTuneResult(0)  # carga los mejores parámetros en el modelo

        # Reforzar restricciones de la pauta
        m.setParam("Threads", 1)
        m.setParam("TimeLimit", 600)

        dir_salida.mkdir(parents=True, exist_ok=True)
        ruta_prm = dir_salida / f"tune_{nombre}.prm"
        m.write(str(ruta_prm))
        params_tune: dict[str, Any] = {}
        for linea in ruta_prm.read_text(encoding="utf-8").splitlines():
            if linea.strip() and not linea.startswith("#"):
                nombre_p, valor = linea.split(maxsplit=1)
                params_tune[nombre_p] = valor
        params_tune["tiempo_tune_s"] = round(t_tune, 1)

        m.optimize()
        return recopilar_resultados(m, nombre, "Tune", params_tune)
    finally:
        m.dispose()


# =============================================================
# 6. Punto 4: sensibilidad
# =============================================================

def analizar_sensibilidad(m: gp.Model, variables: dict) -> pd.DataFrame | None:
    """Fija las enteras con fixed() y extrae Pi, holgura y rango SARHS de capacidad."""
    if m.SolCount == 0:
        return None
    f = m.fixed()
    try:
        f.setParam("Threads", 1)
        f.optimize()
        if f.Status != GRB.OPTIMAL:
            return None

        filas = []
        for c in f.getConstrs():
            if not c.ConstrName.startswith("Capacidad_"):
                continue
            _, r, t = c.ConstrName.split("_")
            filas.append({
                "ruta": int(r),
                "dia": int(t),
                "rhs_Q": c.RHS,
                "uso": c.RHS - c.Slack,
                "holgura": c.Slack,
                "precio_sombra_pi": c.Pi,
                "sarhs_low": c.SARHSLow,
                "sarhs_up": c.SARHSUp,
                "activa": abs(c.Slack) < 1e-6,
            })
        return pd.DataFrame(filas)
    finally:
        f.dispose()


# =============================================================
# 7. Orquestación
# =============================================================

def procesar_instancia(archivo: Path) -> None:
    stem = archivo.stem
    with archivo.open("r", encoding="utf-8") as f:
        datos = json.load(f)
    datos.setdefault("nombre", stem)

    # Evitar filas duplicadas al reejecutar
    salidas = {
        k: DIR_RESULTADOS / f"{k}_{stem}.csv"
        for k in ("resultados", "relajacion", "tune", "sensibilidad")
    }
    for p in salidas.values():
        p.unlink(missing_ok=True)

    # Punto 2 (incluye baseline)
    print(f"\n=== {stem}: configuraciones del solver ===")
    resultados = ejecutar_comparacion(archivo, salidas["resultados"])
    baseline = resultados[0]

    # Punto 4: fixed() sobre la incumbente (se repite el baseline con post)
    print("\n=== Sensibilidad (fixed) ===")
    _, df_sens = correr_experimento(archivo, "Baseline_sens", {}, post=analizar_sensibilidad)
    if df_sens is not None:
        df_sens.to_csv(salidas["sensibilidad"], index=False, encoding="utf-8")
    else:
        print("Sin solución factible: no se pudo analizar sensibilidad.")

    # Punto 1
    print("\n=== Relajación continua ===")
    rel = resolver_relajacion(datos, baseline["objetivo"])
    rel["estado_milp_baseline"] = baseline["estado"]  # aclara si z_MILP es solo incumbente
    guardar_resultados(rel, salidas["relajacion"])
    print(rel)

    # Punto 3
    print("\n=== tune() ===")
    res_tune = correr_tune(datos)
    if res_tune:
        guardar_resultados(res_tune, salidas["tune"])
        mm = mejor_manual(resultados)
        print(
            f"Baseline: {baseline['objetivo']} ({baseline['tiempo_s']:.1f}s) | "
            f"Mejor manual: {mm['experimento'] if mm else None} "
            f"{mm['objetivo'] if mm else None} | "
            f"Tune: {res_tune['objetivo']} ({res_tune['tiempo_s']:.1f}s)"
        )


if __name__ == "__main__":
    if not DIR_INSTANCIAS.is_dir():
        print(f"Directorio de instancias no válido: {DIR_INSTANCIAS}")
        sys.exit(1)

    archivos = sorted(p for p in DIR_INSTANCIAS.iterdir() if p.suffix.lower() == ".json")
    if not archivos:
        print(f"No hay instancias .json en: {DIR_INSTANCIAS}")
        sys.exit(1)

    for archivo in archivos:
        print(f"Instancia encontrada: {archivo.name}")
        procesar_instancia(archivo)