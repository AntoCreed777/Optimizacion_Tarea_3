from typing import cast

import gurobipy as gp
from docplex.mp.linear import LinearExpr
from docplex.mp.model import Model as CModel
from gurobipy import GRB

from .constants import SEED, Optimizer
from .schemas import DatosModeloDict, DatosModelo


def construir_modelo_gurobi(
        datos: DatosModelo,
        params=None
    ) -> gp.Model:
    """
    Construye y configura el modelo de optimización conVRP-SLA a partir de los datos.

    Parámetros:
    -----------
    datos: instancia preprocesada en un objeto DatosModelo
    params: dict opcional con parámetros para Gurobi (ej. Cuts, Presolve, MIPFocus, etc.)

    Retorna:
    --------
    model: instancia de gp.Model configurada y lista para optimizar
    variables: diccionario con las variables de decisión (X, Z, W, dW, rW)
    restricciones: diccionario con referencias a grupos de restricciones clave (capacidad)
    """

    m = gp.Model(datos.instancia.get("nombre", "conVRP_SLA"))

    # -------------------------------------------------------------
    # 1.2 Variables de decisión
    # -------------------------------------------------------------
    # X^r_{ijt} in {0, 1}
    X = {}
    for r in datos.rutas:
        for (i, j, t) in datos.arcos:
            X[r, i, j, t] = m.addVar(vtype=GRB.BINARY, name=f"X_{r}_{i}_{j}_{t}")

    # Z^r_i in {0, 1}
    Z = {}
    for r in datos.rutas:
        for i in datos.N_C:
            Z[r, i] = m.addVar(vtype=GRB.BINARY, name=f"Z_{r}_{i}")

    # W_{it} >= 0: hora de llegada al cliente i en día t
    W = {}
    for (i, t) in datos.O:
        W[i, t] = m.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=datos.bW, name=f"W_{i}_{t}")

    # dW^r >= 0: hora de salida de la ruta r desde el depósito
    dW = {}
    for r in datos.rutas:
        dW[r] = m.addVar(vtype=GRB.CONTINUOUS, lb=datos.aW, ub=datos.bW, name=f"dW_{r}")

    # rW^r_t >= 0: hora de retorno de la ruta r al depósito en el día t
    rW = {}
    for r in datos.rutas:
        for t in datos.dias:
            rW[r, t] = m.addVar(vtype=GRB.CONTINUOUS, lb=datos.aW, ub=datos.bW, name=f"rW_{r}_{t}")

    # -------------------------------------------------------------
    # 1.3 Función objetivo
    # -------------------------------------------------------------
    m.setObjective(
        gp.quicksum(datos.td[(i, j)] * X[r, i, j, t] for r in datos.rutas for (i, j, t) in datos.arcos),
        GRB.MINIMIZE,
    )

    # -------------------------------------------------------------
    # 1.4 Restricciones
    # -------------------------------------------------------------
    # (1) Asignación única cliente-ruta
    for i in datos.N_C:
        m.addConstr(
            gp.quicksum(Z[r, i] for r in datos.rutas) == 1,
            name=f"AsignacionRuta_{i}",
        )

    # (2) Flujo entrante
    for (j, t) in datos.O:
        for r in datos.rutas:
            m.addConstr(
                gp.quicksum(X[r, i, j, t] for i in datos.entrantes[j, t]) == Z[r, j],
                name=f"FlujoEntrante_{j}_{t}_{r}",
            )

    # (3) Flujo saliente
    for (i, t) in datos.O:
        for r in datos.rutas:
            m.addConstr(
                gp.quicksum(X[r, i, j, t] for j in datos.salientes[i, t]) == Z[r, i],
                name=f"FlujoSaliente_{i}_{t}_{r}",
            )

    # (4) Salida única del depósito por día y ruta (incluye arco vacío)
    for t in datos.dias:
        for r in datos.rutas:
            m.addConstr(
                gp.quicksum(X[r, datos.depot_out, j, t] for j in datos.salientes[datos.depot_out, t]) == 1,
                name=f"SalidaDepot_{r}_{t}",
            )

    # (5) Propagación de tiempos y Big-M entre clientes (subtour elimination)
    for (i, j, t) in datos.arcos:
        if i in datos.N_C and j in datos.N_C:
            for r in datos.rutas:
                m.addConstr(
                    W[i, t] + datos.st[(i, t)] + datos.tt[(i, j)] <= W[j, t] + datos.M * (1 - X[r, i, j, t]),
                    name=f"BigM_{i}_{j}_{t}_{r}",
                )

    # (6) Ventanas de tiempo
    for (i, t) in datos.O:
        if i in datos.N_TW:
            a_i, b_i = datos.ventanas[i]
            m.addConstr(W[i, t] >= a_i, name=f"TW_Min_{i}_{t}")
            m.addConstr(W[i, t] <= b_i, name=f"TW_Max_{i}_{t}")

    # (7) Salida del depósito -> primer cliente (solo j cliente)
    for (orig, j, t) in datos.arcos:
        if orig == datos.depot_out and j in datos.N_C:
            for r in datos.rutas:
                m.addConstr(
                    dW[r] + datos.tt[(datos.depot_out, j)] <= W[j, t] + datos.M * (1 - X[r, datos.depot_out, j, t]),
                    name=f"SalidaDepotTiempo_{j}_{t}_{r}",
                )

    # (8) Último cliente -> retorno al depósito (solo i cliente)
    for (i, dest, t) in datos.arcos:
        if dest == datos.depot_in and i in datos.N_C:
            for r in datos.rutas:
                m.addConstr(
                    W[i, t] + datos.st[(i, t)] + datos.tt[(i, datos.depot_in)] <= rW[r, t] + datos.M * (1 - X[r, i, datos.depot_in, t]),
                    name=f"RetornoDepotTiempo_{i}_{t}_{r}",
                )

    # (9) Horario mínimo de apertura del depósito
    for r in datos.rutas:
        m.addConstr(dW[r] >= datos.aW, name=f"AperturaDepot_{r}")

    # (10) Horario máximo de cierre del depósito
    for t in datos.dias:
        for r in datos.rutas:
            m.addConstr(rW[r, t] <= datos.bW, name=f"CierreDepot_{r}_{t}")

    # (11) Capacidad por ruta y día
    constrs_capacidad = {}
    for r in datos.rutas:
        for t in datos.dias:
            activos_t = datos.pedidos_dias.get(t, [])
            constrs_capacidad[r, t] = m.addConstr(
                gp.quicksum(datos.q[(i, t)] * Z[r, i] for i in activos_t) <= datos.Q,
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

    return m


def construir_modelo_cplex(
        datos: DatosModelo,
        params=None
    ) -> CModel:
    m = CModel(name=datos.instancia.get("nombre", "conVRP_SLA"))
    

    # -------------------------------------------------------------
    # 1.2 Variables de decisión
    # -------------------------------------------------------------
    # X^r_{ijt} in {0, 1}
    X = {}
    for r in datos.rutas:
        for (i, j, t) in datos.arcos:
            X[r, i, j, t] = m.binary_var(name=f"X_{r}_{i}_{j}_{t}")

    # Z^r_i in {0, 1}
    Z = {}
    for r in datos.rutas:
        for i in datos.N_C:
            Z[r, i] = m.binary_var(name=f"Z_{r}_{i}")

    # W_{it} >= 0: hora de llegada al cliente i en día t
    W = {}
    for (i, t) in datos.O:
        W[i, t] = m .continuous_var(lb=0.0, ub=datos.bW, name=f"W_{i}_{t}")

    # dW^r >= 0: hora de salida de la ruta r desde el depósito
    dW = {}
    for r in datos.rutas:
        dW[r] = m.continuous_var(lb=datos.aW, ub=datos.bW, name=f"dW_{r}")

    # rW^r_t >= 0: hora de retorno de la ruta r al depósito en el día t
    rW = {}
    for r in datos.rutas:
        for t in datos.dias:
            rW[r, t] = m.continuous_var(lb=datos.aW, ub=datos.bW, name=f"rW_{r}_{t}")

    # -------------------------------------------------------------
    # 1.3 Función objetivo
    # -------------------------------------------------------------
    m.minimize(
        m.sum(datos.td[(i, j)] * X[r, i, j, t]
        for r in datos.rutas for (i, j, t) in datos.arcos)
    )

    # -------------------------------------------------------------
    # 1.4 Restricciones
    # -------------------------------------------------------------
    # (1) Asignación única cliente-ruta
    for i in datos.N_C:
        m.add_constraint(
            m.sum(Z[r, i] for r in datos.rutas) == 1,
            ctname=f"AsignacionRuta_{i}",
        )

    # (2) Flujo entrante
    for (j, t) in datos.O:
        for r in datos.rutas:
            m.add_constraint(
                m.sum(X[r, i, j, t] for i in datos.entrantes[j, t]) == Z[r, j],
                ctname=f"FlujoEntrante_{j}_{t}_{r}",
            )

    # (3) Flujo saliente
    for (i, t) in datos.O:
        for r in datos.rutas:
            m.add_constraint(
                m.sum(X[r, i, j, t] for j in datos.salientes[i, t]) == Z[r, i],
                ctname=f"FlujoSaliente_{i}_{t}_{r}",
            )

    # (4) Salida única del depósito por día y ruta (incluye arco vacío)
    for t in datos.dias:
        for r in datos.rutas:
            m.add_constraint(
                m.sum(X[r, datos.depot_out, j, t] for j in datos.salientes[datos.depot_out, t]) == 1,
                ctname=f"SalidaDepot_{r}_{t}",
            )

    # (5) Propagación de tiempos y Big-M entre clientes (subtour elimination)
    for (i, j, t) in datos.arcos:
        if i in datos.N_C and j in datos.N_C:
            for r in datos.rutas:
                m.add_constraint(
                    W[i, t] + datos.st[(i, t)] + datos.tt[(i, j)] <= W[j, t] + datos.M * (1 - X[r, i, j, t]),
                    ctname=f"BigM_{i}_{j}_{t}_{r}",
                )

    # (6) Ventanas de tiempo
    for (i, t) in datos.O:
        if i in datos.N_TW:
            a_i, b_i = datos.ventanas[i]
            m.add_constraint(W[i, t] >= a_i, ctname=f"TW_Min_{i}_{t}")
            m.add_constraint(W[i, t] <= b_i, ctname=f"TW_Max_{i}_{t}")

    # (7) Salida del depósito -> primer cliente (solo j cliente)
    for (orig, j, t) in datos.arcos:
        if orig == datos.depot_out and j in datos.N_C:
            for r in datos.rutas:
                m.add_constraint(
                    dW[r] + datos.tt[(datos.depot_out, j)] <= W[j, t] + datos.M * (1 - X[r, datos.depot_out, j, t]),
                    ctname=f"SalidaDepotTiempo_{j}_{t}_{r}",
                )

    # (8) Último cliente -> retorno al depósito (solo i cliente)
    for (i, dest, t) in datos.arcos:
        if dest == datos.depot_in and i in datos.N_C:
            for r in datos.rutas:
                m.add_constraint(
                    W[i, t] + datos.st[(i, t)] + datos.tt[(i, datos.depot_in)] <= rW[r, t] + datos.M * (1 - X[r, i, datos.depot_in, t]),
                    ctname=f"RetornoDepotTiempo_{i}_{t}_{r}",
                )

    # (9) Horario mínimo de apertura del depósito
    for r in datos.rutas:
        m.add_constraint(dW[r] >= datos.aW, ctname=f"AperturaDepot_{r}")

    # (10) Horario máximo de cierre del depósito
    for t in datos.dias:
        for r in datos.rutas:
            m.add_constraint(rW[r, t] <= datos.bW, ctname=f"CierreDepot_{r}_{t}")

    # (11) Capacidad por ruta y día
    constrs_capacidad = {}
    for r in datos.rutas:
        for t in datos.dias:
            activos_t = datos.pedidos_dias.get(t, [])
            # Para evitar error de Pylance
            capacidad = cast(
                LinearExpr,
                m.sum(datos.q[(i, t)] * Z[r, i] for i in activos_t),
            )
            constrs_capacidad[r, t] = m.add_constraint(
                capacidad <= datos.Q,
                ctname=f"Capacidad_{r}_{t}",
            )

    # -------------------------------------------------------------
    # 1.5 Parámetros de configuración
    # -------------------------------------------------------------
    # Configuración base exigida por pauta: 1 solo hilo y 10 minutos
    m.parameters.threads = 1
    m.parameters.timelimit = 600
    m.parameters.randomseed = SEED
    if params:
        if "Threads" in params:
            m.parameters.threads = params["Threads"]
        if "TimeLimit" in params:
            m.parameters.timelimit = params["TimeLimit"]

    return m


def construir_modelo(
        instancia: DatosModeloDict,
        optimizer: Optimizer,
        params=None
    ) -> gp.Model | CModel:
    if optimizer not in [Optimizer.GUROBI, Optimizer.CPLEX]:
        raise ValueError(f"Optimizador no soportado: {optimizer!r}")

    datos = DatosModelo(instancia)

    match optimizer:
        case Optimizer.GUROBI:
            return construir_modelo_gurobi(
                datos=datos,
                params=params,
            )
        case Optimizer.CPLEX:
            return construir_modelo_cplex(
                datos=datos,
                params=params,
            )
