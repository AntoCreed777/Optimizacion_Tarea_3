from typing import cast

import gurobipy as gp
from docplex.mp.linear import LinearExpr
from docplex.mp.model import Model as CModel
from gurobipy import GRB

from .constants import SEED, Optimizer


def construir_modelo_gurobi(
        instancia: dict,
        D: list,
        R: list,
        n_clientes: int,
        N_C: list,
        depot_out: int,
        depot_in: int,
        N_TW: list,
        O: list,
        arcos: list,
        entrantes: dict,
        salientes: dict,
        td: dict,
        tt: dict,
        st: dict,
        q: dict,
        ventanas: dict,
        pedidos_dias: dict,
        aW: float,
        bW: float,
        Q: float,
        M: float,
        params=None
    ) -> gp.Model:
    """
    Construye y configura el modelo de optimización conVRP-SLA a partir de los datos.

    Parámetros:
    -----------
    instancia: dict con los datos de la instancia (leído de JSON)
    params: dict opcional con parámetros para Gurobi (ej. Cuts, Presolve, MIPFocus, etc.)

    Retorna:
    --------
    model: instancia de gp.Model configurada y lista para optimizar
    variables: diccionario con las variables de decisión (X, Z, W, dW, rW)
    restricciones: diccionario con referencias a grupos de restricciones clave (capacidad)
    """

    m = gp.Model(instancia.get("nombre", "conVRP_SLA"))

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

    return m


def construir_modelo_cplex(
        instancia: dict,
        D: list,
        R: list,
        n_clientes: int,
        N_C: list,
        depot_out: int,
        depot_in: int,
        N_TW: list,
        O: list,
        arcos: list,
        entrantes: dict,
        salientes: dict,
        td: dict,
        tt: dict,
        st: dict,
        q: dict,
        ventanas: dict,
        pedidos_dias: dict,
        aW: float,
        bW: float,
        Q: float,
        M: float,
        params=None
    ) -> CModel:
    m = CModel(name=instancia.get("nombre", "conVRP_SLA"))
    

    # -------------------------------------------------------------
    # 1.2 Variables de decisión
    # -------------------------------------------------------------
    # X^r_{ijt} in {0, 1}
    X = {}
    for r in R:
        for (i, j, t) in arcos:
            X[r, i, j, t] = m.binary_var(name=f"X_{r}_{i}_{j}_{t}")

    # Z^r_i in {0, 1}
    Z = {}
    for r in R:
        for i in N_C:
            Z[r, i] = m.binary_var(name=f"Z_{r}_{i}")

    # W_{it} >= 0: hora de llegada al cliente i en día t
    W = {}
    for (i, t) in O:
        W[i, t] = m .continuous_var(lb=0.0, ub=bW, name=f"W_{i}_{t}")

    # dW^r >= 0: hora de salida de la ruta r desde el depósito
    dW = {}
    for r in R:
        dW[r] = m.continuous_var(lb=aW, ub=bW, name=f"dW_{r}")

    # rW^r_t >= 0: hora de retorno de la ruta r al depósito en el día t
    rW = {}
    for r in R:
        for t in D:
            rW[r, t] = m.continuous_var(lb=aW, ub=bW, name=f"rW_{r}_{t}")

    # -------------------------------------------------------------
    # 1.3 Función objetivo
    # -------------------------------------------------------------
    m.minimize(
        m.sum(td[(i, j)] * X[r, i, j, t]
        for r in R for (i, j, t) in arcos)
    )

    # -------------------------------------------------------------
    # 1.4 Restricciones
    # -------------------------------------------------------------
    # (1) Asignación única cliente-ruta
    for i in N_C:
        m.add_constraint(
            m.sum(Z[r, i] for r in R) == 1,
            ctname=f"AsignacionRuta_{i}",
        )

    # (2) Flujo entrante
    for (j, t) in O:
        for r in R:
            m.add_constraint(
                m.sum(X[r, i, j, t] for i in entrantes[j, t]) == Z[r, j],
                ctname=f"FlujoEntrante_{j}_{t}_{r}",
            )

    # (3) Flujo saliente
    for (i, t) in O:
        for r in R:
            m.add_constraint(
                m.sum(X[r, i, j, t] for j in salientes[i, t]) == Z[r, i],
                ctname=f"FlujoSaliente_{i}_{t}_{r}",
            )

    # (4) Salida única del depósito por día y ruta (incluye arco vacío)
    for t in D:
        for r in R:
            m.add_constraint(
                m.sum(X[r, depot_out, j, t] for j in salientes[depot_out, t]) == 1,
                ctname=f"SalidaDepot_{r}_{t}",
            )

    # (5) Propagación de tiempos y Big-M entre clientes (subtour elimination)
    for (i, j, t) in arcos:
        if i in N_C and j in N_C:
            for r in R:
                m.add_constraint(
                    W[i, t] + st[(i, t)] + tt[(i, j)] <= W[j, t] + M * (1 - X[r, i, j, t]),
                    ctname=f"BigM_{i}_{j}_{t}_{r}",
                )

    # (6) Ventanas de tiempo
    for (i, t) in O:
        if i in N_TW:
            a_i, b_i = ventanas[i]
            m.add_constraint(W[i, t] >= a_i, ctname=f"TW_Min_{i}_{t}")
            m.add_constraint(W[i, t] <= b_i, ctname=f"TW_Max_{i}_{t}")

    # (7) Salida del depósito -> primer cliente (solo j cliente)
    for (orig, j, t) in arcos:
        if orig == depot_out and j in N_C:
            for r in R:
                m.add_constraint(
                    dW[r] + tt[(depot_out, j)] <= W[j, t] + M * (1 - X[r, depot_out, j, t]),
                    ctname=f"SalidaDepotTiempo_{j}_{t}_{r}",
                )

    # (8) Último cliente -> retorno al depósito (solo i cliente)
    for (i, dest, t) in arcos:
        if dest == depot_in and i in N_C:
            for r in R:
                m.add_constraint(
                    W[i, t] + st[(i, t)] + tt[(i, depot_in)] <= rW[r, t] + M * (1 - X[r, i, depot_in, t]),
                    ctname=f"RetornoDepotTiempo_{i}_{t}_{r}",
                )

    # (9) Horario mínimo de apertura del depósito
    for r in R:
        m.add_constraint(dW[r] >= aW, ctname=f"AperturaDepot_{r}")

    # (10) Horario máximo de cierre del depósito
    for t in D:
        for r in R:
            m.add_constraint(rW[r, t] <= bW, ctname=f"CierreDepot_{r}_{t}")

    # (11) Capacidad por ruta y día
    constrs_capacidad = {}
    for r in R:
        for t in D:
            activos_t = pedidos_dias.get(t, [])
            # Para evitar error de Pylance
            capacidad = cast(
                LinearExpr,
                m.sum(q[(i, t)] * Z[r, i] for i in activos_t),
            )
            constrs_capacidad[r, t] = m.add_constraint(
                capacidad <= Q,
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
        instancia: dict,
        optimizer: Optimizer,
        params=None
    ) -> gp.Model | CModel:
    if optimizer not in [Optimizer.GUROBI, Optimizer.CPLEX]:
        raise ValueError(f"Optimizador no soportado: {optimizer!r}")

    # -----------------------------------------------------------------
    # Preparacion de datos comunes a ambos optimizadores
    # -----------------------------------------------------------------

    D = instancia["dias"]                           # Días: [1, 2, 3]
    R = instancia["rutas"]                          # Rutas / Conductores: [1, 2, 3]
    n_clientes = instancia["n_clientes"]            # 15
    N_C = list(range(1, n_clientes + 1))        # Clientes: 1..15
    depot_out = 0                               # Nodo ficticio de salida del depósito
    depot_in = n_clientes + 1                   # Nodo ficticio de retorno al depósito (16)
    N_TW = instancia["N_TW"]                   # Clientes con ventana estricta


    # Pedidos activos (i, t)
    pedidos_dias = {int(k): v for k, v in instancia["pedidos_dias"].items()}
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
    td = {tuple(map(int, k.split(','))): v for k, v in instancia["td"].items()}
    tt = {tuple(map(int, k.split(','))): v for k, v in instancia["tt"].items()}
    st = {tuple(map(int, k.split(','))): v for k, v in instancia["st"].items()}
    q = {tuple(map(int, k.split(','))): v for k, v in instancia["q"].items()}
    ventanas = {int(k): v for k, v in instancia["ventanas"].items()}

    # td y tt del arco (0, n+1) son 0
    td[(depot_out, depot_in)] = 0.0
    tt[(depot_out, depot_in)] = 0.0

    aW = float(instancia["aW"])
    bW = float(instancia["bW"])
    Q = float(instancia["Q"])
    M = float(instancia["M"])

    match optimizer:
        case Optimizer.GUROBI:
            return construir_modelo_gurobi(
                instancia=instancia,
                D=D,
                R=R,
                n_clientes=n_clientes,
                N_C=N_C,
                depot_out=depot_out,
                depot_in=depot_in,
                N_TW=N_TW,
                O=O,
                arcos=arcos,
                entrantes=entrantes,
                salientes=salientes,
                td=td,
                tt=tt,
                st=st,
                q=q,
                ventanas=ventanas,
                pedidos_dias=pedidos_dias,
                aW=aW,
                bW=bW,
                Q=Q,
                M=M,
                params=params
            )
        case Optimizer.CPLEX:
            return construir_modelo_cplex(
                instancia=instancia,
                D=D,
                R=R,
                n_clientes=n_clientes,
                N_C=N_C,
                depot_out=depot_out,
                depot_in=depot_in,
                N_TW=N_TW,
                O=O,
                arcos=arcos,
                entrantes=entrantes,
                salientes=salientes,
                td=td,
                tt=tt,
                st=st,
                q=q,
                ventanas=ventanas,
                pedidos_dias=pedidos_dias,
                aW=aW,
                bW=bW,
                Q=Q,
                M=M,
                params=params
            )
