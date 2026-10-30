from dataclasses import dataclass
from typing import TypedDict

Node = int
Day = int

class DatosModeloDict(TypedDict):
    nombre: str
    descripcion: str
    n_clientes: int
    dias: list[int]
    rutas: list[int]
    aW: float
    bW: float
    Q: float
    M: float
    N_TW: list[int]
    ventanas: dict[str, tuple[float, float]]
    pedidos_dias: dict[str, list[int]]
    q: dict[str, float]
    st: dict[str, float]
    coords: dict[str, tuple[int, int]]
    td: dict[str, float]
    tt: dict[str, float]


@dataclass
class DatosModelo:
    instancia: DatosModeloDict
    dias: list[int]
    rutas: list[int]
    n_clientes: int
    N_C: list[int]
    depot_out: int
    depot_in: int
    N_TW: list[int]
    pedidos_dias: dict[Day, list[Node]]
    O: list[tuple[Node, Day]]
    arcos: list[tuple[Node, Node, Day]]
    entrantes: dict[tuple[Node, Day], list[Node]]
    salientes: dict[tuple[Node, Day], list[Node]]
    td: dict[tuple[Node, Node], float]
    tt: dict[tuple[Node, Node], float]
    st: dict[tuple[Node, Day], float]
    q: dict[tuple[Node, Day], float]
    ventanas: dict[int, tuple[float, float]]
    aW: float
    bW: float
    Q: float
    M: float

    def __init__(self, datos: DatosModeloDict):
        self.instancia = datos
        self.dias = datos["dias"]
        self.rutas = datos["rutas"]
        self.n_clientes = datos["n_clientes"]
        self.N_C = list(range(1, self.n_clientes + 1))
        self.depot_out = 0
        self.depot_in = self.n_clientes + 1
        self.N_TW = datos["N_TW"]
        self.pedidos_dias = {
            int(k): v
            for k, v in datos["pedidos_dias"].items()
        }
        self.O = [
            (i, d)
            for d in self.dias
            for i in self.pedidos_dias.get(d, [])
        ]

        self.arcos = []
        for d in self.dias:
            activos = self.pedidos_dias.get(d, [])

            for j in activos:
                self.arcos.append((self.depot_out, j, d))

            for i in activos:
                for j in activos:
                    if i != j:
                        self.arcos.append((i, j, d))

            for i in activos:
                self.arcos.append((i, self.depot_in, d))

            self.arcos.append((self.depot_out, self.depot_in, d))

        self.salientes = {}
        self.entrantes = {}
        for (i, j, d) in self.arcos:
            self.salientes.setdefault((i, d), []).append(j)
            self.entrantes.setdefault((j, d), []).append(i)

        self.td = {
            (int(origen), int(destino)): v
            for k, v in datos["td"].items()
            for origen, destino in [k.split(",", maxsplit=1)]
        }
        self.td[(self.depot_out, self.depot_in)] = 0.0

        self.tt = {
            (int(origen), int(destino)): v
            for k, v in datos["tt"].items()
            for origen, destino in [k.split(",", maxsplit=1)]
        }
        self.tt[(self.depot_out, self.depot_in)] = 0.0

        self.st = {
            (int(cliente), int(dia)): v
            for k, v in datos["st"].items()
            for cliente, dia in [k.split(",", maxsplit=1)]
        }
        self.q = {
            (int(cliente), int(dia)): v
            for k, v in datos["q"].items()
            for cliente, dia in [k.split(",", maxsplit=1)]
        }

        self.ventanas = {
            int(k): v
            for k, v in datos["ventanas"].items()
        }

        self.aW = datos["aW"]
        self.bW = datos["bW"]
        self.Q = datos["Q"]
        self.M = datos["M"]
