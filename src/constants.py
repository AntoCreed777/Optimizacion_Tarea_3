from enum import Enum, auto
from pathlib import Path

DIR_BASE = Path(__file__).parent.parent
DIR_INSTANCIAS = DIR_BASE / "instancias"
DIR_RESULTADOS = DIR_BASE / "resultados"
DIR_LOGS = DIR_BASE / "logs"

SEED = 0


class Optimizer(Enum):
    GUROBI = auto()
    CPLEX = auto()

    def __str__(self) -> str:
        return self.name
