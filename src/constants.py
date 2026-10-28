from enum import Enum, auto
from pathlib import Path

DIR_BASE = Path(__file__).parent.parent
DIR_INSTANCIAS = DIR_BASE / "instancias"
DIR_RESULTADOS = DIR_BASE / "resultados"

SEED = 0
TUNE_TIME_LIMIT = 1800                    # segundos totales de tuning


class Optimizer(Enum):
    GUROBI = auto()
    CPLEX = auto()

    def __str__(self) -> str:
        return self.name
