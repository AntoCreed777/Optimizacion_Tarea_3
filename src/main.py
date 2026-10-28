from pathlib import Path

from src.experiments import ejecutar_comparacion
from src.aux import guardar_resultados

if __name__ == "__main__":
    ruta_instancia = Path("instancias/instancia_1.json")
    resultados = ejecutar_comparacion([ruta_instancia])

    guardar_resultados(resultados)
