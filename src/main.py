from src.experiments import ejecutar_comparacion
from src.aux import guardar_resultados
from src.constants import DIR_INSTANCIAS

if __name__ == "__main__":
    rutas_instancias = list(DIR_INSTANCIAS.glob("*.json"))

    for ruta in rutas_instancias:
        print(f"Instancia: {ruta.name}")
        resultados = ejecutar_comparacion(ruta)

        guardar_resultados(resultados, f"resultados_{ruta.stem}.json")
