# Optimización

Crear un entorno virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

El proyecto utiliza **Gurobi** y **CPLEX**.

Si no desea utilizar la versión Community de CPLEX, configure una instalación personalizada con:

```bash
docplex config --upgrade "/opt/ibm/ILOG/CPLEX_Studio222"
```

Ejecutar los experimentos:

```bash
python3 -m src.main
```

Medir el tiempo de resolución repitiendo el experimento N veces (por defecto el modelo entero; con `--relajacion`, su relajación lineal):

```bash
python3 -m src.benchmark --solver {gurobi,cplex} --instancia instancia_1 -n 10 [--relajacion]
```

Esto genera `resultados/<instancia>_<solver>[_lp]_<N>.csv` con las columnas `N`, `media_s`, `p25_s`, `p50_s`, `p75_s` y `desv_est_s` (desviación estándar muestral). Cada subscript _s denota tiempo en segundos.
