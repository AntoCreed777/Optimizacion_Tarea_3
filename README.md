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
