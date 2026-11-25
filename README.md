# autoeda — Análisis exploratorio automatizado

Aplicación que recibe uno o varios archivos CSV o Excel y genera automáticamente un análisis
exploratorio: tipos de variables, calidad de datos, estadísticas, relaciones entre variables,
valores atípicos, agrupamientos, gráficos y hallazgos en español. Incluye un dashboard local y
exporta el reporte en HTML o PDF.

## Requisitos

- [uv](https://docs.astral.sh/uv/) (instala Python 3.12 y las dependencias)

## Instalación

```bash
uv sync
uv run python scripts/generar_ejemplos.py
```

El PDF es opcional. Sin instalar nada más, abra el reporte HTML en el navegador y use
Imprimir → Guardar como PDF. Para que `--pdf` lo genere directamente:

```bash
uv sync --extra pdf
uv run playwright install chromium
```

## Uso

Dashboard en `http://localhost:8501`:

```bash
uv run autoeda dashboard
```

En la pantalla de inicio se suben uno o varios CSV/Excel, o se abre uno de los ejemplos.

Línea de comandos:

```bash
uv run autoeda analizar datos/ejemplos/clientes.csv -o salida/clientes.html
```

Opciones de `analizar`: `-o/--salida`, `--pdf`, `--excluir COL ...`, `--tipo COL=TIPO ...`,
`--k N`, `--apilar`, `--silencioso`.

Desde Python:

```python
from autoeda import analizar, exportar_html

resultado = analizar(["datos/ejemplos/clientes.csv"])
exportar_html(resultado, "salida/reporte.html")
```

## Pruebas

```bash
uv run pytest
uv run pytest -m slow
```
