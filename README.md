# autoeda — Análisis exploratorio automatizado

Aplicación que recibe uno o varios archivos CSV o Excel y genera automáticamente un análisis
exploratorio: tipos de variables, calidad de datos, estadísticas, relaciones entre variables,
valores atípicos, agrupamientos, gráficos y hallazgos en español. Incluye un dashboard local y
exporta el reporte en HTML o PDF.

## Requisitos

- [uv](https://docs.astral.sh/uv/) (instala Python 3.12 y las dependencias)

Si no tiene uv, cualquier Python sirve para instalarlo:

```bash
python -m pip install --user uv
```

Si después el comando `uv` no se reconoce (su carpeta no está en el PATH), use `python -m uv`
en lugar de `uv` en todos los comandos de abajo.

## Instalación

```bash
uv sync
uv run python scripts/generar_ejemplos.py
```

Para exportar a PDF (opcional):

```bash
uv sync --extra pdf
uv run playwright install chromium
```

Si Windows bloquea `playwright.exe` ("Una directiva de Control de aplicaciones bloqueó este
archivo"), use `uv run python -m playwright install chromium`.

## Uso

Dashboard en `http://localhost:8501`:

```bash
uv run autoeda dashboard
```

Se abre el navegador automáticamente (`--sin-navegador` para evitarlo, `--puerto N` para otro
puerto). En la pantalla de inicio se suben uno o varios CSV/Excel, o se abre uno de los
ejemplos incluidos.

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
