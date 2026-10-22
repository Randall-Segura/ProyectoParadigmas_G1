"""Tiempos de análisis. Ejecutar con ``uv run pytest -m slow``."""

import time

import numpy as np
import pandas as pd
import pytest

from autoeda import analizar


def _dataset(filas: int, columnas: int) -> pd.DataFrame:
    """~80% numéricas (con estructura de grupos y correlación), resto categóricas y una fecha."""
    rng = np.random.default_rng(0)
    n_cat = max(1, columnas // 6)
    n_num = columnas - n_cat - 1
    grupo = rng.choice(4, filas)
    datos = {}
    for i in range(n_num):
        centro = rng.normal(0, 3, 4)
        datos[f"num_{i}"] = centro[grupo] + rng.normal(0, 1, filas)
    for i in range(n_cat):
        datos[f"cat_{i}"] = rng.choice([f"c{j}" for j in range(5)], filas)
    datos["fecha"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(
        rng.integers(0, 1500, filas), unit="D"
    )
    return pd.DataFrame(datos)


@pytest.mark.slow
@pytest.mark.parametrize("filas,columnas,limite", [(10_000, 30, 10), (100_000, 50, 60)])
def test_tiempo_de_analisis(tmp_path, filas, columnas, limite):
    ruta = tmp_path / "grande.csv"
    _dataset(filas, columnas).to_csv(ruta, index=False)
    inicio = time.perf_counter()
    resultado = analizar(ruta)
    duracion = time.perf_counter() - inicio
    assert resultado.resultados[0].agrupamientos
    assert duracion < limite, f"{filas}×{columnas}: {duracion:.1f} s (límite {limite} s)"
