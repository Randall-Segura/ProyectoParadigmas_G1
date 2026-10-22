"""El análisis termina sin fallar en datasets "sucios"."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autoeda import analizar


def _rng():
    return np.random.default_rng(7)


def faltantes_masivos(tmp: Path) -> Path:
    rng = _rng()
    df = pd.DataFrame({c: rng.normal(0, 1, 200) for c in "abcd"})
    df = df.mask(rng.random(df.shape) < 0.7)
    ruta = tmp / "faltantes.csv"
    df.to_csv(ruta, index=False)
    return ruta


def tipos_mixtos(tmp: Path) -> Path:
    ruta = tmp / "mixtos.csv"
    filas = ["valor,nota"] + [f"{i},{'n/d' if i % 7 == 0 else i * 1.5}" for i in range(150)]
    ruta.write_text("\n".join(filas), encoding="utf-8")
    return ruta


def separador_raro(tmp: Path) -> Path:
    rng = _rng()
    ruta = tmp / "tuberias.csv"
    pd.DataFrame({"x": rng.normal(0, 1, 100), "y": rng.choice(list("ab"), 100)}).to_csv(
        ruta, sep="|", index=False
    )
    return ruta


def fechas_mixtas(tmp: Path) -> Path:
    ruta = tmp / "fechas.csv"
    formatos = ["2024-01-15", "15/02/2024", "2024/03/20", "sin fecha", "31-12-2023"]
    filas = ["fecha,monto"] + [f"{formatos[i % 5]},{i}" for i in range(100)]
    ruta.write_text("\n".join(filas), encoding="utf-8")
    return ruta


def una_columna(tmp: Path) -> Path:
    ruta = tmp / "una.csv"
    pd.DataFrame({"x": _rng().normal(0, 1, 100)}).to_csv(ruta, index=False)
    return ruta


def pocas_filas(tmp: Path) -> Path:
    ruta = tmp / "pocas.csv"
    pd.DataFrame({"x": [1.0, 2.5, 3.1], "y": ["a", "b", "a"]}).to_csv(ruta, index=False)
    return ruta


def columnas_constantes(tmp: Path) -> Path:
    ruta = tmp / "constantes.csv"
    rng = _rng()
    pd.DataFrame({"c1": 5, "c2": "igual", "x": rng.normal(0, 1, 100)}).to_csv(ruta, index=False)
    return ruta


def encabezados_duplicados(tmp: Path) -> Path:
    ruta = tmp / "duplicados.csv"
    rng = _rng()
    filas = ["a,a,,b"] + [f"{rng.normal()},{rng.normal()},{i},x" for i in range(80)]
    ruta.write_text("\n".join(filas), encoding="utf-8")
    return ruta


def varianza_cero(tmp: Path) -> Path:
    ruta = tmp / "varianza_cero.xlsx"
    rng = _rng()
    pd.DataFrame(
        {"cero": np.zeros(120), "uno": np.ones(120), "x": rng.normal(0, 1, 120), "g": "k"}
    ).to_excel(ruta, index=False)
    return ruta


def colinealidad_perfecta(tmp: Path) -> Path:
    ruta = tmp / "colineal.csv"
    x = _rng().normal(0, 1, 200)
    pd.DataFrame({"x": x, "doble": 2 * x, "negado": -x, "mas_uno": x + 1}).to_csv(ruta, index=False)
    return ruta


SUCIOS = [
    faltantes_masivos,
    tipos_mixtos,
    separador_raro,
    fechas_mixtas,
    una_columna,
    pocas_filas,
    columnas_constantes,
    encabezados_duplicados,
    varianza_cero,
    colinealidad_perfecta,
]


@pytest.mark.parametrize("crear", SUCIOS, ids=[f.__name__ for f in SUCIOS])
def test_analisis_no_falla(tmp_path, crear):
    resultado = analizar(crear(tmp_path))
    assert len(resultado.resultados) == 1
    r = resultado.resultados[0]
    errores_internos = [a for a in r.avisos if a.mensaje.startswith("No se pudo completar")]
    assert errores_internos == [], errores_internos
