import numpy as np
import pandas as pd
import pytest

from autoeda.atipicos import detectar_atipicos
from autoeda.carga import cargar
from autoeda.limpieza import limpiar, matriz_multivariada
from autoeda.modelos import Ajustes, MetodoAtipico
from autoeda.tipos import tipar_dataset


def _detectar(df, escribir_csv):
    ds = cargar(escribir_csv(df))[0][0]
    tipar_dataset(ds, Ajustes())
    limpiar(ds, Ajustes())
    matriz, _ = matriz_multivariada(ds)
    return ds, detectar_atipicos(ds, matriz)


def test_univariados_sin_imputar(escribir_csv):
    valores = list(np.linspace(10, 12, 99)) + [500.0]
    df = pd.DataFrame({"x": valores + [np.nan] * 10, "y": np.arange(110, dtype=float)})
    ds, r = _detectar(df, escribir_csv)
    n_z, pct_z = r.por_variable["x"][MetodoAtipico.ZSCORE]
    n_iqr, pct_iqr = r.por_variable["x"][MetodoAtipico.IQR]
    assert (n_z, n_iqr) == (1, 1)
    assert pct_z == pytest.approx(1.0)  # 1 de 100 valores presentes, no de 110 filas
    atipico = next(a for a in r.registros if "x" in a.variables)
    assert ds.datos_limpios.loc[atipico.indice_fila, "x"] == 500.0


def test_recupera_atipicos_sembrados(df_atipicos, escribir_csv):
    df, sembrados = df_atipicos
    _, r = _detectar(df, escribir_csv)
    detectados = {a.indice_fila for a in r.registros}
    recuperados = len(detectados & set(sembrados)) / len(sembrados)
    assert recuperados >= 0.9


def test_alta_confianza_requiere_isolation_forest(df_atipicos, escribir_csv):
    df, _ = df_atipicos
    _, r = _detectar(df, escribir_csv)
    assert any(a.alta_confianza for a in r.registros)
    for a in r.registros:
        assert a.alta_confianza == (
            MetodoAtipico.ISOLATION_FOREST in a.metodos and len(a.metodos) > 1
        )
    solo_univariados = [
        a for a in r.registros if a.metodos == {MetodoAtipico.ZSCORE, MetodoAtipico.IQR}
    ]
    assert all(not a.alta_confianza for a in solo_univariados)


def test_alta_confianza_primero(df_atipicos, escribir_csv):
    df, _ = df_atipicos
    _, r = _detectar(df, escribir_csv)
    marcas = [a.alta_confianza for a in r.registros]
    assert marcas == sorted(marcas, reverse=True)


def test_isolation_forest_omitido_con_una_numerica(escribir_csv):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(0, 1, 200), "c": rng.choice(["a", "b"], 200)})
    _, r = _detectar(df, escribir_csv)
    assert r.omitido_if_por and "2 variables numéricas" in r.omitido_if_por
    assert all(MetodoAtipico.ISOLATION_FOREST not in a.metodos for a in r.registros)


def test_isolation_forest_omitido_con_pocas_filas(escribir_csv):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(0, 1, 20), "y": rng.normal(0, 1, 20)})
    _, r = _detectar(df, escribir_csv)
    assert r.omitido_if_por and "30" in r.omitido_if_por


def test_determinista(df_atipicos, escribir_csv):
    df, _ = df_atipicos
    _, r1 = _detectar(df, escribir_csv)
    _, r2 = _detectar(df, escribir_csv)
    assert [(a.indice_fila, sorted(a.metodos), a.puntaje_if) for a in r1.registros] == [
        (a.indice_fila, sorted(a.metodos), a.puntaje_if) for a in r2.registros
    ]
