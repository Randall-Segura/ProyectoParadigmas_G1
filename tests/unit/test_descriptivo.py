import pandas as pd
import pytest

from autoeda.carga import cargar
from autoeda.descriptivo import describir
from autoeda.limpieza import limpiar
from autoeda.modelos import (
    Ajustes,
    EstadisticasCategoricas,
    EstadisticasNumericas,
    EstadisticasTemporales,
)
from autoeda.tipos import tipar_dataset


@pytest.fixture
def dataset(df_tipos_mixtos, escribir_csv):
    ds = cargar(escribir_csv(df_tipos_mixtos))[0][0]
    tipar_dataset(ds, Ajustes())
    limpiar(ds, Ajustes())
    describir(ds)
    return ds


def test_estadisticas_numericas(dataset, df_tipos_mixtos):
    e = dataset.variable("edad").estadisticas
    serie = df_tipos_mixtos["edad"]
    assert isinstance(e, EstadisticasNumericas)
    assert e.conteo == serie.count()
    assert e.media == pytest.approx(serie.mean())
    assert e.mediana == pytest.approx(serie.median())
    assert e.desviacion == pytest.approx(serie.std())
    assert (e.minimo, e.maximo) == (serie.min(), serie.max())
    assert e.q1 == pytest.approx(serie.quantile(0.25))
    assert e.q3 == pytest.approx(serie.quantile(0.75))
    assert e.asimetria == pytest.approx(serie.skew())
    assert e.curtosis == pytest.approx(serie.kurt())


def test_estadisticas_categoricas(dataset, df_tipos_mixtos):
    e = dataset.variable("region").estadisticas
    conteos = df_tipos_mixtos["region"].value_counts()
    assert isinstance(e, EstadisticasCategoricas)
    assert e.n_categorias == 4
    assert e.moda == conteos.index[0]
    categoria, conteo, pct = e.frecuencias[0]
    assert (categoria, conteo) == (conteos.index[0], conteos.iloc[0])
    assert pct == pytest.approx(conteos.iloc[0] / len(df_tipos_mixtos) * 100)


def test_estadisticas_logicas(dataset):
    e = dataset.variable("activo").estadisticas
    assert isinstance(e, EstadisticasCategoricas)
    assert {c for c, _, _ in e.frecuencias} == {"Sí", "No"}


def test_estadisticas_temporales(dataset):
    e = dataset.variable("fecha_alta").estadisticas
    assert isinstance(e, EstadisticasTemporales)
    assert e.fecha_min == pd.Timestamp("2024-01-01")
    assert e.fecha_max == pd.Timestamp("2024-07-18")
    assert e.frecuencia_aprox == "diaria"


@pytest.mark.parametrize(
    "fechas,esperado",
    [
        (pd.date_range("2024-01-01", periods=30, freq="W"), "semanal"),
        (pd.date_range("2024-01-01", periods=30, freq="MS"), "mensual"),
        (pd.date_range("2000-01-01", periods=20, freq="YS"), "anual"),
    ],
)
def test_frecuencia_aproximada(escribir_csv, fechas, esperado):
    ds = cargar(
        escribir_csv(pd.DataFrame({"f": fechas.strftime("%Y-%m-%d"), "x": range(len(fechas))}))
    )[0][0]
    tipar_dataset(ds, Ajustes())
    limpiar(ds, Ajustes())
    describir(ds)
    assert ds.variable("f").estadisticas.frecuencia_aprox == esperado


def test_sin_estadisticas_para_identificador_y_texto(dataset):
    assert dataset.variable("id_cliente").estadisticas is None
    assert dataset.variable("comentario").estadisticas is None
