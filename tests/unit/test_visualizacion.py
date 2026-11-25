"""Los gráficos representan ausencias de datos sin alterar las mediciones."""

import numpy as np
import pandas as pd

from autoeda.modelos import Dataset, Fuerza, Relacion, ResultadoRelaciones, TipoRelacion
from autoeda.visualizacion import figura_cramer, figura_temporal, figura_tendencia


def _relacion(tipo, a, b, valor=0.5):
    return Relacion(tipo, a, b, "", valor, 0.01, 0.01, 40, Fuerza.MODERADA, True)


def test_periodo_sin_registros_tiene_conteo_cero_y_promedio_ausente():
    df = pd.DataFrame(
        {"fecha": pd.to_datetime(["2025-01-01", "2025-01-03"]), "medida": [10.0, 20.0]}
    )
    ds = Dataset("ejemplo", [], df, df)
    conteos = figura_temporal(ds, "fecha").figura.data[0]
    promedio, ajuste = figura_tendencia(
        ds, _relacion(TipoRelacion.TEMPORAL, "fecha", "medida")
    ).figura.data
    assert list(conteos.y) == [1, 0, 1]
    np.testing.assert_allclose(promedio.y, [10, np.nan, 20], equal_nan=True)
    assert promedio.connectgaps is False and promedio.fill is None
    np.testing.assert_allclose(ajuste.y, [10, 20])


def test_un_solo_periodo_muestra_el_promedio_sin_ajuste_lineal():
    df = pd.DataFrame(
        {"fecha": pd.to_datetime(["2025-01-01", "2025-01-01"]), "medida": [8.0, 12.0]}
    )
    figura = figura_tendencia(
        Dataset("ejemplo", [], df, df), _relacion(TipoRelacion.TEMPORAL, "fecha", "medida")
    ).figura
    assert len(figura.data) == 1 and "markers" in figura.data[0].mode
    assert list(figura.data[0].y) == [10]
    assert len(figura.layout.xaxis.tickvals) == 1


def test_area_del_promedio_conserva_el_dominio_de_los_datos():
    df = pd.DataFrame({"fecha": pd.date_range("2025-01-01", periods=3), "medida": [99, 100, 101]})
    figura = figura_tendencia(
        Dataset("ejemplo", [], df, df), _relacion(TipoRelacion.TEMPORAL, "fecha", "medida")
    ).figura
    inferior, superior = figura.layout.yaxis.range
    assert 98 < inferior < 99 and 101 < superior < 102
    assert figura.data[0].fillgradient.start == inferior
    np.testing.assert_array_equal(figura.data[0].y, df["medida"])


def test_matriz_cramer_distingue_cero_de_par_sin_calcular():
    resultado = ResultadoRelaciones(
        relaciones=[
            _relacion(TipoRelacion.CAT_CAT, "a", "b", valor=0),
            _relacion(TipoRelacion.CAT_CAT, "a", "c"),
        ]
    )
    matriz = figura_cramer(resultado).figura.data[0].z
    assert matriz[0, 1] == matriz[1, 0] == 0
    assert np.isnan(matriz[1, 2]) and np.isnan(matriz[2, 1])
