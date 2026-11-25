"""El intervalo del visor debe gobernar los datos que se dibujan y el valor destacado."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from autoeda.app import graficos
from autoeda.app.lectura_grafico import lectura_grafico
from autoeda.app.valores_grafico import tabla_grafico
from autoeda.descriptivo import describir
from autoeda.modelos import (
    Dataset,
    Fuerza,
    Relacion,
    ResultadoDataset,
    ResultadoRelaciones,
    TipoRelacion,
    TipoVariable,
    Variable,
)
from autoeda.visualizacion import figura_temporal, figura_tendencia


def _resultado(fechas, importes):
    tabla = pd.DataFrame({"fecha": pd.to_datetime(fechas, format="mixed"), "importe": importes})
    ds = Dataset("ventas", [], tabla.copy(), tabla)
    ds.variables = [
        Variable(c, tipo, tipo, n_faltantes=int(tabla[c].isna().sum()))
        for c, tipo in (("fecha", TipoVariable.TEMPORAL), ("importe", TipoVariable.NUMERICA))
    ]
    describir(ds)
    par = Relacion(
        TipoRelacion.TEMPORAL,
        "fecha",
        "importe",
        "spearman_tiempo",
        0.9,
        0.001,
        0.001,
        len(tabla.dropna()),
        Fuerza.FUERTE,
        True,
    )
    return ResultadoDataset(ds, relaciones=ResultadoRelaciones(relaciones=[par]))


@pytest.fixture
def ventas():
    return _resultado(
        [
            "2023-05-01",
            "2025-04-28 23:59",
            "2025-04-29 00:00",
            "2025-04-29 11:00",
            "2025-04-29 12:00",
            "2025-05-01",
            "2025-05-05 18:00",
            None,
        ],
        [5, 15, 10, 20, 30, np.nan, 100, 9999],
    )


@pytest.mark.parametrize("tendencia", [False, True], ids=["conteos", "promedios"])
def test_siete_dias_filtra_las_filas_antes_de_agrupar_y_todo_restaura(
    monkeypatch, ventas, tendencia
):
    ds = ventas.dataset
    figura = (
        figura_tendencia(ds, ventas.relaciones.relaciones[0])
        if tendencia
        else figura_temporal(ds, "fecha")
    )
    lectura = lectura_grafico(ventas, figura)
    valores_origen = tabla_grafico(figura).copy()
    datos_origen = ds.datos_limpios.copy()
    selector = Mock(side_effect=["7 días", "Todo"])
    monkeypatch.setattr(graficos.st, "segmented_control", selector)

    recorte, indicador = graficos._ventana_temporal(ventas, figura, lectura, "visor")
    tabla = tabla_grafico(recorte)
    assert tabla["fecha"].tolist() == pd.date_range("2025-04-29", "2025-05-05").tolist()
    assert indicador.detalle == "29 abr 2025 – 5 may 2025"
    if tendencia:
        np.testing.assert_allclose(
            tabla.iloc[:, 1], [20, np.nan, np.nan, np.nan, np.nan, np.nan, 100]
        )
        # Tres de los cuatro importes son del primer día. Promediar los dos días daría 60.
        assert (indicador.etiqueta, indicador.valor) == ("Promedio de importe", "40")
    else:
        assert tabla.iloc[:, 1].tolist() == [3, 0, 1, 0, 0, 0, 1]
        assert (indicador.etiqueta, indicador.valor) == ("Registros con fecha", "5")

    restaurada, completo = graficos._ventana_temporal(ventas, figura, lectura, "visor")
    pd.testing.assert_frame_equal(tabla_grafico(restaurada), valores_origen)
    pd.testing.assert_frame_equal(tabla_grafico(figura), valores_origen)
    pd.testing.assert_frame_equal(ds.datos_limpios, datos_origen)
    assert completo.detalle == "1 may 2023 – 5 may 2025"
    assert completo.valor == ("30" if tendencia else "7")
    assert selector.call_args.args[1] == ["7 días", "1 mes", "6 meses", "1 año", "Todo"]


@pytest.mark.parametrize(
    ("rango", "inicio"),
    [("1 mes", "2024-03-01"), ("6 meses", "2023-10-01"), ("1 año", "2023-04-01")],
)
def test_periodos_de_calendario_respetan_fin_de_mes_y_bisiesto(monkeypatch, rango, inicio):
    corte = pd.Timestamp(inicio)
    r = _resultado(
        [corte - pd.Timedelta(minutes=1), corte, pd.Timestamp("2024-03-31 22:30")],
        [5, 10, 15],
    )
    figura = figura_temporal(r.dataset, "fecha")
    monkeypatch.setattr(graficos.st, "segmented_control", Mock(return_value=rango))
    recorte, lectura = graficos._ventana_temporal(r, figura, lectura_grafico(r, figura), "visor")
    assert lectura.valor == "2"
    assert tabla_grafico(recorte).iloc[:, 1].sum() == 2


def test_rango_corto_no_necesita_selector(monkeypatch):
    r = _resultado(["2025-01-01", "2025-01-02", "2025-01-07"], [0, 10, 20])
    figura = figura_temporal(r.dataset, "fecha")
    selector = Mock()
    monkeypatch.setattr(graficos.st, "segmented_control", selector)
    completa, lectura = graficos._ventana_temporal(r, figura, lectura_grafico(r, figura), "corto")
    selector.assert_not_called()
    pd.testing.assert_frame_equal(tabla_grafico(completa), tabla_grafico(figura))
    assert (lectura.valor, lectura.detalle) == ("3", "1 ene 2025 – 7 ene 2025")
