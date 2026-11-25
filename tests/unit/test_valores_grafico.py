"""Tablas consultables antes y después de serializar una figura Plotly."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import pytest

from autoeda.app.valores_grafico import tabla_grafico
from autoeda.modelos import Figura


@pytest.fixture(params=[False, True], ids=["en-memoria", "json"])
def tabla(request):
    def convertir(id_figura, grafico, variable=None):
        if request.param:
            grafico = pio.from_json(grafico.to_json())
        return tabla_grafico(Figura(id_figura, "", "", grafico, variable))

    return convertir


def test_histograma_y_caja_representan_las_mismas_observaciones(tabla):
    valores = np.array([1, 2, 2, 45], dtype=np.int16)
    fig = go.Figure([go.Box(x=valores), go.Histogram(x=valores)])
    t = tabla("var-precio_USD", fig, "precio_USD")
    assert t.to_dict("list") == {"precio USD": [1, 2, 2, 45]}


def test_barras_horizontales_conservan_las_categorias(tabla):
    fig = go.Figure(go.Bar(y=["Norte", "Sur"], x=np.array([46, 12]), orientation="h"))
    t = tabla("var-Número_de_registros", fig, "Número_de_registros")
    assert t.to_dict("list") == {
        "Número de registros": ["Norte", "Sur"],
        "Número de registros (2)": [46, 12],
    }


def test_serie_temporal_conserva_los_huecos_y_excluye_el_ajuste(tabla):
    x = pd.date_range("2025-01-01", periods=3)
    y = np.array([1.2, np.nan, 42.1])
    fig = go.Figure([go.Scatter(x=x, y=y), go.Scatter(x=x[[0, 2]], y=y[[0, 2]])])
    fig.update_layout(xaxis_title="fecha", yaxis_title="precio (promedio)")
    t = tabla("tend-fecha-precio", fig)
    assert t["fecha"].tolist() == x.tolist()
    np.testing.assert_array_equal(t["precio (promedio)"], y)


def test_mapa_tiene_una_sola_fila_por_par(tabla):
    nombres = ["zona", "canal", "cliente"]
    z = np.array([[1, 0.48, np.nan], [0.48, 1, 0.11], [np.nan, 0.11, 1]], dtype=np.float32)
    fig = go.Figure(go.Heatmap(name="V de Cramér", x=nombres, y=nombres, z=z))
    t = tabla("cramer", fig)
    assert list(zip(t["Variable A"], t["Variable B"], strict=True)) == [
        ("zona", "canal"),
        ("zona", "cliente"),
        ("canal", "cliente"),
    ]
    np.testing.assert_allclose(t["V de Cramér"], [0.48, np.nan, 0.11])


def test_marcas_de_atipicos_no_duplican_valores(tabla):
    fig = go.Figure(
        [
            go.Box(x=np.array([5, 5, 2, 200, 200])),
            go.Scatter(x=[200, 200], y=["precio", "precio"], name="Solo IQR"),
        ]
    )
    t = tabla("atip-precio", fig, "precio")
    assert t.to_dict("list") == {
        "precio": [5, 5, 2, 200, 200],
        "Detección": ["Sin marcar", "Sin marcar", "Sin marcar", "Solo IQR", "Solo IQR"],
    }


def test_anomalias_incluyen_los_dos_grupos_y_su_puntaje(tabla):
    fig = go.Figure(
        [
            go.Scattergl(x=[2, 9], y=[4, 3], name="Normales", marker_color="green"),
            go.Scatter(
                x=[9],
                y=[300],
                name="Anómalos",
                marker={"color": np.array([0.76]), "colorscale": "Reds"},
            ),
        ]
    )
    fig.update_layout(xaxis_title="edad", yaxis_title="km")
    t = tabla("atip-if", fig)
    assert t["Detección"].tolist() == ["Normales", "Normales", "Anómalos"]
    np.testing.assert_allclose(t["Puntaje de anomalía"], [np.nan, np.nan, 0.76])
