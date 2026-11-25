"""La vista previa recorre el archivo original, incluidos los valores sin limpiar."""

import pandas as pd
import pytest

from autoeda.app.muestra import COLUMNAS_POR_BLOQUE, _posiciones, _tabla
from autoeda.modelos import Dataset, TipoVariable, Variable


def _dataset(datos, tipos=()):
    variables = [Variable(nombre, tipo, tipo) for nombre, tipo in tipos]
    return Dataset("original", [], datos, variables=variables)


def test_orden_original_es_posicional_y_no_depende_del_indice():
    ds = _dataset(pd.DataFrame({"clave": ["C", "a", "A"]}, index=[40, 2, 2]))
    assert _posiciones(ds, "", -1, False) == range(3)
    # La ordenación de texto conserva el orden original de los empates.
    assert _posiciones(ds, "", 0, False).tolist() == [1, 2, 0]
    html = _tabla(ds, range(1, 3), 0, -1, False)
    assert '<th scope="row">2</th><td>a</td>' in html
    assert '<th scope="row">3</th><td>A</td>' in html


@pytest.mark.parametrize(("consulta", "resultado"), [("[", [1]), ("dAtO", [2]), ("1,5", [0])])
def test_busca_literales_sin_confundir_nulos_con_texto(consulta, resultado):
    ds = _dataset(pd.DataFrame({"texto": [None, "a[b", "Sin dato"], "valor": [1.5, 2, 3]}))
    assert _posiciones(ds, consulta, -1, False).tolist() == resultado


def test_orden_numerico_e_interpretacion_de_decimales_conservan_los_valores_originales():
    datos = pd.DataFrame({"precio": ["9,50", "10,25", None, "9,50"]})
    ds = _dataset(datos, (("precio", TipoVariable.NUMERICA),))
    orden = _posiciones(ds, "", 0, True)
    assert orden.tolist() == [1, 0, 3, 2]
    html = _tabla(ds, orden, 0, 0, True)
    assert 'aria-sort="descending"' in html
    assert html.count(">9,50</td>") == 2
    assert ">10,25</td>" in html


def test_entero_grande_y_html_conservan_su_valor():
    datos = pd.DataFrame({"monto": [2**60 + 2, 2**60 + 1], "<a>": ["<script>\n&", "Sin dato"]})
    ds = _dataset(datos, (("monto", TipoVariable.NUMERICA),))
    orden = _posiciones(ds, "", 0, False)
    assert orden.tolist() == [1, 0]
    html = _tabla(ds, orden, 0, 0, False)
    assert str(2**60 + 1) in html and "&lt;script&gt;\n&amp;" in html
    assert "&lt;a&gt;" in html and "<script>" not in html
    assert 'class="ae-muestra-vacio"' not in html


def test_la_ultima_ventana_incluye_todas_las_columnas_restantes():
    ancho = COLUMNAS_POR_BLOQUE * 2 + 2
    ds = _dataset(pd.DataFrame({f"campo{n}": [n] for n in range(ancho)}))
    html = _tabla(ds, range(1), 2, -1, False)
    assert html.count('scope="col"') == 3
    assert f">campo{ancho - 1}</th>" in html
    assert ">campo0</th>" not in html
