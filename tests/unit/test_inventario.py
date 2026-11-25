"""El inventario conserva los nombres, las cifras de calidad y el orden elegido."""

import csv
from io import StringIO

from autoeda.app.inventario import _csv, _fila, _seleccionar
from autoeda.modelos import TipoVariable, Variable


def test_busqueda_ignora_tildes_y_orden_estable_para_empates():
    campos = [
        Variable(n, TipoVariable.NUMERICA, TipoVariable.NUMERICA, n_faltantes=f)
        for n, f in [("Área_total", 2), ("Área_neta", 5), ("km", 3), ("Área_local", 5)]
    ]
    assert _seleccionar(campos, " area ", "Más faltantes") == [campos[1], campos[3], campos[0]]
    assert _seleccionar(campos, "area total", "Orden original") == [campos[0]]
    assert _seleccionar(campos, "", "Orden original") == campos


def test_exportacion_distingue_imputacion_ajustes_y_alcance_de_las_exclusiones():
    columna = Variable(
        '"área", neta',
        TipoVariable.CATEGORICA,
        TipoVariable.NUMERICA,
        n_faltantes=5,
        pct_faltantes=50,
        n_unicos=2,
    )
    excluida = Variable(
        "otra", TipoVariable.TEXTO, TipoVariable.TEXTO, excluida=True, motivo_exclusion="constante"
    )
    filas = csv.DictReader(StringIO(_csv([columna, excluida]).decode("utf-8-sig")))
    primera, segunda = filas
    assert primera["Variable"] == columna.nombre
    assert primera["Tipo detectado"] == "Categórica"
    assert primera["Tipo"] == "Numérica"
    assert int(primera["Celdas faltantes"]) == 5
    assert float(primera["% faltantes"]) == 50
    assert int(primera["Celdas rellenadas para análisis multivariado"]) == 0
    assert primera["Estado"] == "Uso parcial"
    assert segunda["Estado"] == "Excluida" and segunda["Detalle del estado"] == "constante"


def test_nombre_y_motivo_son_texto_literal_en_la_tabla_y_el_detalle():
    columna = Variable(
        "<img>", TipoVariable.TEXTO, TipoVariable.TEXTO, excluida=True, motivo_exclusion="a<b"
    )
    fila = _fila(columna, filas=0)
    assert "<img>" not in fila and "&lt;img&gt;" in fila
    assert "a<b" not in fila and "a&lt;b" in fila
    assert "Sin filas" in fila and "0 %" not in fila
