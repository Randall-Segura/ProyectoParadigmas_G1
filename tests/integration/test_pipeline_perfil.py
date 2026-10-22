"""Escenarios de aceptación del perfil automático de un dataset."""

import hashlib

import numpy as np
import pandas as pd

from autoeda import analizar
from autoeda.modelos import CategoriaHallazgo, TipoVariable


def test_tipos_sin_intervencion(df_tipos_mixtos, tipos_esperados, escribir_csv):
    r = analizar(escribir_csv(df_tipos_mixtos)).resultados[0]
    assert {v.nombre: v.tipo_final.value for v in r.dataset.variables} == tipos_esperados


def test_numericas_con_estadisticas_y_figura(df_tipos_mixtos, escribir_csv):
    r = analizar(escribir_csv(df_tipos_mixtos)).resultados[0]
    for v in r.dataset.variables_activas(TipoVariable.NUMERICA):
        assert v.estadisticas is not None
        figura = r.figura(f"var-{v.nombre}")
        assert figura is not None and figura.titulo
        tipos_traza = {t.type for t in figura.figura.data}
        assert {"histogram", "box"} <= tipos_traza


def test_categoricas_con_moda_y_barras(df_tipos_mixtos, escribir_csv):
    r = analizar(escribir_csv(df_tipos_mixtos)).resultados[0]
    region = r.dataset.variable("region")
    assert region.estadisticas.n_categorias == 4
    figura = r.figura("var-region")
    assert figura.figura.data[0].type == "bar"
    assert figura.figura.layout.xaxis.title.text == "region"


def test_duplicados_y_faltantes_informados_archivo_intacto(df_correlacion, escribir_csv):
    df = pd.concat([df_correlacion, df_correlacion.head(50)], ignore_index=True)
    df.loc[100:300, "ventas"] = np.nan  # fuera de las filas duplicadas (0–49 y 500–549)
    ruta = escribir_csv(df)
    antes = hashlib.sha256(ruta.read_bytes()).hexdigest()

    r = analizar(ruta).resultados[0]

    assert hashlib.sha256(ruta.read_bytes()).hexdigest() == antes
    acciones = {t.accion for t in r.dataset.registro_limpieza}
    assert "eliminar_duplicados" in acciones
    textos = " ".join(h.texto for h in r.hallazgos if h.categoria is CategoriaHallazgo.CALIDAD)
    assert "duplicadas" in textos
    assert "ventas" in textos and "faltantes" in textos


def test_excel_varias_hojas_independientes(escribir_excel, df_correlacion, df_eta2):
    resultado = analizar(escribir_excel({"a": df_correlacion, "b": df_eta2}))
    assert [r.dataset.nombre for r in resultado.resultados] == ["datos.xlsx › a", "datos.xlsx › b"]
    assert all(r.hallazgos is not None for r in resultado.resultados)


def test_resumen_ejecutivo_ordenado(df_tipos_mixtos, escribir_csv):
    df = df_tipos_mixtos.copy()
    df.loc[:100, "edad"] = np.nan
    r = analizar(escribir_csv(df)).resultados[0]
    resumen = r.resumen_ejecutivo
    assert 1 <= len(resumen) <= 10
    relevancias = [h.relevancia for h in resumen]
    assert relevancias == sorted(relevancias, reverse=True)
