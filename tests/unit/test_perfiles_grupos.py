"""Perfiles de grupo y su redacción: solo se afirman diferencias notables y confiables."""

import numpy as np
import pytest

from autoeda import config
from autoeda.agrupamiento import agrupar
from autoeda.carga import cargar
from autoeda.hallazgos import hallazgos_grupos, lineas_perfil
from autoeda.limpieza import limpiar, matriz_multivariada
from autoeda.modelos import Ajustes, Grupo, MetodoGrupo, ResultadoAgrupamiento
from autoeda.tipos import tipar_dataset


def _grupos_principales(df, escribir_csv):
    ds = cargar(escribir_csv(df))[0][0]
    tipar_dataset(ds, Ajustes())
    limpiar(ds, Ajustes())
    matriz, _ = matriz_multivariada(ds)
    resultados, _ = agrupar(ds, matriz)
    principal = next(r for r in resultados if r.principal)
    return [g for g in principal.grupos if g.id != -1]


def _resultado(silhouette, grupos):
    return ResultadoAgrupamiento(
        metodo=MetodoGrupo.DBSCAN,
        parametros={},
        criterio="silhouette máximo",
        silhouette=silhouette,
        etiquetas=[],
        grupos=grupos,
        variables_usadas=["ingresos", "edad"],
        principal=True,
    )


def _grupo(id, porcentaje, **perfil):
    return Grupo(id=id, tamano=int(porcentaje * 10), porcentaje=porcentaje, **perfil)


def _textos(silhouette, grupos):
    return [h.texto for h in hallazgos_grupos("datos.csv", [_resultado(silhouette, grupos)])]


def test_perfil_omite_diferencias_pequenas(df_grupos_3, escribir_csv):
    rng = np.random.default_rng(3)
    df = df_grupos_3.assign(ruido=rng.normal(50, 5, len(df_grupos_3)))
    for g in _grupos_principales(df, escribir_csv):
        assert g.perfil_numerico
        assert all(abs(d) >= config.DIF_MINIMA_PERFIL for _, d in g.perfil_numerico)
        assert "ruido" not in [v for v, _ in g.perfil_numerico]


def test_grupo_chico_sin_perfil_categorico(monkeypatch, df_grupos_3, escribir_csv):
    df = df_grupos_3.assign(region=np.where(df_grupos_3["grupo_real"] == 0, "Norte", "Sur"))
    monkeypatch.setattr(config, "MIN_REGISTROS_PERFIL", 1000)
    for g in _grupos_principales(df, escribir_csv):
        assert g.perfil_categorico == []
        assert g.categorias_escasas == []


def test_categoria_escasa_en_variable_de_varias_categorias(df_grupos_3, escribir_csv):
    regiones = []
    contadores = {0: 0, 1: 0, 2: 0}
    for real in df_grupos_3["grupo_real"]:
        opciones = ["Norte", "Sur", "Este"] if real == 0 else ["Norte", "Sur", "Este", "Oeste"]
        regiones.append(opciones[contadores[real] % len(opciones)])
        contadores[real] += 1
    df = df_grupos_3.assign(region=regiones)
    escasas = [
        e
        for g in _grupos_principales(df, escribir_csv)
        for e in g.categorias_escasas
        if e[0] == "region"
    ]
    assert len(escasas) == 1
    _, categoria, en_grupo, en_total = escasas[0]
    assert (categoria, en_grupo) == ("Oeste", 0.0)
    assert en_total == pytest.approx(75 / 450, abs=0.01)


def test_variable_binaria_sin_categorias_escasas(df_grupos_3, escribir_csv):
    df = df_grupos_3.assign(region=np.where(df_grupos_3["grupo_real"] == 0, "Norte", "Sur"))
    for g in _grupos_principales(df, escribir_csv):
        assert [e for e in g.categorias_escasas if e[0] == "region"] == []


@pytest.mark.parametrize(
    "silhouette,esperado",
    [(0.6, "agrupaciones principales según"), (0.4, "agrupaciones débiles y poco separadas")],
)
def test_redaccion_segun_silhouette(silhouette, esperado):
    grupos = [
        _grupo(0, 50.0, perfil_numerico=[("ingresos", -1.0)]),
        _grupo(1, 50.0, perfil_numerico=[("ingresos", 1.0)]),
    ]
    assert esperado in _textos(silhouette, grupos)[0]


def test_sin_agrupaciones_claras_con_silhouette_baja():
    grupos = [_grupo(0, 50.0), _grupo(1, 50.0)]
    textos = _textos(0.1, grupos)
    assert len(textos) == 1
    assert textos[0].startswith("No se encontraron agrupaciones claras")


def test_subgrupo_pequeno_y_grupo_sin_diferencias():
    grupos = [
        _grupo(0, 89.0),
        _grupo(1, 0.7, perfil_numerico=[("temperatura", -2.4)]),
    ]
    textos = _textos(0.4, grupos)
    assert "El grupo 1 (89% de los registros) no se diferencia del promedio general" in textos[1]
    assert textos[2] == (
        "El grupo 2 es un subgrupo pequeño (0.7% de los registros) que tiene temperatura "
        "por debajo del promedio."
    )
    assert lineas_perfil(grupos[0]) == ["Sin diferencias notables frente al promedio general."]


def test_frase_con_categoria_escasa():
    grupo = _grupo(
        0,
        40.0,
        perfil_numerico=[("ingresos", -1.0)],
        categorias_escasas=[("region", "Oeste", 0.01, 0.23)],
    )
    texto = _textos(0.6, [grupo, _grupo(1, 60.0)])[1]
    assert texto == (
        "El grupo 1 (40% de los registros) tiene ingresos por debajo del promedio y solo el 1% "
        "es «Oeste» en region (frente al 23% del total)."
    )
