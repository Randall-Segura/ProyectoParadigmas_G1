import numpy as np
import pandas as pd
import pytest

from autoeda import config
from autoeda.agrupamiento import agrupar
from autoeda.carga import cargar
from autoeda.limpieza import limpiar, matriz_multivariada
from autoeda.modelos import Ajustes, MetodoGrupo
from autoeda.tipos import tipar_dataset


def _agrupar(df, escribir_csv, k=None):
    ds = cargar(escribir_csv(df))[0][0]
    tipar_dataset(ds, Ajustes())
    limpiar(ds, Ajustes())
    matriz, _ = matriz_multivariada(ds)
    return ds, *agrupar(ds, matriz, k)


def _principal(resultados):
    principales = [r for r in resultados if r.principal]
    assert len(principales) == 1
    return principales[0]


def _sin_ruido(resultado):
    return [g for g in resultado.grupos if g.id != -1]


@pytest.mark.parametrize("fixture,esperado", [("df_grupos_3", 3), ("df_grupos_4", 4)])
def test_recupera_grupos_sembrados(request, escribir_csv, fixture, esperado):
    _, resultados, omitido = _agrupar(request.getfixturevalue(fixture), escribir_csv)
    assert omitido is None
    assert {r.metodo for r in resultados} == {MetodoGrupo.KMEANS, MetodoGrupo.DBSCAN}
    principal = _principal(resultados)
    assert len(_sin_ruido(principal)) == esperado
    kmeans = next(r for r in resultados if r.metodo is MetodoGrupo.KMEANS)
    assert kmeans.parametros["k"] == esperado
    assert kmeans.criterio == "silhouette máximo"
    assert kmeans.silhouette > 0.5


def test_solo_variables_numericas(df_grupos_3, escribir_csv):
    df = df_grupos_3.assign(region=np.where(df_grupos_3["grupo_real"] == 0, "Norte", "Sur"))
    _, resultados, _ = _agrupar(df, escribir_csv)
    for r in resultados:
        assert r.variables_usadas == ["edad", "ingresos"]


def test_k_fijado_por_usuario(df_grupos_3, escribir_csv):
    _, resultados, _ = _agrupar(df_grupos_3, escribir_csv, k=4)
    kmeans = next(r for r in resultados if r.metodo is MetodoGrupo.KMEANS)
    assert kmeans.parametros["k"] == 4
    assert kmeans.criterio == "k fijado por usuario"
    assert len(kmeans.grupos) == 4
    assert kmeans.principal


def test_dbscan_informa_ruido(df_grupos_3, escribir_csv):
    rng = np.random.default_rng(9)
    ruido = pd.DataFrame(
        {"edad": rng.uniform(0, 100, 15), "ingresos": rng.uniform(-30, 120, 15), "grupo_real": 9}
    )
    _, resultados, _ = _agrupar(pd.concat([df_grupos_3, ruido], ignore_index=True), escribir_csv)
    dbscan = next(r for r in resultados if r.metodo is MetodoGrupo.DBSCAN)
    ruido_grupo = next(g for g in dbscan.grupos if g.id == -1)
    assert ruido_grupo.tamano > 0
    assert dbscan.parametros["eps"] > 0
    assert dbscan.parametros["min_samples"] == max(5, 2 * 2)


def test_muestreo_dbscan(monkeypatch, df_grupos_3, escribir_csv):
    monkeypatch.setattr(config, "MUESTRA_DBSCAN", 200)
    _, resultados, _ = _agrupar(df_grupos_3, escribir_csv)
    dbscan = next(r for r in resultados if r.metodo is MetodoGrupo.DBSCAN)
    assert dbscan.muestreado
    assert len(dbscan.etiquetas) == len(df_grupos_3)


def test_porcentajes_y_perfiles(df_grupos_3, escribir_csv):
    df = df_grupos_3.assign(region=np.where(df_grupos_3["grupo_real"] == 0, "Norte", "Sur"))
    _, resultados, _ = _agrupar(df, escribir_csv)
    for r in resultados:
        assert sum(g.porcentaje for g in r.grupos) == pytest.approx(100)
    principal = _principal(resultados)
    grupo_norte = max(
        _sin_ruido(principal),
        key=lambda g: dict((v, p) for v, c, p, _ in g.perfil_categorico if c == "Norte").get(
            "region", 0
        ),
    )
    assert any(
        v == "region" and c == "Norte" and p > 0.9 for v, c, p, _ in grupo_norte.perfil_categorico
    )
    for g in _sin_ruido(principal):
        assert 1 <= len(g.perfil_numerico) <= 3
    assert principal.proyeccion_2d.shape == (len(df), 2)
    assert len(principal.varianza_explicada) == 2


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame({"x": np.arange(100.0), "c": ["a", "b"] * 50}),
        pd.DataFrame({"x": np.arange(30.0), "y": np.arange(30.0) ** 2}),
    ],
)
def test_omitido_sin_precondiciones(df, escribir_csv):
    _, resultados, omitido = _agrupar(df, escribir_csv)
    assert resultados == []
    assert omitido


def test_determinista(df_grupos_4, escribir_csv):
    _, r1, _ = _agrupar(df_grupos_4, escribir_csv)
    _, r2, _ = _agrupar(df_grupos_4, escribir_csv)
    for a, b in zip(r1, r2, strict=True):
        assert list(a.etiquetas) == list(b.etiquetas)
        assert a.silhouette == b.silhouette
