import numpy as np
import pandas as pd

from autoeda.carga import cargar
from autoeda.limpieza import limpiar, matriz_multivariada
from autoeda.modelos import Ajustes
from autoeda.tipos import tipar_dataset


def _preparar(df, escribir_csv, ajustes=None):
    ajustes = ajustes or Ajustes()
    ds = cargar(escribir_csv(df))[0][0]
    tipar_dataset(ds, ajustes)
    limpiar(ds, ajustes)
    return ds


def test_elimina_duplicados_exactos(df_correlacion, escribir_csv):
    df = pd.concat([df_correlacion, df_correlacion.head(10)], ignore_index=True)
    ds = _preparar(df, escribir_csv)
    assert ds.filas_limpias == len(df_correlacion)
    paso = next(t for t in ds.registro_limpieza if t.accion == "eliminar_duplicados")
    assert paso.filas_afectadas == 10


def test_excluye_vacias_y_constantes(df_correlacion, escribir_csv):
    df = df_correlacion.assign(vacia=np.nan, constante=7)
    ds = _preparar(df, escribir_csv)
    assert ds.variable("vacia").excluida and ds.variable("vacia").motivo_exclusion
    assert ds.variable("constante").excluida and ds.variable("constante").motivo_exclusion
    assert not ds.variable("ventas").excluida


def test_excluye_columnas_del_usuario(df_correlacion, escribir_csv):
    ds = _preparar(df_correlacion, escribir_csv, Ajustes(columnas_excluidas=frozenset({"ruido"})))
    assert ds.variable("ruido").excluida
    assert "usuario" in ds.variable("ruido").motivo_exclusion


def test_imputacion_solo_en_matriz_multivariada(df_correlacion, escribir_csv):
    df = df_correlacion.copy()
    df.loc[df.index[:100], "ventas"] = np.nan  # 20% faltantes
    df.loc[df.index[:300], "ruido"] = np.nan  # 60% faltantes
    ds = _preparar(df, escribir_csv)

    assert ds.datos_limpios["ventas"].isna().sum() == 100  # descriptivos conservan NaN
    assert ds.variable("ventas").apta_multivariado
    assert not ds.variable("ruido").apta_multivariado

    matriz, pasos = matriz_multivariada(ds)
    assert list(matriz.columns) == ["inversion_publicidad", "ventas"]
    assert not matriz.isna().any().any()
    assert ds.variable("ventas").n_imputados == 100
    assert any(p.accion == "imputar_mediana" for p in pasos)
    assert matriz["ventas"].iloc[0] == ds.datos_limpios["ventas"].median()
