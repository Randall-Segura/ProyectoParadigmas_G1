"""Limpieza básica e imputación.

Los datos descriptivos conservan los faltantes; solo la matriz para técnicas multivariadas
(Isolation Forest y agrupamiento) se imputa con la mediana.
"""

from __future__ import annotations

import pandas as pd

from autoeda import config
from autoeda.modelos import Ajustes, Dataset, Transformacion


def limpiar(dataset: Dataset, ajustes: Ajustes) -> None:
    """Elimina duplicados exactos, excluye columnas no analizables y calcula la calidad."""
    df = dataset.datos_limpios
    duplicados = int(df.duplicated().sum())
    if duplicados:
        df = df.drop_duplicates().reset_index(drop=True)
        dataset.registro_limpieza.append(
            Transformacion(
                accion="eliminar_duplicados",
                columnas=[],
                filas_afectadas=duplicados,
                detalle=f"Se eliminaron {duplicados} filas duplicadas exactas.",
            )
        )
    dataset.datos_limpios = df

    excluidas: dict[str, list[str]] = {}
    for variable in dataset.variables:
        serie = df[variable.nombre]
        variable.n_faltantes = int(serie.isna().sum())
        variable.pct_faltantes = variable.n_faltantes / len(df) * 100 if len(df) else 100.0
        variable.n_unicos = int(serie.nunique())

        if variable.nombre in ajustes.columnas_excluidas:
            motivo = "excluida por el usuario"
        elif variable.n_faltantes == len(df):
            motivo = "columna vacía (100% faltantes)"
        elif variable.n_unicos <= 1:
            motivo = "valor constante"
        else:
            continue
        variable.excluir(motivo)
        excluidas.setdefault(motivo, []).append(variable.nombre)

    for motivo, columnas in excluidas.items():
        dataset.registro_limpieza.append(
            Transformacion(
                accion="excluir_columna",
                columnas=columnas,
                filas_afectadas=0,
                detalle=f"Columnas excluidas ({motivo}): {', '.join(columnas)}.",
            )
        )


def columnas_excluidas_multivariado(dataset: Dataset) -> list[str]:
    """Numéricas activas que no entran a técnicas multivariadas por exceso de faltantes."""
    return [
        v.nombre
        for v in dataset.variables
        if v.tipo_final.value == "numerica" and not v.excluida and not v.apta_multivariado
    ]


def matriz_multivariada(dataset: Dataset) -> tuple[pd.DataFrame, list[Transformacion]]:
    """Matriz numérica sin faltantes para Isolation Forest y agrupamiento.

    Incluye solo variables ``apta_multivariado`` y rellena faltantes con la mediana. Es
    idempotente: el llamador decide si agrega los pasos devueltos al registro de limpieza.
    """
    columnas = [v.nombre for v in dataset.variables if v.apta_multivariado]
    matriz = dataset.datos_limpios[columnas].astype(float).copy()
    pasos: list[Transformacion] = []

    excluidas = columnas_excluidas_multivariado(dataset)
    if excluidas:
        pasos.append(
            Transformacion(
                accion="excluir_columna",
                columnas=excluidas,
                filas_afectadas=0,
                detalle=(
                    "Excluidas de atípicos multivariados y agrupamiento por tener más de "
                    f"{config.PCT_FALTANTES_MULTIVARIADO:.0f}% de faltantes: "
                    f"{', '.join(excluidas)}."
                ),
            )
        )

    imputadas = []
    for columna in columnas:
        faltantes = int(matriz[columna].isna().sum())
        dataset.variable(columna).n_imputados = faltantes
        if faltantes:
            matriz[columna] = matriz[columna].fillna(matriz[columna].median())
            imputadas.append(f"{columna} ({faltantes})")
    if imputadas:
        pasos.append(
            Transformacion(
                accion="imputar_mediana",
                columnas=[c.split(" (")[0] for c in imputadas],
                filas_afectadas=sum(
                    dataset.variable(c.split(" (")[0]).n_imputados for c in imputadas
                ),
                detalle=(
                    "Para técnicas multivariadas se rellenaron celdas vacías con la mediana: "
                    f"{', '.join(imputadas)}."
                ),
            )
        )
    return matriz, pasos
