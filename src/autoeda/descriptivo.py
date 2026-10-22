"""Estadísticas descriptivas por tipo de variable.

Se calculan sobre los valores presentes, sin imputar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from autoeda import config
from autoeda.modelos import (
    Dataset,
    EstadisticasCategoricas,
    EstadisticasNumericas,
    EstadisticasTemporales,
    TipoVariable,
)


def _numericas(serie: pd.Series) -> EstadisticasNumericas:
    s = serie.dropna().astype(float)
    return EstadisticasNumericas(
        conteo=int(s.count()),
        media=float(s.mean()),
        mediana=float(s.median()),
        desviacion=float(s.std()) if len(s) > 1 else 0.0,
        minimo=float(s.min()),
        maximo=float(s.max()),
        q1=float(s.quantile(0.25)),
        q3=float(s.quantile(0.75)),
        asimetria=float(s.skew()) if len(s) > 2 else 0.0,
        curtosis=float(s.kurt()) if len(s) > 3 else 0.0,
    )


def etiquetas_categoria(serie: pd.Series) -> pd.Series:
    """Serie como texto; las lógicas se muestran como «Sí»/«No»."""
    if pd.api.types.is_bool_dtype(serie):
        return serie.map({True: "Sí", False: "No"}).astype("string")
    return serie.astype("string")


def _categoricas(serie: pd.Series) -> EstadisticasCategoricas:
    s = etiquetas_categoria(serie).dropna()
    conteos = s.value_counts()
    total = len(serie)
    frecuencias = [
        (str(cat), int(n), n / total * 100)
        for cat, n in conteos.head(config.MAX_CATEGORIAS).items()
    ]
    return EstadisticasCategoricas(
        n_categorias=int(conteos.size),
        moda=str(conteos.index[0]) if not conteos.empty else "",
        frecuencias=frecuencias,
    )


def _frecuencia_aprox(fechas: pd.Series) -> str:
    unicas = pd.Series(np.sort(fechas.dropna().unique()))
    if len(unicas) < 3:
        return "irregular"
    dias = unicas.diff().dropna().dt.total_seconds() / 86400
    mediana = dias.median()
    if dias.std() / dias.mean() > 1:
        return "irregular"
    for limite, nombre in ((1.5, "diaria"), (10, "semanal"), (45, "mensual"), (400, "anual")):
        if mediana <= limite:
            return nombre
    return "irregular"


def _temporales(serie: pd.Series) -> EstadisticasTemporales:
    s = serie.dropna()
    return EstadisticasTemporales(
        fecha_min=pd.Timestamp(s.min()),
        fecha_max=pd.Timestamp(s.max()),
        frecuencia_aprox=_frecuencia_aprox(s),
    )


def describir(dataset: Dataset) -> None:
    """Llena ``Variable.estadisticas`` según ``tipo_final``; ``None`` para identificador/texto."""
    df = dataset.datos_limpios
    for v in dataset.variables:
        serie = df[v.nombre]
        if v.excluida or serie.dropna().empty:
            v.estadisticas = None
        elif v.tipo_final is TipoVariable.NUMERICA:
            v.estadisticas = _numericas(serie)
        elif v.tipo_final in (TipoVariable.CATEGORICA, TipoVariable.LOGICA):
            v.estadisticas = _categoricas(serie)
        elif v.tipo_final is TipoVariable.TEMPORAL:
            v.estadisticas = _temporales(serie)
        else:
            v.estadisticas = None
