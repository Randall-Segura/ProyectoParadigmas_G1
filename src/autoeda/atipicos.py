"""Detección de valores atípicos.

- Univariados por variable numérica: Z-score (|z| > 3) e IQR (fuera de 1.5 × IQR), sobre los
  valores presentes, sin imputar.
- Multivariado: Isolation Forest sobre la matriz numérica escalada e imputada.

Un registro es "de alta confianza" si lo marcan Isolation Forest y al menos un método
univariado.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from autoeda import config
from autoeda.modelos import Atipico, Dataset, MetodoAtipico, ResultadoAtipicos, TipoVariable


def _univariados(serie: pd.Series) -> dict[MetodoAtipico, pd.Index]:
    valores = serie.dropna().astype(float)
    marcados: dict[MetodoAtipico, pd.Index] = {}
    desviacion = valores.std()
    if desviacion and desviacion > 0:
        z = (valores - valores.mean()) / desviacion
        marcados[MetodoAtipico.ZSCORE] = valores.index[z.abs() > config.Z_UMBRAL]
    q1, q3 = valores.quantile([0.25, 0.75])
    rango = q3 - q1
    fuera = (valores < q1 - config.IQR_FACTOR * rango) | (valores > q3 + config.IQR_FACTOR * rango)
    marcados[MetodoAtipico.IQR] = valores.index[fuera]
    return marcados


def _isolation_forest(matriz: pd.DataFrame) -> tuple[pd.Index, pd.Series]:
    """Índices anómalos y puntaje de anomalía (mayor = más anómalo)."""
    escalada = StandardScaler().fit_transform(matriz)
    modelo = IsolationForest(
        n_estimators=config.IF_N_ESTIMATORS, contamination="auto", random_state=config.SEMILLA
    ).fit(escalada)
    anomalos = matriz.index[modelo.predict(escalada) == -1]
    puntajes = pd.Series(-modelo.score_samples(escalada), index=matriz.index)
    return anomalos, puntajes


def detectar_atipicos(dataset: Dataset, matriz: pd.DataFrame | None) -> ResultadoAtipicos:
    """Atípicos univariados por variable y multivariados por registro.

    ``matriz`` es la salida de ``limpieza.matriz_multivariada`` (o ``None`` si no aplica).
    """
    resultado = ResultadoAtipicos()
    df = dataset.datos_limpios
    registros: dict[object, Atipico] = {}

    def _registro(indice) -> Atipico:
        return registros.setdefault(indice, Atipico(indice_fila=indice, metodos=set()))

    for v in dataset.variables_activas(TipoVariable.NUMERICA):
        presentes = int(df[v.nombre].notna().sum())
        if presentes < config.MIN_FILAS_GENERAL:
            continue
        marcados = _univariados(df[v.nombre])
        resultado.por_variable[v.nombre] = {
            metodo: (len(indices), len(indices) / presentes * 100)
            for metodo, indices in marcados.items()
        }
        for metodo, indices in marcados.items():
            for indice in indices:
                atipico = _registro(indice)
                atipico.metodos.add(metodo)
                if v.nombre not in atipico.variables:
                    atipico.variables.append(v.nombre)

    if matriz is None or matriz.shape[1] < 2:
        resultado.omitido_if_por = (
            "Isolation Forest requiere al menos 2 variables numéricas aptas "
            f"(con ≤ {config.PCT_FALTANTES_MULTIVARIADO:.0f}% de faltantes)."
        )
    elif len(matriz) < config.MIN_FILAS_IF:
        resultado.omitido_if_por = (
            f"Isolation Forest requiere al menos {config.MIN_FILAS_IF} filas; "
            f"el dataset tiene {len(matriz)}."
        )
    else:
        anomalos, puntajes = _isolation_forest(matriz)
        for indice in anomalos:
            _registro(indice).metodos.add(MetodoAtipico.ISOLATION_FOREST)
        for indice, atipico in registros.items():
            atipico.puntaje_if = float(puntajes[indice])

    resultado.registros = sorted(
        registros.values(),
        key=lambda a: (
            not a.alta_confianza,
            -(a.puntaje_if if a.puntaje_if is not None else float("-inf")),
            a.indice_fila,
        ),
    )
    return resultado


def filas_atipicas_en(resultado: ResultadoAtipicos, variable: str) -> int:
    """Registros marcados por algún método univariado en ``variable``."""
    return sum(1 for a in resultado.registros if variable in a.variables)
