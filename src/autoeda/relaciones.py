"""Relaciones entre variables.

- Numérica–numérica: Pearson y Spearman; se reporta Spearman si alguna variable es muy
  asimétrica o tiene atípicos.
- Categórica–numérica: η² (proporción de la variación explicada por la categoría).
- Categórica–categórica: V de Cramér con corrección de sesgo.
- Temporal: Spearman entre el tiempo y cada numérica (tendencia).

Cada familia de pruebas se corrige por comparaciones múltiples (Benjamini-Hochberg). Todo se
calcula con las filas que tienen ambos valores presentes.
"""

from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from autoeda import config
from autoeda.descriptivo import etiquetas_categoria
from autoeda.modelos import (
    Dataset,
    Fuerza,
    Relacion,
    ResultadoRelaciones,
    TipoRelacion,
    TipoVariable,
)

MIN_FILAS_PAR = 10


def _pct_atipicos_iqr(serie: pd.Series) -> float:
    q1, q3 = serie.quantile([0.25, 0.75])
    rango = q3 - q1
    fuera = (serie < q1 - config.IQR_FACTOR * rango) | (serie > q3 + config.IQR_FACTOR * rango)
    return float(fuera.mean() * 100)


def _requiere_spearman(serie: pd.Series) -> bool:
    return (
        abs(serie.skew()) > config.ASIMETRIA_SPEARMAN
        or _pct_atipicos_iqr(serie) > config.PCT_ATIPICOS_SPEARMAN
    )


def _fuerza_correlacion(valor: float) -> Fuerza:
    if abs(valor) >= config.R_FUERTE:
        return Fuerza.FUERTE
    return Fuerza.MODERADA if abs(valor) >= config.R_MIN_HALLAZGO else Fuerza.DEBIL


def _fuerza_eta2(valor: float) -> Fuerza:
    return Fuerza.FUERTE if valor >= 0.14 else Fuerza.MODERADA if valor >= 0.06 else Fuerza.DEBIL


def _fuerza_cramer(valor: float) -> Fuerza:
    return Fuerza.FUERTE if valor >= 0.5 else Fuerza.MODERADA if valor >= 0.3 else Fuerza.DEBIL


def agrupar_categorias(serie: pd.Series) -> pd.Series:
    """Texto de la categoría; fuera de las 20 más frecuentes → «Otras»."""
    texto = etiquetas_categoria(serie)
    principales = texto.value_counts().head(config.MAX_CATEGORIAS).index
    return texto.where(texto.isin(principales) | texto.isna(), "Otras")


def _numericas_para_pares(dataset: Dataset) -> list[str]:
    nombres = [v.nombre for v in dataset.variables_activas(TipoVariable.NUMERICA)]
    df = dataset.datos_limpios
    nombres = [n for n in nombres if df[n].dropna().nunique() > 1]
    if len(nombres) > config.MAX_NUMERICAS_PARES:
        varianzas = df[nombres].var().sort_values(ascending=False)
        nombres = [n for n in nombres if n in set(varianzas.index[: config.MAX_NUMERICAS_PARES])]
    return nombres


def _p_valor_correlacion(r: float, n: int) -> float:
    """p-valor bilateral de un coeficiente de correlación (t con n − 2 grados de libertad).

    Es la misma aproximación que usan ``scipy.stats.pearsonr`` y ``spearmanr``.
    """
    if abs(r) >= 1:
        return 0.0
    t = r * np.sqrt((n - 2) / (1 - r**2))
    return float(2 * stats.t.sf(abs(t), n - 2))


def _num_num(df: pd.DataFrame, numericas: list[str], resultado: ResultadoRelaciones) -> None:
    """Coeficientes desde las matrices de pares completos (evita una prueba por par)."""
    pearson = df[numericas].corr(method="pearson")
    spearman = df[numericas].corr(method="spearman")
    resultado.matriz_pearson, resultado.matriz_spearman = pearson, spearman
    presentes = df[numericas].notna().astype(np.int64)
    filas_par = presentes.T @ presentes
    requiere = {c: _requiere_spearman(df[c].dropna().astype(float)) for c in numericas}

    for a, b in combinations(numericas, 2):
        n = int(filas_par.loc[a, b])
        usa_spearman = requiere[a] or requiere[b]
        valor = float((spearman if usa_spearman else pearson).loc[a, b])
        if n < MIN_FILAS_PAR or np.isnan(valor):
            continue
        medida = "spearman" if usa_spearman else "pearson"
        resultado.coeficiente_elegido[(a, b)] = medida
        p_valor = _p_valor_correlacion(valor, n)
        resultado.relaciones.append(
            Relacion(
                tipo=TipoRelacion.NUM_NUM,
                variable_a=a,
                variable_b=b,
                medida=medida,
                valor=valor,
                p_valor=p_valor,
                p_ajustado=p_valor,
                n_filas=n,
                fuerza=_fuerza_correlacion(valor),
                relevante=False,
                direccion="positiva" if valor > 0 else "negativa",
            )
        )


def eta_cuadrado(grupos: pd.Series, valores: pd.Series) -> tuple[float, float]:
    """η² = SS_entre / SS_total y p-valor del ANOVA de una vía."""
    total = ((valores - valores.mean()) ** 2).sum()
    if total == 0:
        return 0.0, 1.0
    medias = valores.groupby(grupos).agg(["mean", "count"])
    entre = (medias["count"] * (medias["mean"] - valores.mean()) ** 2).sum()
    muestras = [g.to_numpy() for _, g in valores.groupby(grupos)]
    p = float(stats.f_oneway(*muestras).pvalue)
    return float(entre / total), 1.0 if np.isnan(p) else p


def _cat_num(
    df: pd.DataFrame, categoricas: list[str], numericas: list[str], resultado: ResultadoRelaciones
) -> None:
    for cat in categoricas:
        grupos = agrupar_categorias(df[cat])
        for num in numericas:
            par = pd.DataFrame({"g": grupos, "v": df[num]}).dropna()
            tamanos = par["g"].value_counts()
            par = par[par["g"].isin(tamanos[tamanos >= 2].index)]
            if len(par) < MIN_FILAS_PAR or par["g"].nunique() < 2:
                continue
            valor, p = eta_cuadrado(par["g"], par["v"].astype(float))
            resultado.relaciones.append(
                Relacion(
                    tipo=TipoRelacion.CAT_NUM,
                    variable_a=cat,
                    variable_b=num,
                    medida="eta2",
                    valor=valor,
                    p_valor=p,
                    p_ajustado=p,
                    n_filas=len(par),
                    fuerza=_fuerza_eta2(valor),
                    relevante=False,
                )
            )


def cramer_v(tabla: pd.DataFrame) -> float:
    """V de Cramér con corrección de sesgo de Bergsma (2013)."""
    n = tabla.to_numpy().sum()
    filas, columnas = tabla.shape
    if n < 2 or filas < 2 or columnas < 2:
        return 0.0
    chi2 = stats.chi2_contingency(tabla, correction=False).statistic
    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - (columnas - 1) * (filas - 1) / (n - 1))
    filas_corr = filas - (filas - 1) ** 2 / (n - 1)
    columnas_corr = columnas - (columnas - 1) ** 2 / (n - 1)
    denominador = min(columnas_corr - 1, filas_corr - 1)
    return float(np.sqrt(phi2_corr / denominador)) if denominador > 0 else 0.0


def _cat_cat(df: pd.DataFrame, categoricas: list[str], resultado: ResultadoRelaciones) -> None:
    agrupadas = {c: agrupar_categorias(df[c]) for c in categoricas}
    for a, b in combinations(categoricas, 2):
        par = pd.DataFrame({"a": agrupadas[a], "b": agrupadas[b]}).dropna()
        tabla = pd.crosstab(par["a"], par["b"])
        if len(par) < MIN_FILAS_PAR or min(tabla.shape) < 2:
            continue
        p = float(stats.chi2_contingency(tabla, correction=False).pvalue)
        valor = cramer_v(tabla)
        resultado.relaciones.append(
            Relacion(
                tipo=TipoRelacion.CAT_CAT,
                variable_a=a,
                variable_b=b,
                medida="cramer_v",
                valor=valor,
                p_valor=p,
                p_ajustado=p,
                n_filas=len(par),
                fuerza=_fuerza_cramer(valor),
                relevante=False,
            )
        )


def _temporal(
    df: pd.DataFrame, temporales: list[str], numericas: list[str], resultado: ResultadoRelaciones
) -> None:
    for fecha in temporales:
        for num in numericas:
            par = df[[fecha, num]].dropna().sort_values(fecha)
            if len(par) < MIN_FILAS_PAR or par[fecha].nunique() < 3:
                continue
            tiempo = par[fecha].astype("int64")
            estadistico = stats.spearmanr(tiempo, par[num])
            valor, p = float(estadistico.statistic), float(estadistico.pvalue)
            if np.isnan(valor):
                continue
            resultado.relaciones.append(
                Relacion(
                    tipo=TipoRelacion.TEMPORAL,
                    variable_a=fecha,
                    variable_b=num,
                    medida="spearman_tiempo",
                    valor=valor,
                    p_valor=p,
                    p_ajustado=p,
                    n_filas=len(par),
                    fuerza=_fuerza_correlacion(valor),
                    relevante=False,
                    direccion="estable",
                )
            )


def _ajustar_y_marcar(resultado: ResultadoRelaciones) -> None:
    """Benjamini-Hochberg por familia y marca de relevancia según umbrales."""
    for tipo in TipoRelacion:
        familia = [r for r in resultado.relaciones if r.tipo is tipo]
        if not familia:
            continue
        ajustados = stats.false_discovery_control([r.p_valor for r in familia], method="bh")
        for relacion, p_ajustado in zip(familia, ajustados, strict=True):
            relacion.p_ajustado = float(min(1.0, p_ajustado))
            significativa = relacion.p_ajustado < config.ALFA
            if tipo is TipoRelacion.NUM_NUM:
                relacion.relevante = significativa and abs(relacion.valor) >= config.R_MIN_HALLAZGO
            elif tipo is TipoRelacion.CAT_NUM:
                relacion.relevante = significativa and relacion.valor >= config.ETA2_MIN
            elif tipo is TipoRelacion.CAT_CAT:
                relacion.relevante = significativa and relacion.valor >= config.CRAMER_MIN
            else:
                tendencia = significativa and abs(relacion.valor) >= config.RHO_TENDENCIA
                if tendencia:
                    relacion.direccion = "creciente" if relacion.valor > 0 else "decreciente"
                relacion.relevante = tendencia


def coeficiente_mapa(resultado: ResultadoRelaciones) -> str:
    """Coeficiente del mapa de calor: Spearman si algún par relevante lo usa."""
    usa_spearman = any(
        r.relevante and r.medida == "spearman"
        for r in resultado.relaciones
        if r.tipo is TipoRelacion.NUM_NUM
    )
    return "spearman" if usa_spearman else "pearson"


def analizar_relaciones(dataset: Dataset) -> ResultadoRelaciones:
    """Calcula todas las relaciones entre pares de variables activas del dataset."""
    df = dataset.datos_limpios
    resultado = ResultadoRelaciones()
    numericas = _numericas_para_pares(dataset)
    categoricas = [
        v.nombre
        for v in dataset.variables_activas(TipoVariable.CATEGORICA, TipoVariable.LOGICA)
        if df[v.nombre].dropna().nunique() > 1
    ]
    temporales = [v.nombre for v in dataset.variables_activas(TipoVariable.TEMPORAL)]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pruebas con varianza casi nula o grupos pequeños
        if len(numericas) >= 2:
            _num_num(df, numericas, resultado)
        else:
            resultado.omitido_por = (
                "Se necesitan al menos 2 variables numéricas para calcular correlaciones."
            )
        _cat_num(df, categoricas, numericas, resultado)
        _cat_cat(df, categoricas, resultado)
        _temporal(df, temporales, numericas, resultado)
    _ajustar_y_marcar(resultado)
    return resultado


def relevantes(resultado: ResultadoRelaciones, tipo: TipoRelacion) -> list[Relacion]:
    """Relaciones relevantes de un tipo, de la más fuerte a la más débil (orden estable)."""
    return sorted(
        (r for r in resultado.relaciones if r.tipo is tipo and r.relevante),
        key=lambda r: (-abs(r.valor), r.variable_a, r.variable_b),
    )
