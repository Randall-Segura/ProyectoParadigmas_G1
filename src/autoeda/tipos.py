"""Detección y conversión de tipos de variable.

Las reglas se aplican en orden sobre los valores no nulos de cada columna:
lógica → temporal → identificador numérico → numérica → categórica → identificador/texto.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

from autoeda import config
from autoeda.modelos import Ajustes, Dataset, TipoVariable, Transformacion, Variable

_VERDADEROS = {"sí", "si", "s", "true", "t", "yes", "y", "1", "verdadero", "v"}
_FALSOS = {"no", "n", "false", "f", "0", "falso"}
_PATRON_FECHA = re.compile(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}([ T]\d{1,2}:\d{2}(:\d{2})?)?\s*$")
# Monedas: dólar, euro, libra y colón costarricense (₡, o ¢ como se escribe a menudo).
_SIMBOLOS_NUMERO = re.compile(r"[\s $€£₡¢%]")
_MILES_PUNTO = re.compile(r"^-?\d{1,3}(\.\d{3})+$")
_MILES_COMA = re.compile(r"^-?\d{1,3}(,\d{3})+$")
_NOMBRES_ID = re.compile(r"(^id$|^id_|_id$|codigo|código|^cod_|identificador|uuid)", re.I)


def _texto(serie: pd.Series) -> pd.Series:
    return serie.dropna().astype(str).str.strip()


def _es_texto(serie: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(serie) or pd.api.types.is_string_dtype(serie)


def _normalizar_bool(valor: str) -> str:
    return valor.strip().lower()


def _es_logica(valores: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(valores):
        return True
    unicos = {_normalizar_bool(v) for v in valores.astype(str).unique()}
    if not 1 <= len(unicos) <= 2 or not unicos <= (_VERDADEROS | _FALSOS):
        return False
    return len(unicos) == 1 or bool(unicos & _VERDADEROS and unicos & _FALSOS)


def _parsear_fechas(valores: pd.Series) -> pd.Series:
    """Intenta día primero y mes primero; devuelve la interpretación con más aciertos.

    Si las fechas empiezan por el año (``2024-01-31``) solo se usa año-mes-día. Ante empate se
    prefiere día primero, habitual en español.
    """
    texto = valores.dropna().astype(str).str.strip()
    anio_primero = not texto.empty and texto.str.match(r"^\d{4}[-/.]").mean() > 0.5
    mejor = None
    for dayfirst in (False,) if anio_primero else (True, False):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fechas = pd.to_datetime(valores, errors="coerce", dayfirst=dayfirst, format="mixed")
        if mejor is None or fechas.notna().sum() > mejor.notna().sum():
            mejor = fechas
    return mejor


def _es_temporal(serie: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(serie):
        return True
    if not _es_texto(serie):
        return False
    valores = _texto(serie)
    if valores.empty or valores.str.match(_PATRON_FECHA).mean() * 100 < config.PCT_PARSEABLE:
        return False
    return _parsear_fechas(valores).notna().mean() * 100 >= config.PCT_PARSEABLE


def _decimal_de_columna(valores: pd.Series) -> str:
    """Decide el separador decimal de una columna de números escritos como texto."""
    con_ambos = valores[valores.str.contains(",") & valores.str.contains(r"\.")]
    if not con_ambos.empty:
        return "," if con_ambos.iloc[0].rfind(",") > con_ambos.iloc[0].rfind(".") else "."
    con_coma = valores[valores.str.contains(",")]
    if not con_coma.empty:
        return "." if con_coma.str.match(_MILES_COMA).all() else ","
    con_punto = valores[valores.str.contains(r"\.")]
    if not con_punto.empty and con_punto.str.match(_MILES_PUNTO).all():
        return ","
    return "."


def _a_numero(serie: pd.Series) -> pd.Series:
    """Convierte texto con símbolos de moneda, porcentaje y separadores a float."""
    if pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie):
        return serie.astype(float)
    texto = serie.astype("string").str.replace(_SIMBOLOS_NUMERO, "", regex=True)
    decimal = _decimal_de_columna(texto.dropna())
    miles = "." if decimal == "," else ","
    texto = texto.str.replace(miles, "", regex=False)
    if decimal == ",":
        texto = texto.str.replace(",", ".", regex=False)
    return pd.to_numeric(texto, errors="coerce").astype(float)


def _es_numerica(serie: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie):
        return True
    valores = _texto(serie)
    if valores.empty:
        return False
    return _a_numero(valores).notna().mean() * 100 >= config.PCT_PARSEABLE


def _es_entera(valores: pd.Series) -> bool:
    numeros = _a_numero(valores).dropna()
    return not numeros.empty and bool(np.all(np.mod(numeros, 1) == 0))


def detectar_tipo(serie: pd.Series) -> TipoVariable:
    """Clasifica una columna con reglas ordenadas sobre sus valores."""
    valores = serie.dropna()
    if valores.empty:
        return TipoVariable.TEXTO
    n = len(valores)
    n_unicos = valores.nunique()
    pct_unicos = n_unicos / n * 100
    cardinalidad_baja = pct_unicos <= config.PCT_CARDINALIDAD_CATEGORICA

    if n_unicos <= 2 and _es_logica(valores):
        return TipoVariable.LOGICA
    if _es_temporal(serie):
        return TipoVariable.TEMPORAL
    if _es_numerica(serie):
        if _es_entera(valores):
            if pct_unicos >= config.PCT_UNICOS_IDENTIFICADOR and _NOMBRES_ID.search(
                str(serie.name)
            ):
                return TipoVariable.IDENTIFICADOR
            if n_unicos <= config.MAX_CATEGORIAS_ENTERO and cardinalidad_baja:
                return TipoVariable.CATEGORICA
        return TipoVariable.NUMERICA
    if n_unicos <= config.MAX_CATEGORIAS_TEXTO or cardinalidad_baja:
        return TipoVariable.CATEGORICA
    if pct_unicos >= config.PCT_UNICOS_IDENTIFICADOR:
        palabras = _texto(serie).str.split().str.len().mean()
        return TipoVariable.TEXTO if palabras >= 3 else TipoVariable.IDENTIFICADOR
    return TipoVariable.TEXTO


def convertir(serie: pd.Series, tipo: TipoVariable) -> tuple[pd.Series, Transformacion | None]:
    """Convierte la serie al tipo indicado; registra la conversión si cambia el formato."""
    if tipo is TipoVariable.NUMERICA:
        nueva = _a_numero(serie)
    elif tipo is TipoVariable.TEMPORAL:
        nueva = serie if pd.api.types.is_datetime64_any_dtype(serie) else _parsear_fechas(serie)
    elif tipo is TipoVariable.LOGICA:
        if pd.api.types.is_bool_dtype(serie):
            nueva = serie.astype("boolean")
        else:
            nueva = serie.map(
                lambda v: pd.NA if pd.isna(v) else _normalizar_bool(str(v)) in _VERDADEROS
            ).astype("boolean")
    elif tipo is TipoVariable.CATEGORICA:
        if pd.api.types.is_numeric_dtype(serie) and _es_entera(serie.dropna()):
            nueva = serie.map(lambda v: None if pd.isna(v) else str(int(v))).astype("string")
        else:
            nueva = serie.map(lambda v: None if pd.isna(v) else str(v).strip()).astype("string")
    else:
        nueva = serie.map(lambda v: None if pd.isna(v) else str(v)).astype("string")

    perdidos = int(nueva.isna().sum() - serie.isna().sum())
    texto_a_otro = _es_texto(serie) and tipo in (
        TipoVariable.NUMERICA,
        TipoVariable.TEMPORAL,
        TipoVariable.LOGICA,
    )
    if not texto_a_otro and perdidos <= 0:
        return nueva, None
    detalle = f"'{serie.name}' convertida de texto a {tipo.etiqueta.lower()}"
    if perdidos > 0:
        detalle += f"; {perdidos} valores no interpretables quedaron vacíos"
    return nueva, Transformacion(
        accion="convertir_tipo",
        columnas=[str(serie.name)],
        filas_afectadas=int(serie.notna().sum()),
        detalle=detalle + ".",
    )


def tipar_dataset(dataset: Dataset, ajustes: Ajustes) -> None:
    """Detecta y aplica el tipo de cada columna, respetando ``ajustes.tipos_forzados``.

    Llena ``dataset.variables`` y crea ``dataset.datos_limpios`` con las columnas convertidas.
    """
    df = dataset.datos_originales.copy()
    variables = []
    for columna in df.columns:
        detectado = dataset.tipos_base.get(columna) or detectar_tipo(df[columna])
        final = ajustes.tipos_forzados.get(columna, detectado)
        df[columna], transformacion = convertir(df[columna], final)
        if transformacion:
            dataset.registro_limpieza.append(transformacion)
        variables.append(Variable(nombre=columna, tipo_detectado=detectado, tipo_final=final))
    dataset.variables = variables
    dataset.datos_limpios = df
