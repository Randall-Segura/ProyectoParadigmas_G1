"""Lectura de archivos CSV y Excel.

Los archivos se leen en memoria y nunca se escriben. Cualquier problema con un archivo se
devuelve como ``Aviso`` en lugar de lanzar una excepción.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import pandas as pd
from charset_normalizer import from_bytes

from autoeda.modelos import Aviso, Dataset, FuenteDatos, TipoVariable, Transformacion
from autoeda.tipos import detectar_tipo

EXTENSIONES = {".csv", ".xlsx", ".xls"}
SEPARADORES = [",", ";", "\t", "|"]
_BYTES_MUESTRA = 64 * 1024
_LINEAS_MUESTRA = 50


def cargar(origen: str | Path | Any) -> tuple[list[Dataset], list[Aviso]]:
    """Carga un archivo (ruta u objeto tipo archivo con ``name``) en uno o varios datasets.

    Un CSV produce un dataset; un Excel produce uno por hoja con datos.
    """
    nombre = Path(getattr(origen, "name", str(origen))).name
    ruta = str(getattr(origen, "name", origen))
    extension = Path(nombre).suffix.lower()

    if extension not in EXTENSIONES:
        return [], [
            _aviso(
                nombre,
                f"Formato no soportado ({extension or 'sin extensión'}). Use CSV, XLSX o XLS.",
            )
        ]
    try:
        datos = _leer_bytes(origen)
    except OSError as e:
        return [], [_aviso(nombre, f"No se pudo leer el archivo: {e}")]
    if not datos.strip():
        return [], [_aviso(nombre, "El archivo está vacío.")]

    try:
        if extension == ".csv":
            return _cargar_csv(datos, nombre, ruta)
        return _cargar_excel(datos, nombre, ruta, extension)
    except Exception as e:  # archivo dañado o ilegible: se informa y se sigue
        return [], [_aviso(nombre, f"No se pudo interpretar el archivo: {e}")]


def _aviso(nombre: str, mensaje: str) -> Aviso:
    return Aviso(dataset=nombre, seccion="Carga", mensaje=mensaje)


def _leer_bytes(origen: Any) -> bytes:
    if hasattr(origen, "getvalue"):
        return origen.getvalue()
    if hasattr(origen, "read"):
        datos = origen.read()
        return datos.encode("utf-8") if isinstance(datos, str) else datos
    return Path(origen).read_bytes()


def _detectar_codificacion(datos: bytes) -> str:
    """UTF-8 primero; luego Windows-1252 (habitual en Excel en español); luego detección."""
    for codificacion in ("utf-8", "cp1252"):
        try:
            datos.decode(codificacion)
            return codificacion
        except UnicodeDecodeError:
            continue
    mejor = from_bytes(datos[:_BYTES_MUESTRA]).best()
    return mejor.encoding if mejor else "latin-1"


def _detectar_separador(texto: str) -> str:
    """Elige el separador que produce un número de campos constante y mayor a 1."""
    lineas = [ln for ln in texto.splitlines()[:_LINEAS_MUESTRA] if ln.strip()]
    mejor, mejor_campos = ",", 1
    for sep in SEPARADORES:
        filas = list(csv.reader(lineas, delimiter=sep))
        conteos = {len(f) for f in filas}
        if len(conteos) == 1 and (campos := conteos.pop()) > mejor_campos:
            mejor, mejor_campos = sep, campos
    return mejor


def normalizar_encabezados(nombres: list[Any]) -> tuple[list[str], list[str]]:
    """Limpia nombres vacíos y renombra duplicados con sufijos ``_2``, ``_3``.

    Devuelve (nombres nuevos, nombres renombrados).
    """
    vistos: dict[str, int] = {}
    nuevos, renombrados = [], []
    for i, nombre in enumerate(nombres, start=1):
        base = (
            str(nombre).strip()
            if nombre is not None and str(nombre).strip() not in ("", "nan")
            else f"columna_{i}"
        )
        vistos[base] = vistos.get(base, 0) + 1
        final = base if vistos[base] == 1 else f"{base}_{vistos[base]}"
        if final != base:
            renombrados.append(final)
        nuevos.append(final)
    return nuevos, renombrados


def _vacios_a_nulos(df: pd.DataFrame) -> pd.DataFrame:
    """Las celdas de texto que solo contienen espacios cuentan como vacías."""
    texto = df.select_dtypes(include=["object", "string"]).columns
    if len(texto):
        df[texto] = df[texto].apply(lambda s: s.mask(s.astype(str).str.strip() == ""))
    return df


def _crear_dataset(
    df: pd.DataFrame, nombre: str, fuente: FuenteDatos, renombrados: list[str]
) -> Dataset:
    ds = Dataset(nombre=nombre, fuentes=[fuente], datos_originales=df)
    if renombrados:
        ds.registro_limpieza.append(
            Transformacion(
                accion="renombrar_columna",
                columnas=renombrados,
                filas_afectadas=0,
                detalle=f"Encabezados duplicados renombrados: {', '.join(renombrados)}.",
            )
        )
    return ds


def _cargar_csv(datos: bytes, nombre: str, ruta: str) -> tuple[list[Dataset], list[Aviso]]:
    codificacion = _detectar_codificacion(datos)
    texto = datos.decode(codificacion, errors="replace").lstrip("﻿")
    separador = _detectar_separador(texto)

    encabezado = next(csv.reader(io.StringIO(texto), delimiter=separador), [])
    if not encabezado:
        return [], [_aviso(nombre, "El archivo no tiene encabezados.")]
    columnas, renombrados = normalizar_encabezados(encabezado)

    # Todo se lee como texto: la detección de tipos decide cómo convertir cada columna. Si
    # pandas infiriera los números, "60.000" (miles con punto, habitual en colones) sería 60.0.
    df = pd.read_csv(io.StringIO(texto), sep=separador, header=0, names=columnas, dtype=str)
    df = _vacios_a_nulos(df)
    if df.empty:
        return [], [_aviso(nombre, "El archivo no contiene filas de datos.")]
    fuente = FuenteDatos(ruta=ruta, codificacion=codificacion, separador=separador)
    return [_crear_dataset(df, nombre, fuente, renombrados)], []


def _cargar_excel(
    datos: bytes, nombre: str, ruta: str, extension: str
) -> tuple[list[Dataset], list[Aviso]]:
    motor = "xlrd" if extension == ".xls" else "openpyxl"
    hojas = pd.read_excel(io.BytesIO(datos), sheet_name=None, header=None, engine=motor)
    datasets, avisos = [], []
    for hoja, bruto in hojas.items():
        bruto = bruto.dropna(how="all").dropna(axis=1, how="all")
        if len(bruto) < 2:
            avisos.append(_aviso(nombre, f"La hoja '{hoja}' no tiene datos tabulares; se omite."))
            continue
        columnas, renombrados = normalizar_encabezados(bruto.iloc[0].tolist())
        df = bruto.iloc[1:].reset_index(drop=True)
        df.columns = columnas
        df = _vacios_a_nulos(df.infer_objects())
        fuente = FuenteDatos(ruta=ruta, hoja=str(hoja))
        datasets.append(_crear_dataset(df, f"{nombre} › {hoja}", fuente, renombrados))
    if not datasets and not avisos:
        avisos.append(_aviso(nombre, "El libro de Excel no contiene hojas con datos."))
    return datasets, avisos


COLUMNA_ORIGEN = "archivo de origen"
_GENERALIDAD = [TipoVariable.NUMERICA, TipoVariable.CATEGORICA, TipoVariable.TEXTO]


def detectar_apilables(datasets: list[Dataset]) -> list[list[str]]:
    """Grupos (de 2 o más) de datasets con el mismo conjunto de nombres de columnas."""
    grupos: dict[frozenset[str], list[str]] = {}
    for ds in datasets:
        grupos.setdefault(frozenset(ds.datos_originales.columns), []).append(ds.nombre)
    return [nombres for nombres in grupos.values() if len(nombres) > 1]


def _tipo_general(tipos: set[TipoVariable]) -> TipoVariable:
    """El tipo más general de la cadena NUMERICA ⊂ CATEGORICA ⊂ TEXTO."""
    if len(tipos) == 1:
        return next(iter(tipos))
    if tipos <= set(_GENERALIDAD):
        return max(tipos, key=_GENERALIDAD.index)
    return TipoVariable.TEXTO


def apilar(datasets: list[Dataset], nombre: str | None = None) -> Dataset:
    """Une datasets con las mismas columnas y añade la columna ``archivo de origen``.

    Si una columna tiene tipos distintos entre archivos se usa el más general y se registra.
    """
    if len(datasets) < 2:
        raise ValueError("Se necesitan al menos 2 datasets para apilar.")
    columnas = list(datasets[0].datos_originales.columns)
    if any(set(d.datos_originales.columns) != set(columnas) for d in datasets[1:]):
        raise ValueError("Solo se pueden apilar datasets con las mismas columnas.")

    partes = [d.datos_originales[columnas].assign(**{COLUMNA_ORIGEN: d.nombre}) for d in datasets]
    df = pd.concat(partes, ignore_index=True)
    ds = Dataset(
        nombre=nombre or f"Apilado ({len(datasets)} archivos)",
        fuentes=[f for d in datasets for f in d.fuentes],
        datos_originales=df,
    )
    ds.tipos_base[COLUMNA_ORIGEN] = TipoVariable.CATEGORICA
    ds.registro_limpieza.append(
        Transformacion(
            accion="apilar",
            columnas=[COLUMNA_ORIGEN],
            filas_afectadas=len(df),
            detalle=(
                f"Se apilaron {len(datasets)} archivos ({', '.join(d.nombre for d in datasets)}) "
                f"en {len(df)} filas; la columna «{COLUMNA_ORIGEN}» indica la procedencia."
            ),
        )
    )

    conflictos = []
    for columna in columnas:
        tipos = {detectar_tipo(d.datos_originales[columna]) for d in datasets}
        general = _tipo_general(tipos)
        if len(tipos) > 1:
            ds.tipos_base[columna] = general
            nombres = ", ".join(sorted(t.etiqueta.lower() for t in tipos))
            conflictos.append(f"{columna} ({nombres} → {general.etiqueta.lower()})")
    if conflictos:
        ds.registro_limpieza.append(
            Transformacion(
                accion="convertir_tipo",
                columnas=[c.split(" (")[0] for c in conflictos],
                filas_afectadas=0,
                detalle=(
                    "Columnas con tipos distintos entre archivos; se usó el tipo más general: "
                    f"{'; '.join(conflictos)}."
                ),
            )
        )
    return ds
