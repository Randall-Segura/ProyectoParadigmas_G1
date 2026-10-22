"""Orquestación del análisis: ``analizar(rutas, ajustes) -> ResultadoAnalisis``.

Cada etapa de análisis se ejecuta dentro de ``_etapa``: si falla, se registra un ``Aviso`` y
el resto continúa.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd

from autoeda import config, descriptivo, hallazgos, visualizacion
from autoeda.agrupamiento import agrupar
from autoeda.atipicos import detectar_atipicos
from autoeda.carga import apilar as apilar_datasets
from autoeda.carga import cargar, detectar_apilables
from autoeda.limpieza import limpiar, matriz_multivariada
from autoeda.modelos import (
    Ajustes,
    Aviso,
    Dataset,
    ResultadoAnalisis,
    ResultadoDataset,
    Transformacion,
)
from autoeda.relaciones import analizar_relaciones
from autoeda.tipos import tipar_dataset


def version_paquete() -> str:
    """Versión instalada de autoeda (``0.0.0`` si no está instalada)."""
    try:
        return version("autoeda")
    except PackageNotFoundError:
        return "0.0.0"


def _normalizar_rutas(rutas: Any) -> list[Any]:
    if isinstance(rutas, (str, Path)) or hasattr(rutas, "read"):
        rutas = [rutas]
    rutas = list(rutas or [])
    if not rutas:
        raise ValueError("Debe indicar al menos un archivo para analizar.")
    existentes = [r for r in rutas if hasattr(r, "read") or Path(r).exists()]
    if not existentes:
        raise ValueError("Ninguno de los archivos indicados existe.")
    return rutas


def _resolver_ajustes(
    datasets: list[Dataset], ajustes: Ajustes | Mapping[str, Ajustes] | None
) -> list[Ajustes]:
    """Ajustes por dataset, validados.

    Un ``Ajustes`` global se aplica a cada dataset solo en las columnas que existen en él; una
    columna que no existe en ningún dataset es un error.
    """
    if ajustes is None:
        return [Ajustes() for _ in datasets]
    if isinstance(ajustes, Ajustes):
        todas = {c for d in datasets for c in d.datos_originales.columns}
        faltan = ajustes.columnas_mencionadas - todas
        if faltan:
            raise ValueError(f"Columnas inexistentes en los archivos: {', '.join(sorted(faltan))}")
        por_dataset = [ajustes.restringir(list(d.datos_originales.columns)) for d in datasets]
    else:
        por_dataset = [ajustes.get(d.nombre, Ajustes()) for d in datasets]
    for dataset, ajuste in zip(datasets, por_dataset, strict=True):
        ajuste.validar(list(dataset.datos_originales.columns), len(dataset.datos_originales))
    return por_dataset


def _etapa(resultado: ResultadoDataset, seccion: str, funcion: Callable[[], None]) -> None:
    """Ejecuta una etapa; cualquier error se convierte en aviso sin detener el análisis."""
    try:
        funcion()
    except Exception as e:  # noqa: BLE001 - degradar con aviso
        resultado.avisos.append(
            Aviso(
                dataset=resultado.dataset.nombre,
                seccion=seccion,
                mensaje=f"No se pudo completar esta sección: {e}",
            )
        )


def analizar_dataset(dataset: Dataset, ajustes: Ajustes) -> ResultadoDataset:
    """Analiza un dataset ya cargado. ``ajustes`` debe ser válido para el dataset."""
    inicio = time.perf_counter()
    resultado = ResultadoDataset(dataset=dataset, ajustes=ajustes)

    tipar_dataset(dataset, ajustes)
    limpiar(dataset, ajustes)
    nombre = dataset.nombre

    if dataset.filas_limpias < config.MIN_FILAS_GENERAL:
        resultado.avisos.append(
            Aviso(
                nombre,
                "General",
                f"El dataset tiene solo {dataset.filas_limpias} filas; se omiten relaciones, "
                "atípicos y agrupamiento (se requieren al menos "
                f"{config.MIN_FILAS_GENERAL}).",
            )
        )

    def _descriptivo() -> None:
        descriptivo.describir(dataset)
        resultado.hallazgos.extend(hallazgos.hallazgos_calidad(dataset))
        resultado.hallazgos.extend(hallazgos.hallazgos_distribucion(dataset))

    def _figuras_variables() -> None:
        resultado.figuras.extend(visualizacion.figuras_variables(dataset))

    def _relaciones() -> None:
        relaciones = analizar_relaciones(dataset)
        resultado.relaciones = relaciones
        if relaciones.omitido_por:
            resultado.avisos.append(Aviso(nombre, "Relaciones", relaciones.omitido_por))
        resultado.hallazgos.extend(hallazgos.hallazgos_relaciones(nombre, relaciones))
        resultado.figuras.extend(visualizacion.figuras_relaciones(dataset, relaciones))

    matriz: pd.DataFrame | None = None

    def _matriz() -> None:
        nonlocal matriz
        matriz, pasos = matriz_multivariada(dataset)
        dataset.registro_limpieza.extend(pasos)

    def _atipicos() -> None:
        atipicos = detectar_atipicos(dataset, matriz)
        resultado.atipicos = atipicos
        if atipicos.omitido_if_por:
            resultado.avisos.append(Aviso(nombre, "Atípicos", atipicos.omitido_if_por))
        total = dataset.filas_limpias
        resultado.hallazgos.extend(hallazgos.hallazgos_atipicos(nombre, atipicos, total))
        resultado.figuras.extend(visualizacion.figuras_atipicos(dataset, atipicos, matriz))

    def _grupos() -> None:
        agrupamientos, omitido = agrupar(dataset, matriz, ajustes.k_grupos)
        resultado.agrupamientos = agrupamientos
        if omitido:
            resultado.avisos.append(Aviso(nombre, "Grupos", omitido))
        for r in agrupamientos:
            if r.muestreado:
                dataset.registro_limpieza.append(
                    Transformacion(
                        accion="muestreo",
                        columnas=r.variables_usadas,
                        filas_afectadas=config.MUESTRA_DBSCAN,
                        detalle=(
                            f"DBSCAN se ajustó sobre una muestra de "
                            f"{config.MUESTRA_DBSCAN} filas; el resto se asignó al grupo "
                            "del punto núcleo más cercano."
                        ),
                    )
                )
        resultado.hallazgos.extend(hallazgos.hallazgos_grupos(nombre, agrupamientos))
        resultado.figuras.extend(visualizacion.figuras_grupos(agrupamientos))

    _etapa(resultado, "Variables", _descriptivo)
    _etapa(resultado, "Variables", _figuras_variables)
    if dataset.filas_limpias >= config.MIN_FILAS_GENERAL:
        _etapa(resultado, "Relaciones", _relaciones)
        _etapa(resultado, "Datos y calidad", _matriz)
        _etapa(resultado, "Atípicos", _atipicos)
        _etapa(resultado, "Grupos", _grupos)

    resultado.hallazgos = hallazgos.priorizar(resultado.hallazgos)
    resultado.duracion_s = time.perf_counter() - inicio
    return resultado


def _cargar_todos(rutas: Any) -> tuple[list[Dataset], list[Aviso]]:
    datasets: list[Dataset] = []
    errores: list[Aviso] = []
    for ruta in _normalizar_rutas(rutas):
        cargados, avisos = cargar(ruta)
        datasets.extend(cargados)
        errores.extend(avisos)
    return datasets, errores


def _apilados(
    datasets: list[Dataset], apilables: list[list[str]], grupos: Sequence[Sequence[str]]
) -> list[Dataset]:
    """Datasets apilados pedidos; cada grupo debe estar dentro de un grupo apilable."""
    por_nombre = {d.nombre: d for d in datasets}
    nuevos: list[Dataset] = []
    for grupo in grupos:
        grupo = list(grupo)
        if len(grupo) < 2 or not any(set(grupo) <= set(a) for a in apilables):
            raise ValueError(
                f"No se pueden apilar {', '.join(grupo)}: deben ser 2 o más datasets con las "
                "mismas columnas."
            )
        nombre = f"Apilado ({len(grupo)} archivos)"
        usados = {d.nombre for d in nuevos}
        sufijo = 2
        while nombre in usados:
            nombre, sufijo = f"Apilado ({len(grupo)} archivos) #{sufijo}", sufijo + 1
        nuevos.append(apilar_datasets([por_nombre[n] for n in grupo], nombre))
    return nuevos


def analizar_apilados(
    rutas: Any,
    grupos: Sequence[Sequence[str]],
    ajustes: Ajustes | Mapping[str, Ajustes] | None = None,
) -> list[ResultadoDataset]:
    """Analiza solo los datasets apilados de ``grupos`` (sin repetir los originales)."""
    datasets, _ = _cargar_todos(rutas)
    nuevos = _apilados(datasets, detectar_apilables(datasets), grupos)
    return [
        analizar_dataset(d, a)
        for d, a in zip(nuevos, _resolver_ajustes(nuevos, ajustes), strict=True)
    ]


def detectar_grupos_apilables(rutas: Any) -> list[list[str]]:
    """Grupos de datasets apilables sin ejecutar el análisis (solo carga los archivos)."""
    return detectar_apilables(_cargar_todos(rutas)[0])


def analizar(
    rutas: str | Path | Sequence[str | Path] | Any,
    ajustes: Ajustes | Mapping[str, Ajustes] | None = None,
    apilar: Sequence[Sequence[str]] | None = None,
) -> ResultadoAnalisis:
    """Analiza uno o varios archivos CSV/Excel sin intervención del usuario.

    - ``ajustes``: ``Ajustes`` para todos los datasets o un mapa ``nombre → Ajustes``.
    - ``apilar``: grupos de nombres de dataset a apilar.

    No lanza excepciones por archivos dañados ni por técnicas inaplicables: se registran en
    ``errores_archivo`` y ``avisos``. Lanza ``ValueError`` si no hay archivos válidos o si
    los ajustes no son aplicables.
    """
    resultado = ResultadoAnalisis(version=version_paquete())
    datasets, errores = _cargar_todos(rutas)
    resultado.errores_archivo.extend(errores)
    resultado.apilables = detectar_apilables(datasets)
    datasets += _apilados(datasets, resultado.apilables, apilar or [])

    for dataset, ajuste in zip(datasets, _resolver_ajustes(datasets, ajustes), strict=True):
        resultado.resultados.append(analizar_dataset(dataset, ajuste))
    return resultado
