"""Vista paginada de los valores originales de un conjunto de datos."""

from __future__ import annotations

from html import escape
from math import ceil
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from autoeda.modelos import Dataset, TipoVariable
from autoeda.tipos import convertir

FILAS_POR_PAGINA = 10
COLUMNAS_POR_BLOQUE = 20


def _posiciones(ds: Dataset, busqueda: str, ordenar: int, descendente: bool) -> range | np.ndarray:
    """Filtra u ordena posiciones de origen sin copiar el DataFrame completo."""
    datos = ds.datos_originales
    posiciones = range(len(datos))
    if busqueda:
        coincidencias = np.zeros(len(datos), dtype=bool)
        for _, columna in datos.items():
            consulta = busqueda
            if pd.api.types.is_float_dtype(columna):
                consulta = consulta.replace(",", ".")
            encontrados = columna.astype("string").str.contains(consulta, case=False, regex=False)
            coincidencias |= encontrados.to_numpy(dtype=bool, na_value=False)
        posiciones = np.flatnonzero(coincidencias)

    if ordenar < 0:
        return posiciones
    serie = datos.iloc[:, ordenar].reset_index(drop=True)
    tipo = next((v.tipo_final for v in ds.variables if v.nombre == serie.name), None)
    if pd.api.types.is_numeric_dtype(serie) or pd.api.types.is_datetime64_any_dtype(serie):
        valores = serie
    elif tipo in (TipoVariable.NUMERICA, TipoVariable.TEMPORAL):
        valores, _ = convertir(serie, tipo)
    else:
        valores = serie.astype("string").str.casefold()
    if busqueda:
        valores = valores.iloc[posiciones]
    return valores.sort_values(ascending=not descendente, kind="stable").index.to_numpy()


def _celda(valor: object) -> str:
    if pd.api.types.is_scalar(valor) and pd.isna(valor):
        return '<span class="ae-muestra-vacio">Sin dato</span>'
    if isinstance(valor, str) and not valor:
        return '<span class="ae-muestra-vacio">Texto vacío</span>'
    texto = str(valor).replace(".", ",") if isinstance(valor, Real) else str(valor)
    if len(texto) > 140:
        return (
            '<details class="ae-muestra-texto"><summary>'
            + escape(texto[:100])
            + "…</summary><div>"
            + escape(texto)
            + "</div></details>"
        )
    return escape(texto)


def _tabla(
    ds: Dataset, posiciones: range | np.ndarray, bloque: int, ordenar: int, descendente: bool
) -> str:
    inicio = bloque * COLUMNAS_POR_BLOQUE
    datos = ds.datos_originales.iloc[posiciones, inicio : inicio + COLUMNAS_POR_BLOQUE]
    numericas = {v.nombre for v in ds.variables if v.tipo_final is TipoVariable.NUMERICA}
    cabeceras = []
    alineacion = []
    for i, (nombre, dtype) in enumerate(datos.dtypes.items()):
        es_numero = nombre in numericas or (
            pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
        )
        clase = ' class="ae-muestra-numero"' if es_numero else ""
        alineacion.append(clase)
        orden = ""
        if inicio + i == ordenar:
            orden = ' aria-sort="descending"' if descendente else ' aria-sort="ascending"'
        rotulo = escape(str(nombre)).replace("_", "_<wbr>").replace("-", "-<wbr>")
        cabeceras.append(f'<th scope="col"{clase}{orden}>{rotulo}</th>')
    filas = []
    for origen, valores in zip(posiciones, datos.itertuples(index=False, name=None), strict=True):
        celdas = "".join(
            f"<td{clase}>{_celda(valor)}</td>"
            for clase, valor in zip(alineacion, valores, strict=True)
        )
        filas.append(f'<tr><th scope="row">{origen + 1}</th>{celdas}</tr>')
    ancho = max(2.8, len(str(ds.filas_originales)) * 0.48 + 1.1)
    return (
        '<div class="ae-muestra-hoja" role="region" aria-label="Filas originales" '
        f'tabindex="0" style="--ae-ancho-fila:{ancho:.2f}rem">'
        '<table aria-label="Datos originales"><thead><tr><th scope="col">Fila</th>'
        + "".join(cabeceras)
        + "</tr></thead><tbody>"
        + "".join(filas)
        + "</tbody></table></div>"
    )


def _ir_a(clave: str, pagina: int) -> None:
    st.session_state[clave] = pagina


@st.fragment
def mostrar_muestra(ds: Dataset) -> None:
    """Consulta los registros antes de la limpieza, conservando el número de fila de origen."""
    st.html(Path(__file__).with_name("muestra.css"))
    datos = ds.datos_originales
    if datos.empty:
        st.caption("El conjunto no contiene filas para mostrar.")
        return
    clave = f"muestra-{ds.nombre}"
    clave_pagina = f"{clave}-pagina"
    with st.container(key="muestra-datos"):
        with st.container(key="muestra-herramientas", horizontal=True, vertical_alignment="center"):
            busqueda = st.text_input(
                "Buscar en las filas",
                key=f"{clave}-buscar",
                placeholder="Buscar en las filas",
                type="search",
                live="400ms",
                persist_state="page",
                label_visibility="collapsed",
                on_change=_ir_a,
                args=(clave_pagina, 1),
            )
            opciones = st.popover("Opciones", icon=":material/tune:", key="muestra-opciones")
            with opciones:
                clave_orden = f"{clave}-orden"
                if st.session_state.get(clave_orden, -1) not in range(-1, len(datos.columns)):
                    st.session_state[clave_orden] = -1
                ordenar = st.selectbox(
                    "Ordenar por",
                    range(-1, len(datos.columns)),
                    format_func=lambda i: "Orden original" if i == -1 else str(datos.columns[i]),
                    key=clave_orden,
                    persist_state="page",
                    on_change=_ir_a,
                    args=(clave_pagina, 1),
                )
                descendente = False
                if ordenar >= 0:
                    sentido = st.segmented_control(
                        "Sentido del orden",
                        ["Ascendente", "Descendente"],
                        default="Ascendente",
                        required=True,
                        key=f"{clave}-sentido",
                        persist_state="page",
                        on_change=_ir_a,
                        args=(clave_pagina, 1),
                    )
                    descendente = sentido == "Descendente"
                bloque = 0
                if len(datos.columns) > COLUMNAS_POR_BLOQUE:
                    bloques = range(ceil(len(datos.columns) / COLUMNAS_POR_BLOQUE))
                    clave_bloque = f"{clave}-columnas"
                    if st.session_state.get(clave_bloque, 0) not in bloques:
                        st.session_state[clave_bloque] = 0
                    bloque = st.selectbox(
                        "Columnas visibles",
                        bloques,
                        format_func=lambda i: (
                            f"{i * COLUMNAS_POR_BLOQUE + 1}–"
                            f"{min((i + 1) * COLUMNAS_POR_BLOQUE, len(datos.columns))}"
                        ),
                        key=clave_bloque,
                        persist_state="page",
                    )

        posiciones = _posiciones(ds, busqueda, ordenar, descendente)
        paginas = max(1, ceil(len(posiciones) / FILAS_POR_PAGINA))
        pagina = min(st.session_state.get(clave_pagina, 1), paginas)
        with opciones:
            if paginas > 1:
                if st.session_state.get(clave_pagina, 1) != pagina:
                    _ir_a(clave_pagina, pagina)
                pagina = st.number_input(
                    "Ir a la página",
                    min_value=1,
                    max_value=paginas,
                    step=1,
                    key=clave_pagina,
                    persist_state="page",
                )
            st.download_button(
                "Descargar datos originales en CSV",
                data=lambda: datos.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"{Path(ds.nombre).stem}.csv",
                mime="text/csv",
                icon=":material/download:",
                key=f"{clave}-descargar",
                on_click="ignore",
            )
        if not len(posiciones):
            st.html(
                '<p class="ae-muestra-sin-resultados" role="status">'
                "Ninguna fila coincide con la búsqueda.</p>"
            )
            return
        inicio = (pagina - 1) * FILAS_POR_PAGINA
        visibles = posiciones[inicio : inicio + FILAS_POR_PAGINA]
        st.html(_tabla(ds, visibles, bloque, ordenar, descendente))
        with st.container(
            key="muestra-pie",
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
        ):
            cantidad = f"{len(posiciones):,}".replace(",", ".")
            intervalo = (
                f"{inicio + 1}–{inicio + len(visibles)}" if len(visibles) > 1 else str(inicio + 1)
            )
            if busqueda:
                estado = (
                    "1 coincidencia"
                    if len(posiciones) == 1
                    else f"{intervalo} de {cantidad} coincidencias"
                )
            else:
                etiqueta = "Filas" if len(visibles) > 1 else "Fila"
                estado = f"{etiqueta} {intervalo} de {cantidad}"
            if ordenar >= 0:
                sentido = "descendente" if descendente else "ascendente"
                estado += f" · {escape(str(datos.columns[ordenar]))} ({sentido})"
            st.html(f'<p class="ae-muestra-rango" role="status">{estado}</p>', width="content")
            if paginas > 1:
                with st.container(
                    key="muestra-paginas", horizontal=True, width="content", gap="small"
                ):
                    st.button(
                        "Página anterior",
                        icon=":material/chevron_left:",
                        help="Página anterior",
                        key=f"{clave}-anterior",
                        disabled=pagina == 1,
                        on_click=_ir_a,
                        args=(clave_pagina, pagina - 1),
                    )
                    st.button(
                        "Página siguiente",
                        icon=":material/chevron_right:",
                        help="Página siguiente",
                        key=f"{clave}-siguiente",
                        disabled=pagina == paginas,
                        on_click=_ir_a,
                        args=(clave_pagina, pagina + 1),
                    )
