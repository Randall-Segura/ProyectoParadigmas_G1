"""Explorador de gráficos y sus valores para las vistas del dashboard."""

from __future__ import annotations

from dataclasses import replace
from html import escape
from math import ceil
from numbers import Real

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from autoeda.app.lectura_grafico import (
    LecturaGrafico,
    fecha_legible,
    lectura_grafico,
    nombre_legible,
    numero_legible,
)
from autoeda.app.valores_grafico import tabla_grafico
from autoeda.hallazgos import id_figura_relacion
from autoeda.modelos import Figura, Relacion, ResultadoDataset, TipoRelacion, TipoVariable
from autoeda.visualizacion import CONFIG_GRAFICO, figura_temporal, figura_tendencia

VENTANAS = {
    "7 días": pd.DateOffset(days=7),
    "1 mes": pd.DateOffset(months=1),
    "6 meses": pd.DateOffset(months=6),
    "1 año": pd.DateOffset(years=1),
}


def _eje_temporal(
    resultado: ResultadoDataset, figura: Figura
) -> tuple[str, Relacion | None] | None:
    if figura.variable is not None and figura.id == f"var-{figura.variable}":
        if resultado.dataset.variable(figura.variable).tipo_final is TipoVariable.TEMPORAL:
            return figura.variable, None
    if figura.id.startswith("tend-") and resultado.relaciones:
        relaciones = [
            r
            for r in resultado.relaciones.relaciones
            if r.tipo is TipoRelacion.TEMPORAL
            and id_figura_relacion(r.tipo, r.variable_a, r.variable_b) == figura.id
        ]
        if len(relaciones) == 1:
            return relaciones[0].variable_a, relaciones[0]
    return None


def _ventana_temporal(
    resultado: ResultadoDataset, figura: Figura, lectura: LecturaGrafico, clave: str
) -> tuple[Figura, LecturaGrafico]:
    eje = _eje_temporal(resultado, figura)
    if eje is None:
        return figura, lectura
    fecha, relacion = eje
    columnas = [fecha, relacion.variable_b] if relacion else [fecha]
    datos = resultado.dataset.datos_limpios[columnas].dropna()
    if datos.empty:
        return figura, lectura

    fechas = datos[fecha]
    inicio, fin = fechas.min(), fechas.max()
    cortes = {
        nombre: fin.normalize() - periodo + pd.DateOffset(days=1)
        for nombre, periodo in VENTANAS.items()
    }
    periodos = [nombre for nombre, corte in cortes.items() if inicio < corte]
    if periodos:
        rango = st.segmented_control(
            "Período",
            [*periodos, "Todo"],
            default="Todo",
            required=True,
            key=f"periodo-{clave}",
            label_visibility="collapsed",
        )
        if rango in cortes:
            datos = datos.loc[fechas >= cortes[rango]]
            inicio = datos[fecha].min()
            filtrado = replace(resultado.dataset, datos_limpios=datos)
            figura = (
                figura_tendencia(filtrado, relacion)
                if relacion
                else figura_temporal(filtrado, fecha)
            )

    primera, ultima = fecha_legible(inicio), fecha_legible(fin)
    detalle = primera if primera == ultima else f"{primera} – {ultima}"
    if relacion:
        return figura, LecturaGrafico(
            lectura.titulo,
            f"Promedio de {nombre_legible(relacion.variable_b)}",
            numero_legible(datos[relacion.variable_b].mean()),
            detalle,
        )
    return figura, LecturaGrafico(
        lectura.titulo, "Registros con fecha", numero_legible(len(datos)), detalle
    )


def _celda(valor) -> str:
    if pd.isna(valor):
        return "—"
    if isinstance(valor, Real):
        return str(valor).replace(".", ",")
    return escape(str(valor))


def _valores(figura: Figura, titulo: str, clave: str) -> None:
    tabla = tabla_grafico(figura)
    if tabla.empty:
        st.caption("Sin valores para este gráfico.")
        return
    pagina = 1
    por_pagina = 8
    paginas = ceil(len(tabla) / por_pagina)
    lugar_tabla = st.container()
    if paginas > 1:
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            pagina = st.number_input(
                "Página de valores",
                min_value=1,
                max_value=paginas,
                step=1,
                key=f"pagina-{clave}",
                width=118,
                label_visibility="collapsed",
            )
            st.caption(f"Página {pagina} de {paginas}")
    parte = tabla.iloc[(pagina - 1) * por_pagina : pagina * por_pagina].copy()
    for columna in parte.select_dtypes(include=["datetime", "datetimetz"]):
        parte[columna] = parte[columna].map(fecha_legible)
    with lugar_tabla:
        cabeceras = "".join(f'<th scope="col">{escape(str(col))}</th>' for col in parte.columns)
        filas = "".join(
            "<tr>" + "".join(f"<td>{_celda(valor)}</td>" for valor in fila) + "</tr>"
            for fila in parte.itertuples(index=False, name=None)
        )
        st.html(
            '<div class="ae-tabla-grafico" tabindex="0" role="region" '
            f'aria-label="Valores de {escape(titulo)}">'
            f'<table aria-label="{escape(titulo)}"><thead><tr>{cabeceras}</tr></thead>'
            f"<tbody>{filas}</tbody></table></div>"
        )


def mostrar_grafico(
    resultado: ResultadoDataset,
    figura: Figura,
    *,
    clave: str,
    opciones: dict[str, Figura] | None = None,
) -> None:
    with st.container(key=f"visor-grafico-{clave}", border=True):
        with st.container(
            key=f"cabecera-visor-{clave}", horizontal=True, vertical_alignment="center"
        ):
            if opciones and len(opciones) > 1:
                ids = list(opciones)
                llave = f"grafico-resumen-{resultado.dataset.nombre}"
                if st.session_state.get(llave) not in opciones:
                    st.session_state.pop(llave, None)
                nombres = {
                    i: nombre_legible(f.titulo.removesuffix(" en el tiempo"))
                    for i, f in opciones.items()
                }
                with st.container(key="eleccion-figura"):
                    elegida = st.selectbox(
                        "Gráfico del resumen",
                        ids,
                        index=ids.index(figura.id),
                        format_func=nombres.__getitem__,
                        key=llave,
                        label_visibility="collapsed",
                    )
                    # El control nativo sigue manejando teclado y búsqueda. El rótulo
                    # admite varias líneas cuando el nombre no cabe en su campo de texto.
                    st.html(
                        '<div aria-hidden="true" class="ae-nombre-grafico">'
                        f"{escape(nombres[elegida])}</div>"
                    )
                figura = opciones[elegida]
            lectura = lectura_grafico(resultado, figura)
            if not opciones or len(opciones) == 1:
                st.html(f'<h3 class="ae-panel-titulo">{escape(lectura.titulo)}</h3>')
            vista = st.segmented_control(
                "Vista del gráfico",
                ["Gráfico", "Valores"],
                default="Gráfico",
                required=True,
                label_visibility="collapsed",
                key=f"vista-grafico-{clave}",
            )
        identidad = f"{clave}-{resultado.dataset.nombre}-{figura.id}"
        indicador = st.container()
        figura, lectura = _ventana_temporal(resultado, figura, lectura, identidad)
        with indicador:
            st.html(
                f'<div class="ae-lectura"><span>{escape(lectura.etiqueta)}</span>'
                f"<strong>{escape(lectura.valor)}</strong><small>{escape(lectura.detalle)}</small></div>"
            )
        if vista == "Valores":
            rango = st.session_state.get(f"periodo-{identidad}", "Todo")
            _valores(figura, lectura.titulo, f"{identidad}-{rango}")
        else:
            grafico = go.Figure(figura.figura)
            grafico.update_layout(title_text=None, margin_t=24)
            if _eje_temporal(resultado, figura):
                grafico.update_xaxes(title_text=None)
                grafico.update_yaxes(title_text=None)
                if len(grafico.data) > 1:
                    grafico.data[0].name = "Promedio del período"
            altura = grafico.layout.height or 310
            st.plotly_chart(
                grafico,
                theme=None,
                key=f"trazo-{identidad}",
                height=altura,
                width="stretch",
                alt=f"{lectura.titulo}. {lectura.etiqueta}: {lectura.valor}. {lectura.detalle}.",
                config={
                    **CONFIG_GRAFICO,
                    "displayModeBar": "hover",
                    "modeBarButtonsToRemove": [
                        "select2d",
                        "lasso2d",
                        "zoomIn2d",
                        "zoomOut2d",
                        "autoScale2d",
                    ],
                    "toImageButtonOptions": {"filename": lectura.titulo},
                },
            )
