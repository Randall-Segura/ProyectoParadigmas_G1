"""Exploración del perfil de columnas, los registros originales y la limpieza aplicada."""

from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

from autoeda.app.inventario import mostrar_inventario
from autoeda.app.lectura_grafico import numero_legible
from autoeda.app.muestra import mostrar_muestra
from autoeda.modelos import Dataset, ResultadoDataset, Transformacion

ACCIONES = {
    "convertir_tipo": ("swap_horiz", "Conversión de tipo"),
    "eliminar_duplicados": ("difference", "Eliminación de duplicados"),
    "excluir_columna": ("view_column", "Exclusión de columnas"),
    "renombrar_columna": ("edit", "Cambio de encabezados"),
    "imputar_mediana": ("calculate", "Relleno para análisis multivariado"),
    "apilar": ("layers", "Unión de archivos"),
    "muestreo": ("filter_center_focus", "Muestreo para agrupamiento"),
}


def _cantidad(n: int, singular: str, plural: str) -> str:
    return f"{numero_legible(n)} {singular if n == 1 else plural}"


def _lista_pasos(pasos: list[Transformacion]) -> None:
    filas = []
    for paso in pasos:
        icono, titulo = ACCIONES[paso.accion]
        # En las conversiones el registro cuenta los valores presentes al procesar la columna.
        cantidad = ""
        if paso.accion == "convertir_tipo" and paso.filas_afectadas:
            cantidad = _cantidad(paso.filas_afectadas, "valor procesado", "valores procesados")
        filas.append(
            f'<li><span class="ae-icono" aria-hidden="true">{icono}</span>'
            f'<div class="ae-paso-cuerpo"><strong>{titulo}</strong>'
            f"<p>{escape(paso.detalle)}</p></div>"
            + (f'<span class="ae-paso-cantidad">{cantidad}</span>' if cantidad else "")
            + "</li>"
        )
    st.html('<ol class="ae-pasos" role="list">' + "".join(filas) + "</ol>")


def _limpieza(ds: Dataset) -> None:
    pasos = ds.registro_limpieza
    if not pasos:
        st.html(
            '<div class="ae-limpieza-vacia"><span class="ae-icono" aria-hidden="true">'
            "check_circle</span><p>No se aplicaron transformaciones a este conjunto.</p></div>"
        )
        return
    _lista_pasos(pasos[:12])
    if otros := pasos[12:]:
        with st.expander("Ver " + _cantidad(len(otros), "paso más", "pasos más")):
            _lista_pasos(otros)


def _encabezado(ds: Dataset, vista: str) -> tuple[str, str]:
    if vista == "Filas":
        filas = _cantidad(ds.filas_originales, "fila", "filas")
        columnas = _cantidad(len(ds.datos_originales.columns), "columna", "columnas")
        return "Vista previa", f"{filas} antes de la limpieza · {columnas}"
    if vista == "Limpieza":
        pasos = _cantidad(len(ds.registro_limpieza), "paso registrado", "pasos registrados")
        origen = _cantidad(ds.filas_originales, "fila", "filas")
        detalle = f"{pasos} · {origen} de origen"
        if ds.filas_limpias != ds.filas_originales:
            detalle += f" · {numero_legible(ds.filas_limpias)} tras la limpieza"
        return "Registro de limpieza", detalle
    columnas = _cantidad(len(ds.variables), "columna", "columnas")
    con_faltantes = sum(v.n_faltantes > 0 for v in ds.variables)
    filas = _cantidad(ds.filas_limpias, "fila", "filas")
    calidad = f"{numero_legible(con_faltantes)} con faltantes" if con_faltantes else "Sin faltantes"
    return "Columnas", f"{columnas} · {calidad} · {filas} tras la limpieza"


def pestana_datos(r: ResultadoDataset) -> None:
    ds = r.dataset
    st.html(Path(__file__).with_name("calidad.css"))
    with st.container(key="calidad"):
        with st.container(
            key="calidad-cabecera",
            horizontal=True,
            vertical_alignment="center",
            horizontal_alignment="distribute",
            gap="small",
        ):
            encabezado = st.empty()
            vista = st.segmented_control(
                "Vista de datos y calidad",
                ["Columnas", "Filas", "Limpieza"],
                required=True,
                default="Columnas",
                key="calidad-vista",
                persist_state="page",
                label_visibility="collapsed",
            )
            titulo, detalle = _encabezado(ds, vista)
            encabezado.html(
                f'<header class="ae-calidad-titulo"><h2>{titulo}</h2><p>{detalle}</p></header>'
            )
        if vista == "Columnas":
            mostrar_inventario(ds)
        elif vista == "Filas":
            mostrar_muestra(ds)
        else:
            _limpieza(ds)
