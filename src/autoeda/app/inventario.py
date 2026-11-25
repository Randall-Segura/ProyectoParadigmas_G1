"""Perfil de las columnas del conjunto activo."""

from __future__ import annotations

import csv
import io
from html import escape
from pathlib import Path
from unicodedata import combining, normalize

import streamlit as st

from autoeda import config
from autoeda.app.lectura_grafico import numero_legible
from autoeda.modelos import Dataset, TipoVariable, Variable

_POR_PAGINA = 12
_ORDENES = ("Orden original", "Nombre (A–Z)", "Más faltantes", "Más valores únicos")
_ICONOS = {
    TipoVariable.NUMERICA: "tag",
    TipoVariable.CATEGORICA: "category",
    TipoVariable.TEMPORAL: "calendar_today",
    TipoVariable.LOGICA: "toggle_on",
    TipoVariable.IDENTIFICADOR: "fingerprint",
    TipoVariable.TEXTO: "notes",
}


def _texto_busqueda(texto: str) -> str:
    texto = normalize("NFD", texto.casefold().replace("_", " "))
    return " ".join("".join(c for c in texto if not combining(c)).split())


def _seleccionar(variables: list[Variable], buscar: str, orden: str) -> list[Variable]:
    consulta = _texto_busqueda(buscar)
    visibles = [v for v in variables if consulta in _texto_busqueda(v.nombre)]
    if orden == "Nombre (A–Z)":
        return sorted(visibles, key=lambda v: _texto_busqueda(v.nombre))
    if orden == "Más faltantes":
        return sorted(visibles, key=lambda v: v.n_faltantes, reverse=True)
    if orden == "Más valores únicos":
        return sorted(visibles, key=lambda v: v.n_unicos, reverse=True)
    return visibles


def _estado(v: Variable) -> tuple[str, str]:
    if v.excluida:
        return "Excluida", v.motivo_exclusion or ""
    if v.tipo_final is TipoVariable.NUMERICA and not v.apta_multivariado:
        limite = numero_legible(config.PCT_FALTANTES_MULTIVARIADO)
        return (
            "Uso parcial",
            f"Fuera del análisis multivariado por superar el {limite} % de faltantes.",
        )
    return "Analizada", ""


def _csv(variables: list[Variable]) -> bytes:
    salida = io.StringIO(newline="")
    tabla = csv.writer(salida)
    tabla.writerow(
        [
            "Variable",
            "Tipo detectado",
            "Tipo",
            "Valores únicos",
            "Celdas faltantes",
            "% faltantes",
            "Celdas rellenadas para análisis multivariado",
            "Estado",
            "Detalle del estado",
        ]
    )
    for v in variables:
        tabla.writerow(
            (
                v.nombre,
                v.tipo_detectado.etiqueta,
                v.tipo_final.etiqueta,
                v.n_unicos,
                v.n_faltantes,
                v.pct_faltantes,
                v.n_imputados,
                *_estado(v),
            )
        )
    return salida.getvalue().encode("utf-8-sig")


def _fila(v: Variable, filas: int) -> str:
    nombre = escape(v.nombre)
    estado, detalle = _estado(v)
    tipo = v.tipo_final.etiqueta
    if v.tipo_final is not v.tipo_detectado:
        tipo += f" · Ajustada desde {v.tipo_detectado.etiqueta.lower()}"
    icono = f'<span class="ae-icono inv-icono" aria-hidden="true">{_ICONOS[v.tipo_final]}</span>'
    identidad = (
        f'{icono}<span class="inv-identidad"><strong>{nombre}</strong><small>{tipo}</small></span>'
    )
    tono = "inv-incluida" if estado == "Analizada" else "inv-atencion"
    uso = f'<span class="inv-estado {tono}">{estado}</span>'
    if detalle:
        uso += f'<small class="inv-motivo">{escape(detalle)}</small>'
    unicos = numero_legible(v.n_unicos)
    rellenadas = numero_legible(v.n_imputados)
    detalle_movil = (
        '<dl class="inv-detalle"><dt>Valores únicos</dt>'
        f"<dd>{unicos}</dd><dt>Rellenadas para análisis multivariado</dt><dd>{rellenadas}</dd>"
        f"<dt>Estado</dt><dd>{uso}</dd></dl>"
    )
    resumen = identidad
    if estado != "Analizada":
        resumen = resumen.replace("</small>", f" · {estado}</small>")
    faltantes = "—" if not filas else f"{numero_legible(v.pct_faltantes)} %"
    cantidad = numero_legible(v.n_faltantes)
    medida = f'<span class="inv-medida">{faltantes}</span>'
    if not filas:
        medida += '<small class="inv-conteo">Sin filas</small>'
    if v.n_faltantes and filas:
        unidad = "celda" if v.n_faltantes == 1 else "celdas"
        medida += f'<small class="inv-conteo">{cantidad} {unidad}</small>'
        medida += f'<progress value="{v.n_faltantes}" max="{filas}" aria-hidden="true"></progress>'
    return (
        '<tr><th scope="row"><span class="inv-nombre inv-amplio">'
        f'{identidad}</span><details class="inv-compacto"><summary class="inv-nombre">{resumen}'
        f"</summary>{detalle_movil}</details></th>"
        f'<td class="inv-amplio inv-cifra">{unicos}</td>'
        f'<td class="inv-faltantes">{medida}</td>'
        f'<td class="inv-amplio inv-cifra">{rellenadas}</td>'
        f'<td class="inv-amplio">{uso}</td></tr>'
    )


def _poner_pagina(clave: str, pagina: int) -> None:
    st.session_state[clave] = pagina


@st.fragment
def mostrar_inventario(ds: Dataset) -> None:
    """Permite consultar y exportar el perfil sin volver a ejecutar el análisis."""
    st.html(Path(__file__).with_name("inventario.css"))
    with st.container(key="inventario"):
        clave = f"inventario-pagina-{ds.nombre}"
        with st.container(key="inventario-filtros", horizontal=True, vertical_alignment="center"):
            buscar = st.text_input(
                "Buscar columna",
                placeholder="Buscar",
                type="search",
                icon=":material/search:",
                live=True,
                label_visibility="collapsed",
                key=f"inventario-buscar-{ds.nombre}",
                persist_state="page",
                on_change=_poner_pagina,
                args=(clave, 1),
            )
            predeterminado = (
                "Más faltantes" if any(v.n_faltantes for v in ds.variables) else "Orden original"
            )
            orden = st.selectbox(
                "Ordenar columnas",
                _ORDENES,
                index=_ORDENES.index(predeterminado),
                width=188,
                label_visibility="collapsed",
                key=f"inventario-orden-{ds.nombre}",
                persist_state="page",
                on_change=_poner_pagina,
                args=(clave, 1),
            )
        visibles = _seleccionar(ds.variables, buscar or "", orden)
        if not visibles:
            mensaje = (
                "No hay columnas que coincidan con tu búsqueda." if buscar else "No hay columnas."
            )
            st.html(f'<p class="inv-sin-filas" role="status">{mensaje}</p>')
            return

        paginas = (len(visibles) + _POR_PAGINA - 1) // _POR_PAGINA
        pagina = min(st.session_state.get(clave, 1), paginas)
        inicio = (pagina - 1) * _POR_PAGINA
        fin = min(inicio + _POR_PAGINA, len(visibles))
        filas_html = "".join(_fila(v, ds.filas_limpias) for v in visibles[inicio:fin])
        st.html(
            '<div class="inv-marco"><table aria-label="Calidad por columna"><thead><tr>'
            '<th scope="col">Nombre</th>'
            '<th scope="col" class="inv-amplio inv-cifra">Valores únicos</th>'
            '<th scope="col" class="inv-faltantes">Faltantes</th>'
            '<th scope="col" class="inv-amplio inv-cifra">Rellenadas'
            " <small>en análisis multivariado</small></th>"
            '<th scope="col" class="inv-amplio">Estado</th></tr></thead>'
            f"<tbody>{filas_html}</tbody></table></div>"
        )
        with st.container(
            key="inventario-pie",
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
        ):
            st.download_button(
                "Descargar CSV",
                data=lambda: _csv(visibles),
                file_name=f"{Path(ds.nombre).stem}_columnas.csv",
                mime="text/csv",
                icon=":material/download:",
                type="tertiary",
                on_click="ignore",
                help="Descargar todas las columnas de la búsqueda en el orden actual.",
            )
            with st.container(
                horizontal=True, width="content", gap="small", vertical_alignment="center"
            ):
                if paginas > 1:
                    st.button(
                        "Anterior",
                        icon=":material/chevron_left:",
                        type="tertiary",
                        disabled=pagina == 1,
                        key=f"inventario-anterior-{ds.nombre}",
                        on_click=_poner_pagina,
                        args=(clave, pagina - 1),
                    )
                    st.html(
                        f'<span class="inv-rango" role="status">{inicio + 1}–{fin} de '
                        f"{numero_legible(len(visibles))}</span>",
                        width="content",
                    )
                    st.button(
                        "Siguiente",
                        icon=":material/chevron_right:",
                        type="tertiary",
                        icon_position="right",
                        disabled=pagina == paginas,
                        key=f"inventario-siguiente-{ds.nombre}",
                        on_click=_poner_pagina,
                        args=(clave, pagina + 1),
                    )
                elif buscar:
                    total = len(visibles)
                    coincidencias = "coincidencia" if total == 1 else "coincidencias"
                    st.html(
                        f'<span class="inv-rango" role="status">{total} {coincidencias}</span>',
                        width="content",
                    )
