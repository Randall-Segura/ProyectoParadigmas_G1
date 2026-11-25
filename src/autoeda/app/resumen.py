"""Vista de conjunto del dataset activo en el dashboard."""

from __future__ import annotations

from html import escape

import streamlit as st

from autoeda.app.graficos import mostrar_grafico
from autoeda.modelos import CategoriaHallazgo, Dataset, Hallazgo, ResultadoDataset

CATEGORIAS = {
    CategoriaHallazgo.CALIDAD: "Calidad de datos",
    CategoriaHallazgo.DISTRIBUCION: "Distribución",
    CategoriaHallazgo.RELACION: "Relación entre variables",
    CategoriaHallazgo.TENDENCIA: "Tendencia temporal",
    CategoriaHallazgo.ATIPICO: "Valores atípicos",
    CategoriaHallazgo.GRUPO: "Agrupamiento",
}


def _entero(numero: int) -> str:
    return f"{numero:,}".replace(",", ".")


def _metricas(ds: Dataset) -> None:
    faltantes = sum(v.n_faltantes for v in ds.variables)
    celdas = ds.filas_limpias * len(ds.variables)
    porcentaje = f"{100 * faltantes / celdas:.1f} %".replace(".", ",") if celdas else "—"
    duplicados = sum(
        t.filas_afectadas for t in ds.registro_limpieza if t.accion == "eliminar_duplicados"
    )
    indicadores = [
        (
            "Filas de origen",
            _entero(ds.filas_originales),
            f"{_entero(ds.filas_limpias)} tras la limpieza",
        ),
        (
            "Variables",
            _entero(len(ds.variables)),
            f"{_entero(len(ds.variables_activas()))} en el análisis",
        ),
        ("Celdas faltantes", porcentaje, f"{_entero(faltantes)} de {_entero(celdas)} celdas"),
        ("Duplicados", _entero(duplicados), "Filas eliminadas"),
    ]
    celdas_html = "".join(
        f"<div><dt>{nombre}</dt><dd>{valor}</dd><dd class='detalle'>{detalle}</dd></div>"
        for nombre, valor, detalle in indicadores
    )
    st.html(f'<dl class="ae-metricas" aria-label="Perfil del conjunto">{celdas_html}</dl>')


def _lista_hallazgos(hallazgos: list[Hallazgo]) -> None:
    elementos = "".join(
        f'<li><span class="ae-categoria">{CATEGORIAS[h.categoria]}</span>'
        f"<p>{escape(h.texto)}</p></li>"
        for h in hallazgos
    )
    st.html(f'<ul class="ae-hallazgos">{elementos}</ul>')


def _hallazgos(hallazgos: list[Hallazgo]) -> None:
    st.html('<h3 class="ae-panel-titulo">Hallazgos principales</h3>')
    if not hallazgos:
        st.caption("No se encontraron hallazgos destacados en este conjunto.")
        return

    # Da espacio a temas distintos sin perder los demás ítems del resumen ejecutivo.
    por_categoria = {}
    for hallazgo in hallazgos:
        por_categoria.setdefault(hallazgo.categoria, hallazgo)
    destacados = list(por_categoria.values())[:3]
    restantes = [h for h in hallazgos if h not in destacados]
    espacios = 3 - len(destacados)
    _lista_hallazgos(destacados + restantes[:espacios])
    if otros := restantes[espacios:]:
        etiqueta = "Ver otro hallazgo" if len(otros) == 1 else f"Ver otros {len(otros)} hallazgos"
        with st.expander(etiqueta):
            _lista_hallazgos(otros)


def _pestana_resumen(r: ResultadoDataset) -> None:
    resumen = r.resumen_ejecutivo
    figuras = {f.id: f for f in r.figuras}
    principal = next((figuras[h.figura_id] for h in resumen if h.figura_id in figuras), None)
    if principal is None and r.figuras:
        principal = r.figuras[0]

    with st.container(key="resumen-contenido"):
        if principal is not None:
            grafico, hallazgos = st.columns([1.8, 1], gap="medium")
            with grafico:
                mostrar_grafico(r, principal, clave="resumen", opciones=figuras)
        else:
            hallazgos = st.container()
        with hallazgos, st.container(key="hallazgos-principales"):
            _hallazgos(resumen)

    _metricas(r.dataset)
    if r.avisos:
        with st.expander(f"Notas del análisis ({len(r.avisos)})"):
            for aviso in r.avisos:
                st.markdown(f"**{aviso.seccion}** · {aviso.mensaje}")
