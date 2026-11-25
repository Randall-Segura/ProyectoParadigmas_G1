"""Portada, biblioteca de ejemplos y navegación del estudio de datos."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import streamlit as st

RECURSOS = Path(__file__).with_name("assets")
CARPETA_EJEMPLOS = Path(__file__).with_name("ejemplos")
if not CARPETA_EJEMPLOS.is_dir():
    CARPETA_EJEMPLOS = Path(__file__).resolve().parents[3] / "datos" / "ejemplos"


@dataclass(frozen=True)
class Ejemplo:
    clave: str
    titulo: str
    descripcion: str
    archivos: tuple[str, ...]
    icono: str


BIBLIOTECA = (
    Ejemplo(
        "clientes",
        "Perfil de clientes",
        "Segmentación por edad, región e ingresos.",
        ("clientes.csv",),
        "group",
    ),
    Ejemplo(
        "consumo",
        "Consumo eléctrico",
        "Evolución del consumo por fecha y tarifa.",
        ("consumo_electrico.csv",),
        "bolt",
    ),
    Ejemplo(
        "ventas",
        "Ventas trimestrales",
        "Tres meses de ventas por producto y vendedor.",
        tuple(f"ventas_2026_0{i}.xlsx" for i in range(1, 4)),
        "bar_chart",
    ),
)


@cache
def _uri(nombre: str, formato: str = "image/png") -> str:
    datos = base64.b64encode((RECURSOS / nombre).read_bytes()).decode("ascii")
    return f"data:{formato};base64,{datos}"


def estilos() -> None:
    st.html(Path(__file__).with_name("dashboard.css"))


def _icono(nombre: str) -> str:
    return f'<span class="ae-icono" aria-hidden="true">{nombre}</span>'


def _ver_inicio() -> None:
    st.session_state.update(vista="inicio", navegacion_pendiente=True)


def _ver_analisis(coleccion: str) -> None:
    anterior = st.session_state.get("coleccion")
    st.session_state.update(vista="analisis", coleccion=coleccion, navegacion_pendiente=True)
    if anterior != coleccion:
        por_coleccion = st.session_state.setdefault("estado_colecciones", {})
        claves = ("dataset_activo", "pestana_activa", "apilados", "ajustes", "version_ajustes")
        previo = {k: st.session_state.pop(k) for k in claves if k in st.session_state}
        if anterior:
            por_coleccion[anterior] = previo
        st.session_state.update(por_coleccion.pop(coleccion, {}))


def _abrir_archivo(nombre: str) -> None:
    _ver_analisis("usuario")
    st.session_state.origen_elegido = nombre


def _importar(clave: str) -> None:
    subidos = st.session_state.get(clave, [])
    if not subidos:
        return
    archivos = dict(st.session_state.get("archivos_usuario", []))
    archivos.update((f.name, f.getvalue()) for f in subidos)
    st.session_state.archivos_usuario = list(archivos.items())
    _abrir_archivo(subidos[0].name)


def _selector_archivos(clave: str, *, directo: bool = False):
    archivos = st.file_uploader(
        "Importar archivos CSV o Excel",
        type=["csv", "xlsx", "xls"],
        accept_multiple_files=True,
        key=clave,
        label_visibility="collapsed",
        on_change=_importar if directo else None,
        args=(clave,) if directo else None,
    )
    script = Path(__file__).with_name("importacion.js").read_text(encoding="utf-8")
    st.html(
        f"<script>requestAnimationFrame(() => {{{script}}});</script>", unsafe_allow_javascript=True
    )
    return archivos


@st.dialog("Importar archivos")
def importar_archivos() -> None:
    st.write("Cada archivo CSV y cada hoja de Excel se analizan por separado.")
    subidos = _selector_archivos("seleccion_importar")
    limite = st.get_option("server.maxUploadSize")
    st.caption(f"CSV, XLSX y XLS · Hasta {limite} MB por archivo")
    if st.button("Analizar archivos", type="primary", disabled=not subidos, width="stretch"):
        _importar("seleccion_importar")
        st.rerun()


@st.dialog("Guía de uso", icon=":material/help:")
def _guia() -> None:
    st.markdown(
        "**Importar datos**\n\nSeleccioná uno o varios archivos CSV, XLS o XLSX. "
        "Cada hoja de Excel se analiza por separado. También podés abrir un conjunto "
        "de la biblioteca para probar el estudio.\n\n"
        "**Revisar el análisis**\n\nEl resumen reúne las métricas y los principales hallazgos. "
        "Usá las pestañas para examinar las variables, las relaciones y los valores atípicos. "
        "Desde Ajustes podés cambiar tipos de variable o excluir columnas.\n\n"
        "**Exportar el reporte**\n\nGuardá los resultados en HTML para abrirlos sin conexión. "
        "La opción PDF está disponible cuando se instala la extensión de exportación."
    )


def ejemplos_disponibles() -> tuple[Ejemplo, ...]:
    return tuple(e for e in BIBLIOTECA if all((CARPETA_EJEMPLOS / n).is_file() for n in e.archivos))


def archivos_activos(ejemplos: tuple[Ejemplo, ...]) -> list[tuple[str, bytes]]:
    coleccion = st.session_state.get("coleccion")
    if coleccion == "usuario":
        return st.session_state.get("archivos_usuario", [])
    ejemplo = next((e for e in ejemplos if e.clave == coleccion), None)
    return [(n, (CARPETA_EJEMPLOS / n).read_bytes()) for n in ejemplo.archivos] if ejemplo else []


def cabecera(*, inicio: bool) -> None:
    with st.container(
        key="barra",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        wrap=False,
    ):
        st.button(
            "autoeda.", key="marca", on_click=_ver_inicio, type="tertiary", help="Ir al estudio"
        )
        with st.container(
            horizontal=True,
            width="content",
            vertical_alignment="center",
            key="acciones-barra",
            wrap=False,
        ):
            if inicio:
                st.html(
                    f'<span class="ae-local">{_icono("laptop_mac")}Procesamiento local</span>',
                    width="content",
                )
            else:
                st.button(
                    "Estudio",
                    icon=":material/arrow_back:",
                    on_click=_ver_inicio,
                    key="volver",
                    type="tertiary",
                )
                if st.button(
                    "Importar", icon=":material/add:", key="importar-barra", type="tertiary"
                ):
                    importar_archivos()
            if st.button("Ayuda", icon=":material/help_outline:", key="ayuda", type="tertiary"):
                _guia()
    if st.session_state.pop("navegacion_pendiente", False):
        # Al abrir una fila en el móvil, enfoca la cabecera de la nueva vista.
        st.html(
            """<script>
            requestAnimationFrame(() => {
              const titulo = document.querySelector('[data-testid="stMain"] h1');
              titulo?.setAttribute("tabindex", "-1");
              titulo?.focus({preventScroll: true});
              document.querySelector('[data-testid="stMain"]')?.scrollTo(0, 0);
            });
        </script>""",
            unsafe_allow_javascript=True,
        )


def _fila_ejemplo(e: Ejemplo) -> None:
    tipo = Path(e.archivos[0]).suffix[1:].upper()
    formato = tipo if len(e.archivos) == 1 else f"{len(e.archivos)} × {tipo}"
    clave = f"abrir-{e.clave}"
    grafico = _uri(f"{e.clave}.png")
    st.html(f"<style>.st-key-{clave} button{{--miniatura:url('{grafico}');}}</style>")
    with st.container(key=f"fila-{e.clave}"):
        st.button(
            f"**{e.titulo}**  \n{e.descripcion}",
            icon=f":material/{e.icono}:",
            key=clave,
            type="tertiary",
            width="stretch",
            on_click=_ver_analisis,
            args=(e.clave,),
        )
        st.html(f'<span class="ae-formato" aria-hidden="true">{formato}</span>', width="content")


def _tamano(datos: bytes) -> str:
    if len(datos) < 1024:
        return f"{len(datos)} B"
    if len(datos) < 1024 * 1024:
        return f"{len(datos) / 1024:.1f} KiB".replace(".", ",")
    return f"{len(datos) / (1024 * 1024):.1f} MiB".replace(".", ",")


def _biblioteca(ejemplos: tuple[Ejemplo, ...]) -> None:
    propios = st.session_state.get("archivos_usuario", [])
    with st.container(key="biblioteca"):
        with st.container(
            key="biblioteca-titulo",
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
            wrap=True,
        ):
            st.html("<h2>Biblioteca</h2>", width="content")
            modo = st.segmented_control(
                "Mostrar en la biblioteca",
                ["Ejemplos", "Mis archivos"],
                default="Mis archivos"
                if propios and st.session_state.get("coleccion") == "usuario"
                else "Ejemplos",
                required=True,
                label_visibility="collapsed",
                key="modo-biblioteca",
            )
        if modo == "Ejemplos" and ejemplos:
            for ejemplo in ejemplos:
                _fila_ejemplo(ejemplo)
        elif modo == "Mis archivos" and propios:
            for i, (nombre, contenido) in enumerate(propios):
                with st.container(key=f"fila-archivo-{i}"):
                    # El nombre se muestra como texto literal, incluso si contiene Markdown.
                    literal = nombre.replace("\\", "\\\\").replace("`", "\\`")
                    for signo in "*_[]$~<>":
                        literal = literal.replace(signo, "\\" + signo)
                    st.button(
                        f"**{literal}**  \n{_tamano(contenido)}",
                        icon=":material/description:",
                        key=f"abrir-archivo-{i}",
                        type="tertiary",
                        width="stretch",
                        on_click=_abrir_archivo,
                        args=(nombre,),
                    )
        else:
            mensaje = (
                "Los archivos que importés en esta sesión aparecerán aquí."
                if modo == "Mis archivos"
                else "No hay ejemplos disponibles."
            )
            st.html(f'<p class="ae-vacio">{mensaje}</p>')


def bienvenida(ejemplos: tuple[Ejemplo, ...]) -> None:
    with st.container(key="portada"):
        st.html(
            '<div class="ae-introduccion"><h1>Estudio de datos<span>.</span></h1>'
            "<p>Explorá patrones y relaciones en tus archivos CSV o Excel.</p></div>"
            f'<img class="ae-vidrio" src="{_uri("estudio.webp", "image/webp")}" alt="">'
        )
        _selector_archivos("importar-inicio", directo=True)
    _biblioteca(ejemplos)
