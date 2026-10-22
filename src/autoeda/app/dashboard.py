"""Dashboard local.

Ejecutar con ``uv run autoeda dashboard`` o ``uv run streamlit run src/autoeda/app/dashboard.py``.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from autoeda import config
from autoeda.hallazgos import id_figura_grupos, id_figura_relacion, variables_con_atipicos
from autoeda.modelos import (
    Ajustes,
    EstadisticasCategoricas,
    EstadisticasNumericas,
    EstadisticasTemporales,
    MetodoAtipico,
    ResultadoAnalisis,
    ResultadoDataset,
    TipoRelacion,
    TipoVariable,
)
from autoeda.pipeline import (
    analizar,
    analizar_apilados,
    detectar_grupos_apilables,
    version_paquete,
)
from autoeda.relaciones import relevantes
from autoeda.reporte.html import generar_html
from autoeda.reporte.pdf import INSTRUCCIONES, exportar_pdf, pdf_disponible

CARPETA_EJEMPLOS = Path(__file__).resolve().parents[3] / "datos" / "ejemplos"
TIPOS = list(TipoVariable)
ETIQUETA_A_TIPO = {t.etiqueta: t for t in TIPOS}


# --- Estado y análisis --------------------------------------------------------------------


def _clave_ajustes(ajustes: dict[str, Ajustes]) -> tuple:
    """Representación hashable de los ajustes para la caché."""
    return tuple(
        sorted(
            (
                nombre,
                tuple(sorted((c, t.value) for c, t in a.tipos_forzados.items())),
                tuple(sorted(a.columnas_excluidas)),
                a.k_grupos,
            )
            for nombre, a in ajustes.items()
        )
    )


def _desde_clave(clave: tuple) -> dict[str, Ajustes]:
    return {
        nombre: Ajustes(
            tipos_forzados={c: TipoVariable(t) for c, t in tipos},
            columnas_excluidas=frozenset(excluidas),
            k_grupos=k,
        )
        for nombre, tipos, excluidas, k in clave
    }


@st.cache_data(show_spinner=False, max_entries=64)
def _analizar_archivo(nombre: str, contenido: bytes, clave_ajustes: tuple) -> ResultadoAnalisis:
    archivo = io.BytesIO(contenido)
    archivo.name = nombre
    return analizar(archivo, _desde_clave(clave_ajustes))


def _pertenece(dataset: str, archivo: str) -> bool:
    return dataset == archivo or dataset.startswith(f"{archivo} › ")


def _analizar_todo(archivos: list[tuple[str, bytes]]) -> tuple[list[ResultadoDataset], list]:
    ajustes: dict[str, Ajustes] = st.session_state.setdefault("ajustes", {})
    resultados, errores = [], []
    for nombre, contenido in archivos:
        propios = {d: a for d, a in ajustes.items() if _pertenece(d, nombre)}
        with st.spinner(f"Analizando {nombre}…"):
            try:
                r = _analizar_archivo(nombre, contenido, _clave_ajustes(propios))
            except ValueError as e:
                st.error(f"Ajustes no válidos para {nombre}: {e}")
                for d in propios:
                    ajustes.pop(d, None)
                r = _analizar_archivo(nombre, contenido, ())
        resultados.extend(r.resultados)
        errores.extend(r.errores_archivo)
    resultados.extend(_resultados_apilados(archivos, ajustes))
    return resultados, errores


def _como_archivos(archivos: tuple[tuple[str, bytes], ...]) -> list[io.BytesIO]:
    salida = []
    for nombre, contenido in archivos:
        archivo = io.BytesIO(contenido)
        archivo.name = nombre
        salida.append(archivo)
    return salida


@st.cache_data(show_spinner=False, max_entries=16)
def _apilables(archivos: tuple[tuple[str, bytes], ...]) -> list[list[str]]:
    return detectar_grupos_apilables(_como_archivos(archivos))


@st.cache_data(show_spinner=False, max_entries=16)
def _analizar_apilados(
    archivos: tuple[tuple[str, bytes], ...], grupos: tuple[tuple[str, ...], ...], clave: tuple
) -> list[ResultadoDataset]:
    return analizar_apilados(_como_archivos(archivos), grupos, _desde_clave(clave))


def _resultados_apilados(
    archivos: list[tuple[str, bytes]], ajustes: dict[str, Ajustes]
) -> list[ResultadoDataset]:
    """Ofrece apilar los archivos con mismas columnas y analiza los apilados elegidos."""
    if len(archivos) < 2:
        return []
    clave_archivos = tuple(archivos)
    grupos_posibles = _apilables(clave_archivos)
    elegidos: list[tuple[str, ...]] = [
        g for g in st.session_state.get("apilados", []) if list(g) in grupos_posibles
    ]
    for grupo in grupos_posibles:
        if tuple(grupo) in elegidos:
            continue
        if st.sidebar.button(
            f"Apilar {len(grupo)} archivos (mismas columnas)",
            help="Une: " + ", ".join(grupo),
            key=f"apilar-{'|'.join(grupo)}",
            width="stretch",
        ):
            st.session_state["apilados"] = [*elegidos, tuple(grupo)]
            st.rerun()
    if not elegidos:
        return []
    propios = {d: a for d, a in ajustes.items() if d.startswith("Apilado (")}
    with st.spinner("Analizando datasets apilados…"):
        return _analizar_apilados(clave_archivos, tuple(elegidos), _clave_ajustes(propios))


# --- Barra lateral ------------------------------------------------------------------------


def _archivos_cargados() -> list[tuple[str, bytes]]:
    st.sidebar.header("1. Cargar archivos")
    subidos = st.sidebar.file_uploader(
        "CSV o Excel (uno o varios)", type=["csv", "xlsx", "xls"], accept_multiple_files=True
    )
    if subidos:
        st.session_state.pop("ejemplos", None)
        return [(f.name, f.getvalue()) for f in subidos]
    return st.session_state.get("ejemplos", [])


def _panel_ajustes(r: ResultadoDataset) -> None:
    ds = r.dataset
    ajustes: dict[str, Ajustes] = st.session_state["ajustes"]
    actual = ajustes.get(ds.nombre, Ajustes())
    # Clave versionada: al restablecer se crean widgets nuevos con sus valores por defecto.
    versiones: dict[str, int] = st.session_state.setdefault("version_ajustes", {})
    sufijo = f"{ds.nombre}-{versiones.get(ds.nombre, 0)}"

    with st.sidebar.expander("3. Ajustes (opcional)", expanded=False):
        st.caption("El análisis es automático. Estos controles solo corrigen casos puntuales.")
        tabla = pd.DataFrame(
            {
                "Columna": [v.nombre for v in ds.variables],
                "Tipo": [v.tipo_final.etiqueta for v in ds.variables],
            }
        )
        editada = st.data_editor(
            tabla,
            hide_index=True,
            width="stretch",
            key=f"tipos-{sufijo}",
            disabled=["Columna"],
            column_config={
                "Tipo": st.column_config.SelectboxColumn(
                    "Tipo", options=[t.etiqueta for t in TIPOS], required=True
                )
            },
        )
        excluidas = st.multiselect(
            "Columnas a excluir",
            [v.nombre for v in ds.variables],
            default=sorted(actual.columnas_excluidas),
            key=f"excluir-{sufijo}",
            placeholder="Elija columnas",
        )
        maximo_k = min(config.K_MAX, ds.filas_limpias // 10)
        opciones_k = ["Automático", *range(config.K_MIN, maximo_k + 1)]
        k_elegido = st.selectbox(
            "Número de grupos K-means",
            opciones_k,
            index=opciones_k.index(actual.k_grupos) if actual.k_grupos in opciones_k else 0,
            key=f"k-{sufijo}",
        )

        detectados = {v.nombre: v.tipo_detectado for v in ds.variables}
        forzados = {
            fila.Columna: ETIQUETA_A_TIPO[fila.Tipo]
            for fila in editada.itertuples()
            if ETIQUETA_A_TIPO[fila.Tipo] is not detectados[fila.Columna]
        }
        nuevo = Ajustes(
            tipos_forzados=forzados,
            columnas_excluidas=frozenset(excluidas),
            k_grupos=None if k_elegido == "Automático" else int(k_elegido),
        )
        if _clave_ajustes({ds.nombre: nuevo}) != _clave_ajustes({ds.nombre: actual}):
            ajustes[ds.nombre] = nuevo
            st.rerun()

        if st.button("Restablecer automático", disabled=actual.vacio, key=f"reset-{sufijo}"):
            ajustes.pop(ds.nombre, None)
            versiones[ds.nombre] = versiones.get(ds.nombre, 0) + 1
            st.rerun()


def _panel_exportar(resultados: list[ResultadoDataset], errores: list) -> None:
    """Genera el reporte bajo demanda (es pesado) y ofrece descargarlo."""
    st.sidebar.header("4. Exportar")
    firma = (
        tuple(r.dataset.nombre for r in resultados),
        _clave_ajustes(st.session_state.get("ajustes", {})),
    )
    if st.session_state.get("reporte_firma") != firma:
        st.session_state.pop("reporte_html", None)
        st.session_state.pop("reporte_pdf", None)
        st.session_state["reporte_firma"] = firma

    def _analisis() -> ResultadoAnalisis:
        return ResultadoAnalisis(
            resultados=resultados, errores_archivo=errores, version=version_paquete()
        )

    if "reporte_html" not in st.session_state:
        if st.sidebar.button("Generar reporte HTML", width="stretch"):
            with st.spinner("Generando reporte…"):
                st.session_state["reporte_html"] = generar_html(_analisis()).encode("utf-8")
            st.rerun()
    else:
        st.sidebar.download_button(
            "Descargar reporte HTML",
            st.session_state["reporte_html"],
            file_name="reporte_autoeda.html",
            mime="text/html",
            width="stretch",
        )

    disponible = pdf_disponible()
    if "reporte_pdf" in st.session_state:
        st.sidebar.download_button(
            "Descargar PDF",
            st.session_state["reporte_pdf"],
            file_name="reporte_autoeda.pdf",
            mime="application/pdf",
            width="stretch",
        )
    elif st.sidebar.button(
        "Generar PDF",
        disabled=not disponible,
        help=None if disponible else INSTRUCCIONES,
        width="stretch",
    ):
        with st.spinner("Generando PDF…"), tempfile.TemporaryDirectory() as carpeta:
            ruta = exportar_pdf(_analisis(), Path(carpeta) / "reporte.pdf")
            st.session_state["reporte_pdf"] = ruta.read_bytes()
        st.rerun()


# --- Pestañas -----------------------------------------------------------------------------


def _hallazgos_de(r: ResultadoDataset, figura_id: str) -> list[str]:
    return [h.texto for h in r.hallazgos if h.figura_id == figura_id]


def _pestana_resumen(r: ResultadoDataset) -> None:
    ds = r.dataset
    duplicados = next(
        (t.filas_afectadas for t in ds.registro_limpieza if t.accion == "eliminar_duplicados"), 0
    )
    celdas = ds.datos_limpios.size or 1
    pct_faltantes = ds.datos_limpios.isna().sum().sum() / celdas * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filas", f"{ds.filas_originales:,}".replace(",", "."))
    c2.metric("Columnas", len(ds.variables))
    c3.metric("Celdas faltantes", f"{pct_faltantes:.1f}%")
    c4.metric("Duplicados eliminados", duplicados)

    st.subheader("Resumen ejecutivo")
    if r.resumen_ejecutivo:
        st.markdown("\n".join(f"{i}. {h.texto}" for i, h in enumerate(r.resumen_ejecutivo, 1)))
    else:
        st.info("No se encontraron hallazgos destacados en este dataset.")
    for aviso in r.avisos:
        st.warning(f"**{aviso.seccion}:** {aviso.mensaje}")


def _estado_variable(v) -> str:
    if v.excluida:
        return f"Excluida: {v.motivo_exclusion}"
    if v.tipo_final is TipoVariable.NUMERICA and not v.apta_multivariado:
        return "Fuera de técnicas multivariadas (> 40% faltantes)"
    return "Analizada"


def _pestana_datos(r: ResultadoDataset) -> None:
    ds = r.dataset
    st.subheader("Variables")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Variable": v.nombre,
                    "Tipo": v.tipo_final.etiqueta
                    + ("" if v.tipo_final is v.tipo_detectado else " (ajustado)"),
                    "% faltantes": round(v.pct_faltantes, 1),
                    "Valores únicos": v.n_unicos,
                    "Celdas rellenadas": v.n_imputados,
                    "Estado": _estado_variable(v),
                }
                for v in ds.variables
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Registro de limpieza")
    if ds.registro_limpieza:
        st.markdown("\n".join(f"- {t.detalle}" for t in ds.registro_limpieza))
    else:
        st.write("No fue necesario aplicar transformaciones.")

    st.subheader("Vista previa (20 filas)")
    st.dataframe(ds.datos_originales.head(20), width="stretch")


def _tabla_estadisticas(e) -> pd.DataFrame:
    if isinstance(e, EstadisticasNumericas):
        filas = [
            ("Conteo", e.conteo),
            ("Media", e.media),
            ("Mediana", e.mediana),
            ("Desviación estándar", e.desviacion),
            ("Mínimo", e.minimo),
            ("Cuartil 1", e.q1),
            ("Cuartil 3", e.q3),
            ("Máximo", e.maximo),
            ("Asimetría", e.asimetria),
            ("Curtosis", e.curtosis),
        ]
        return pd.DataFrame(
            [(k, f"{v:,.2f}" if isinstance(v, float) else str(v)) for k, v in filas],
            columns=["Estadística", "Valor"],
        )
    if isinstance(e, EstadisticasCategoricas):
        return pd.DataFrame(
            [(c, n, f"{p:.1f}%") for c, n, p in e.frecuencias],
            columns=["Categoría", "Registros", "%"],
        )
    if isinstance(e, EstadisticasTemporales):
        return pd.DataFrame(
            [
                ("Desde", e.fecha_min.strftime("%d/%m/%Y")),
                ("Hasta", e.fecha_max.strftime("%d/%m/%Y")),
                ("Frecuencia aproximada", e.frecuencia_aprox),
            ],
            columns=["Estadística", "Valor"],
        )
    return pd.DataFrame()


def _pestana_variables(r: ResultadoDataset) -> None:
    activas = [v for v in r.dataset.variables_activas() if v.estadisticas is not None]
    if not activas:
        st.info("No hay variables analizables.")
        return
    for i, v in enumerate(activas):
        with st.expander(f"{v.nombre} — {v.tipo_final.etiqueta}", expanded=i < 2):
            for texto in _hallazgos_de(r, f"var-{v.nombre}"):
                st.markdown(f"**{texto}**")
            izquierda, derecha = st.columns([2, 3])
            izquierda.dataframe(
                _tabla_estadisticas(v.estadisticas), hide_index=True, width="stretch"
            )
            figura = r.figura(f"var-{v.nombre}")
            if figura:
                derecha.plotly_chart(figura.figura, width="stretch", key=f"fig-{v.nombre}")


NOMBRE_MEDIDA = {
    "pearson": "r de Pearson",
    "spearman": "ρ de Spearman",
    "eta2": "η² (varianza explicada)",
    "cramer_v": "V de Cramér",
    "spearman_tiempo": "ρ con el tiempo",
}


def _tabla_relaciones(relaciones: list) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Variable A": x.variable_a,
                "Variable B": x.variable_b,
                "Coeficiente": NOMBRE_MEDIDA[x.medida],
                "Valor": round(x.valor, 3),
                "Fuerza": x.fuerza.value,
                "p ajustado": f"{x.p_ajustado:.3g}",
                "Filas usadas": x.n_filas,
            }
            for x in relaciones
        ]
    )


def _figura_con_hallazgo(r: ResultadoDataset, figura_id: str) -> None:
    figura = r.figura(figura_id)
    if figura is None:
        return
    for texto in _hallazgos_de(r, figura_id):
        st.markdown(f"**{texto}**")
    st.plotly_chart(figura.figura, width="stretch", key=f"fig-{figura_id}")


def _pestana_relaciones(r: ResultadoDataset) -> None:
    rel = r.relaciones
    if rel is None:
        st.info("No se calcularon relaciones para este dataset.")
        return
    if rel.omitido_por:
        st.warning(rel.omitido_por)

    secciones = [
        (TipoRelacion.NUM_NUM, "Correlaciones entre variables numéricas"),
        (TipoRelacion.CAT_NUM, "Variables categóricas que explican variación en numéricas"),
        (TipoRelacion.CAT_CAT, "Asociación entre variables categóricas"),
        (TipoRelacion.TEMPORAL, "Tendencias en el tiempo"),
    ]
    if r.figura("mapa-calor"):
        st.subheader("Mapa de calor")
        _figura_con_hallazgo(r, "mapa-calor")

    for tipo, titulo in secciones:
        principales = relevantes(rel, tipo)
        st.subheader(titulo)
        if not principales:
            st.caption("No se encontraron relaciones relevantes de este tipo.")
            continue
        st.dataframe(_tabla_relaciones(principales), hide_index=True, width="stretch")
        if tipo is TipoRelacion.CAT_CAT:
            _figura_con_hallazgo(r, "cramer")
            continue
        for x in principales[: config.MAX_GRAFICOS_BIVARIADOS]:
            _figura_con_hallazgo(r, id_figura_relacion(tipo, x.variable_a, x.variable_b))


def _pestana_atipicos(r: ResultadoDataset) -> None:
    at = r.atipicos
    if at is None:
        st.info("No se detectaron atípicos para este dataset.")
        return
    if at.omitido_if_por:
        st.warning(at.omitido_if_por)

    st.subheader("Atípicos por variable y método")
    if at.por_variable:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Variable": variable,
                        **{
                            f"{m.value} (n)": metodos.get(m, (0, 0.0))[0]
                            for m in (MetodoAtipico.ZSCORE, MetodoAtipico.IQR)
                        },
                        **{
                            f"{m.value} (%)": round(metodos.get(m, (0, 0.0))[1], 1)
                            for m in (MetodoAtipico.ZSCORE, MetodoAtipico.IQR)
                        },
                    }
                    for variable, metodos in at.por_variable.items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("No hay variables numéricas para evaluar.")

    total = r.dataset.filas_limpias or 1
    for variable, _ in variables_con_atipicos(at, total)[: config.MAX_GRAFICOS_BIVARIADOS]:
        _figura_con_hallazgo(r, f"atip-{variable}")
    _figura_con_hallazgo(r, "atip-if")

    st.subheader("Registros atípicos")
    if not at.registros:
        st.caption("No se marcaron registros como atípicos.")
        return
    solo_alta = st.checkbox("Mostrar solo atípicos de alta confianza", key="solo-alta")
    registros = [a for a in at.registros if a.alta_confianza or not solo_alta]
    datos = r.dataset.datos_limpios
    tabla = pd.DataFrame(
        [
            {
                "Fila": a.indice_fila,
                "Alta confianza": "Sí" if a.alta_confianza else "No",
                "Métodos": ", ".join(sorted(m.value for m in a.metodos)),
                "Variables": ", ".join(a.variables) or "—",
                "Puntaje IF": None if a.puntaje_if is None else round(a.puntaje_if, 3),
            }
            for a in registros
        ]
    )
    if not tabla.empty:
        valores = datos.loc[tabla["Fila"]].reset_index(drop=True).astype("string")
        tabla = pd.concat([tabla, valores], axis=1)
    st.caption(f"{len(registros)} registros")
    st.dataframe(tabla, hide_index=True, width="stretch")


def _tarjeta_grupo(grupo) -> None:
    titulo = "Sin grupo (ruido)" if grupo.id == -1 else f"Grupo {grupo.id + 1}"
    with st.container(border=True):
        st.markdown(f"**{titulo}** · {grupo.tamano} registros ({grupo.porcentaje:.1f}%)")
        for variable, diferencia in grupo.perfil_numerico:
            nivel = "por encima" if diferencia > 0 else "por debajo"
            st.markdown(f"- {variable}: {abs(diferencia):.1f} desv. est. {nivel} del promedio")
        for variable, categoria, proporcion, lift in grupo.perfil_categorico:
            st.markdown(
                f"- {variable}: {proporcion * 100:.0f}% «{categoria}» ({lift:.1f}× el total)"
            )


def _pestana_grupos(r: ResultadoDataset) -> None:
    if not r.agrupamientos:
        aviso = next((a.mensaje for a in r.avisos if a.seccion == "Grupos"), None)
        st.info(aviso or "No se calcularon grupos para este dataset.")
        return
    ordenados = sorted(r.agrupamientos, key=lambda x: not x.principal)
    for resultado in ordenados:
        etiqueta = "Método principal" if resultado.principal else "Método alternativo"
        st.subheader(f"{etiqueta}: {resultado.metodo.value}")
        silhouette = "—" if resultado.silhouette is None else f"{resultado.silhouette:.3f}"
        parametros = ", ".join(f"{k} = {v}" for k, v in resultado.parametros.items())
        c1, c2 = st.columns(2)
        c1.metric("Grupos", len([g for g in resultado.grupos if g.id != -1]))
        c2.metric("Silhouette", silhouette)
        st.caption(
            f"Criterio: {resultado.criterio}. Parámetros: {parametros}. "
            f"Variables usadas: {', '.join(resultado.variables_usadas)}."
            + (" Ajustado sobre una muestra." if resultado.muestreado else "")
        )
        _figura_con_hallazgo(r, id_figura_grupos(resultado.metodo))
        columnas = st.columns(min(3, len(resultado.grupos)) or 1)
        for i, grupo in enumerate(resultado.grupos):
            with columnas[i % len(columnas)]:
                _tarjeta_grupo(grupo)


# --- Página -------------------------------------------------------------------------------


def _bienvenida() -> None:
    st.title("Análisis exploratorio automatizado")
    st.write(
        "Cargue uno o varios archivos **CSV** o **Excel** en la barra lateral. El sistema "
        "detecta los tipos de variables, limpia los datos y genera estadísticas, gráficos y "
        "hallazgos sin que tenga que configurar nada."
    )
    ejemplos = sorted(CARPETA_EJEMPLOS.glob("*.*")) if CARPETA_EJEMPLOS.exists() else []
    if ejemplos and st.button("Probar con los datos de ejemplo"):
        st.session_state["ejemplos"] = [(p.name, p.read_bytes()) for p in ejemplos]
        st.rerun()
    elif not ejemplos:
        st.caption("Para crear datos de ejemplo: `uv run python scripts/generar_ejemplos.py`")


def main() -> None:
    """Dibuja la página completa del dashboard."""
    st.set_page_config(page_title="autoeda — Análisis exploratorio", page_icon="📊", layout="wide")
    archivos = _archivos_cargados()
    if not archivos:
        _bienvenida()
        return

    resultados, errores = _analizar_todo(archivos)
    for error in errores:
        st.error(f"**{error.dataset}:** {error.mensaje}")
    if not resultados:
        st.info("Ninguno de los archivos pudo analizarse.")
        return

    st.sidebar.header("2. Dataset activo")
    nombres = [r.dataset.nombre for r in resultados]
    activo = st.sidebar.selectbox("Dataset", nombres, label_visibility="collapsed")
    r = resultados[nombres.index(activo)]
    _panel_ajustes(r)
    _panel_exportar(resultados, errores)

    st.title(r.dataset.nombre)
    resumen, datos, variables, relaciones, atipicos, grupos = st.tabs(
        ["Resumen", "Datos y calidad", "Variables", "Relaciones", "Atípicos", "Grupos"]
    )
    with resumen:
        _pestana_resumen(r)
    with datos:
        _pestana_datos(r)
    with variables:
        _pestana_variables(r)
    with relaciones:
        _pestana_relaciones(r)
    with atipicos:
        _pestana_atipicos(r)
    with grupos:
        _pestana_grupos(r)


main()
