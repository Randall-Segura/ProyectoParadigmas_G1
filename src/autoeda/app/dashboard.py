"""Dashboard local.

Ejecutar con ``uv run autoeda dashboard`` o ``uv run streamlit run src/autoeda/app/dashboard.py``.
"""

from __future__ import annotations

import io
import tempfile
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from autoeda import config
from autoeda.app.calidad import pestana_datos
from autoeda.app.estudio import (
    archivos_activos,
    bienvenida,
    cabecera,
    ejemplos_disponibles,
    estilos,
    importar_archivos,
)
from autoeda.app.graficos import mostrar_grafico
from autoeda.app.lectura_grafico import nombre_legible
from autoeda.app.resumen import _pestana_resumen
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
    """Almacena el análisis y las figuras para las vistas y la exportación."""
    archivo = io.BytesIO(contenido)
    archivo.name = nombre
    return analizar(archivo, _desde_clave(clave_ajustes))


def _pertenece(dataset: str, archivo: str) -> bool:
    return dataset == archivo or dataset.startswith(f"{archivo} › ")


def _analizar_archivos(archivos: list[tuple[str, bytes]]) -> tuple[list[ResultadoDataset], list]:
    ajustes: dict[str, Ajustes] = st.session_state.setdefault("ajustes", {})
    resultados, errores = [], []
    for nombre, contenido in archivos:
        propios = {d: a for d, a in ajustes.items() if _pertenece(d, nombre)}
        with st.spinner(f"Analizando {nombre}…"):
            try:
                r = _analizar_archivo(nombre, contenido, _clave_ajustes(propios))
            except ValueError as e:
                st.error(f"Ajustes no válidos para {nombre}: {e}")
                versiones = st.session_state.setdefault("version_ajustes", {})
                for d in propios:
                    ajustes.pop(d, None)
                    versiones[d] = versiones.get(d, 0) + 1
                r = _analizar_archivo(nombre, contenido, ())
        resultados.extend(r.resultados)
        errores.extend(r.errores_archivo)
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
    """Comparte el resultado y sus gráficos entre las vistas del conjunto apilado."""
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
        if st.button(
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


# --- Controles del análisis ---------------------------------------------------------------


def _panel_ajustes(r: ResultadoDataset) -> None:
    ds = r.dataset
    ajustes: dict[str, Ajustes] = st.session_state["ajustes"]
    actual = ajustes.get(ds.nombre, Ajustes())
    # Clave versionada: al restablecer se crean widgets nuevos con sus valores por defecto.
    versiones: dict[str, int] = st.session_state.setdefault("version_ajustes", {})
    sufijo = f"{ds.nombre}-{versiones.get(ds.nombre, 0)}"

    with st.container(key="ajustes-campos"):
        st.subheader("Ajustes avanzados")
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
            try:
                nuevo.validar(list(ds.datos_originales.columns), ds.filas_originales)
            except ValueError as error:
                st.error(str(error))
            else:
                ajustes[ds.nombre] = nuevo
                st.rerun()

        if st.button("Restablecer automático", disabled=actual.vacio, key=f"reset-{sufijo}"):
            ajustes.pop(ds.nombre, None)
            versiones[ds.nombre] = versiones.get(ds.nombre, 0) + 1
            st.rerun()


def _panel_exportar(resultados: list[ResultadoDataset], errores: list) -> None:
    """Cada descarga se prepara al pulsarla, con los datos de la vista actual."""
    if len(resultados) > 1:
        st.caption(f"El reporte incluye los {len(resultados)} conjuntos analizados.")
    analisis = ResultadoAnalisis(
        resultados=resultados, errores_archivo=errores, version=version_paquete()
    )

    def como_pdf() -> bytes:
        with tempfile.TemporaryDirectory() as carpeta:
            return exportar_pdf(analisis, Path(carpeta) / "reporte.pdf").read_bytes()

    st.download_button(
        "Descargar HTML",
        data=lambda: generar_html(analisis),
        file_name="reporte_autoeda.html",
        mime="text/html",
        icon=":material/download:",
        on_click="ignore",
        width="stretch",
    )
    disponible = pdf_disponible()
    st.download_button(
        "Descargar PDF",
        data=como_pdf,
        file_name="reporte_autoeda.pdf",
        mime="application/pdf",
        icon=":material/download:",
        disabled=not disponible,
        help=None if disponible else INSTRUCCIONES,
        on_click="ignore",
        width="stretch",
    )


# --- Pestañas -----------------------------------------------------------------------------


def _hallazgos_de(r: ResultadoDataset, figura_id: str) -> list[str]:
    return [h.texto for h in r.hallazgos if h.figura_id == figura_id]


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
    nombre = st.selectbox(
        "Variable",
        [v.nombre for v in activas],
        format_func=nombre_legible,
        key=f"variable-activa-{r.dataset.nombre}",
        width=380,
    )
    variable = r.dataset.variable(nombre)
    figura = r.figura(f"var-{nombre}")
    if figura:
        principal, detalle = st.columns([1.8, 1], gap="medium")
        with principal:
            mostrar_grafico(r, figura, clave="variable")
    else:
        detalle = st.container()
    with detalle:
        st.subheader("Estadísticas")
        st.dataframe(_tabla_estadisticas(variable.estadisticas), hide_index=True, width="stretch")
        for texto in _hallazgos_de(r, f"var-{nombre}"):
            st.write(texto)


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
    mostrar_grafico(r, figura, clave=f"detalle-{figura_id}")
    for texto in _hallazgos_de(r, figura_id):
        st.caption(texto)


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


def _quitar_archivo(nombre: str) -> None:
    restantes = [(n, b) for n, b in st.session_state.archivos_usuario if n != nombre]
    st.session_state.archivos_usuario = restantes
    if not restantes:
        st.session_state.vista = "inicio"


def _resultados(archivos: list[tuple[str, bytes]], titulo: str) -> None:
    st.html(Path(__file__).with_name("resumen.css"))
    usuario = st.session_state.coleccion == "usuario"
    titulo = archivos[0][0] if usuario and len(archivos) == 1 else titulo
    if len(archivos) == 1:
        origen = "Archivo importado" if usuario else f"Ejemplo · {archivos[0][0]}"
    else:
        origen = f"{len(archivos)} archivos " + ("importados" if usuario else "de ejemplo")

    with st.container(
        key="resultado-cabecera",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        gap="small",
    ):
        st.html(
            f'<div class="ae-resultado-titulo"><h1>{escape(titulo)}</h1>'
            f"<p>{escape(origen)}</p></div>",
            width="content",
        )
        acciones = st.container(key="resultado-acciones", horizontal=True, width="content")
        archivos_panel = acciones.popover("Archivos")
    resultados, errores = _analizar_archivos(archivos)
    with archivos_panel:
        st.subheader("Archivos de origen")
        for nombre, contenido in archivos:
            kb = f"{len(contenido) / 1024:.1f}".replace(".", ",")
            st.html(
                f'<div class="ae-archivo-fuente"><strong>{escape(nombre)}</strong>'
                f"<span>{kb} KiB</span></div>"
            )
            if usuario:
                st.button(
                    "Quitar archivo",
                    icon=":material/remove_circle_outline:",
                    type="tertiary",
                    key=f"quitar-{nombre}",
                    on_click=_quitar_archivo,
                    args=(nombre,),
                )
        resultados.extend(_resultados_apilados(archivos, st.session_state["ajustes"]))

    nombres = [r.dataset.nombre for r in resultados]
    elegido = st.session_state.pop("origen_elegido", None)
    preferido = next((n for n in nombres if elegido and _pertenece(n, elegido)), None)
    if preferido:
        st.session_state.dataset_activo = preferido
    elif st.session_state.get("dataset_activo") not in nombres:
        st.session_state.pop("dataset_activo", None)

    for error in errores:
        st.error(f"**{error.dataset}** · {error.mensaje}")
    if not nombres:
        st.info("Ninguno de los archivos se pudo analizar.")
        if st.button("Importar otros archivos", icon=":material/upload:"):
            importar_archivos()
        return

    if len(nombres) > 1:
        with st.container(key="selector-dataset"):
            activo = st.selectbox("Conjunto de datos", nombres, key="dataset_activo", width=440)
    else:
        activo = nombres[0]

    r = resultados[nombres.index(activo)]
    with acciones.popover("Ajustes"):
        _panel_ajustes(r)
    with acciones.popover("Exportar", type="primary"):
        _panel_exportar(resultados, errores)

    secciones = {
        "Resumen": _pestana_resumen,
        "Datos y calidad": pestana_datos,
        "Variables": _pestana_variables,
        "Relaciones": _pestana_relaciones,
        "Atípicos": _pestana_atipicos,
        "Grupos": _pestana_grupos,
    }
    pestanas = st.tabs(list(secciones), key="pestana_activa", on_change="rerun")
    for pestana, mostrar in zip(pestanas, secciones.values(), strict=True):
        if pestana.open:
            with pestana:
                mostrar(r)


def main() -> None:
    """Dibuja la página completa del dashboard."""
    st.set_page_config(
        page_title="autoeda · Estudio de datos",
        page_icon=":material/bar_chart:",
        layout="wide",
    )
    estilos()
    ejemplos = ejemplos_disponibles()
    archivos = archivos_activos(ejemplos) if st.session_state.get("vista") == "analisis" else []
    cabecera(inicio=not archivos)
    if archivos:
        titulo = next(
            (e.titulo for e in ejemplos if e.clave == st.session_state.coleccion), "Mis archivos"
        )
        _resultados(archivos, titulo)
    else:
        bienvenida(ejemplos)


main()
