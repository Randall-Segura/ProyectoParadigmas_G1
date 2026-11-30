"""Reporte HTML autocontenido.

El archivo incluye CSS y el JavaScript de Plotly una sola vez, sin recursos externos, de modo
que se abre sin conexión. Mismo ``ResultadoAnalisis`` ⇒ mismo HTML.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape
from plotly.io import to_html
from plotly.offline import get_plotlyjs

from autoeda import config
from autoeda.hallazgos import (
    id_figura_grupos,
    id_figura_relacion,
    lineas_perfil,
    nombre_legible,
    priorizar,
    variables_con_atipicos,
)
from autoeda.limpieza import columnas_excluidas_multivariado
from autoeda.modelos import (
    EstadisticasCategoricas,
    EstadisticasNumericas,
    EstadisticasTemporales,
    MetodoAtipico,
    ResultadoAnalisis,
    ResultadoDataset,
    TipoRelacion,
    TipoVariable,
)
from autoeda.relaciones import relevantes
from autoeda.visualizacion import CONFIG_GRAFICO

NOMBRE_MEDIDA = {
    "pearson": "r de Pearson",
    "spearman": "ρ de Spearman",
    "eta2": "η² (varianza explicada)",
    "cramer_v": "V de Cramér",
    "spearman_tiempo": "ρ con el tiempo",
}
TITULOS_RELACION = {
    TipoRelacion.NUM_NUM: "Correlaciones entre variables numéricas",
    TipoRelacion.CAT_NUM: "Variables categóricas que explican variación en numéricas",
    TipoRelacion.CAT_CAT: "Asociación entre variables categóricas",
    TipoRelacion.TEMPORAL: "Tendencias en el tiempo",
}
MAX_REGISTROS_ATIPICOS = 50
CONFIG_PLOTLY = {
    **CONFIG_GRAFICO,
    "responsive": True,
    "displayModeBar": "hover",
    "modeBarButtons": [["zoom2d", "pan2d", "resetScale2d", "toImage"]],
}

# Caracteres que no admiten los nombres de archivo. Quitarlos también impide que un encabezado
# cierre el <script> del gráfico: Plotly no escapa la configuración al incrustarla.
_NO_PERMITIDOS_EN_ARCHIVO = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def _nombre_descarga(titulo: str) -> str:
    """Nombre seguro para la imagen que descarga el botón del gráfico."""
    return " ".join(_NO_PERMITIDOS_EN_ARCHIVO.sub(" ", titulo).split()) or "grafico"


_entorno = Environment(
    loader=PackageLoader("autoeda", "reporte/plantillas"),
    autoescape=select_autoescape(["html", "j2"]),
    trim_blocks=True,
    lstrip_blocks=True,
)


def _num(valor: float, decimales: int = 2) -> str:
    return f"{valor:,.{decimales}f}"


def _valor_celda(valor: Any) -> str:
    """Valor de una celda para mostrar: Sí/No, fechas dd/mm/aaaa, números con 2 decimales."""
    if valor is None or valor is pd.NA or (isinstance(valor, float) and valor != valor):
        return ""
    if isinstance(valor, (bool, np.bool_)):
        return "Sí" if valor else "No"
    if isinstance(valor, pd.Timestamp):
        return valor.strftime("%d/%m/%Y") if valor == valor.normalize() else str(valor)
    if isinstance(valor, (float, np.floating)):
        return f"{valor:,.2f}"
    return str(valor)


def _filas_estadisticas(e: Any) -> list[tuple[str, str]]:
    if isinstance(e, EstadisticasNumericas):
        return [
            ("Conteo", str(e.conteo)),
            ("Media", _num(e.media)),
            ("Mediana", _num(e.mediana)),
            ("Desviación estándar", _num(e.desviacion)),
            ("Mínimo", _num(e.minimo)),
            ("Cuartil 1", _num(e.q1)),
            ("Cuartil 3", _num(e.q3)),
            ("Máximo", _num(e.maximo)),
            ("Asimetría", _num(e.asimetria)),
            ("Curtosis", _num(e.curtosis)),
        ]
    if isinstance(e, EstadisticasCategoricas):
        filas = [("Categorías distintas", str(e.n_categorias)), ("Más frecuente", e.moda)]
        return filas + [(c, f"{n} ({p:.1f}%)") for c, n, p in e.frecuencias[:10]]
    if isinstance(e, EstadisticasTemporales):
        return [
            ("Desde", e.fecha_min.strftime("%d/%m/%Y")),
            ("Hasta", e.fecha_max.strftime("%d/%m/%Y")),
            ("Frecuencia aproximada", e.frecuencia_aprox),
        ]
    return []


class _Figuras:
    """Convierte figuras a HTML con identificadores estables y sus frases de hallazgo."""

    def __init__(self, r: ResultadoDataset, indice: int):
        self.r, self.indice = r, indice

    def __call__(self, figura_id: str) -> dict | None:
        figura = self.r.figura(figura_id)
        if figura is None:
            return None
        especificacion = figura.figura.to_dict()
        # El título HTML se ajusta al ancho disponible y sigue siendo legible al imprimir.
        layout = especificacion["layout"]
        layout.pop("title", None)
        layout.setdefault("margin", {})["t"] = 32
        layout["modebar"] = {"color": "#66756c", "activecolor": "#11704d"}
        titulo = nombre_legible(figura.titulo)
        html = to_html(
            especificacion,
            validate=False,
            full_html=False,
            include_plotlyjs=False,
            div_id=f"fig-{self.indice}-{quote(figura_id, safe='')}",
            default_height="var(--alto-grafico)",
            config={
                **CONFIG_PLOTLY,
                "toImageButtonOptions": {"filename": _nombre_descarga(titulo)},
            },
        )
        textos = [h.texto for h in self.r.hallazgos if h.figura_id == figura_id]
        return {"titulo": titulo, "html": html, "hallazgos": textos}


def _estado(v) -> str:
    if v.excluida:
        return f"Excluida: {v.motivo_exclusion}"
    if v.tipo_final is TipoVariable.NUMERICA and not v.apta_multivariado:
        return "Fuera de técnicas multivariadas (> 40% faltantes)"
    return "Analizada"


def _calidad(r: ResultadoDataset) -> dict:
    ds = r.dataset
    duplicados = next(
        (t.filas_afectadas for t in ds.registro_limpieza if t.accion == "eliminar_duplicados"), 0
    )
    ajustes = []
    for columna, tipo in sorted(r.ajustes.tipos_forzados.items()):
        ajustes.append(f"Tipo de {columna} fijado como {tipo.etiqueta.lower()}.")
    if r.ajustes.columnas_excluidas:
        ajustes.append(f"Columnas excluidas: {', '.join(sorted(r.ajustes.columnas_excluidas))}.")
    if r.ajustes.k_grupos:
        ajustes.append(f"Número de grupos de K-means fijado en {r.ajustes.k_grupos}.")
    return {
        "filas": ds.filas_originales,
        "filas_limpias": ds.filas_limpias,
        "columnas": len(ds.variables),
        "duplicados": duplicados,
        "variables": [
            {
                "nombre": v.nombre,
                "tipo": v.tipo_final.etiqueta
                + ("" if v.tipo_final is v.tipo_detectado else " (ajustado)"),
                "faltantes": f"{v.pct_faltantes:.1f}%",
                "unicos": v.n_unicos,
                "imputados": v.n_imputados,
                "estado": _estado(v),
            }
            for v in ds.variables
        ],
        "excluidas_multivariado": columnas_excluidas_multivariado(ds),
        "limpieza": [t.detalle for t in ds.registro_limpieza],
        "ajustes": ajustes,
    }


def _relaciones(r: ResultadoDataset, figuras: _Figuras) -> dict | None:
    rel = r.relaciones
    if rel is None:
        return None
    bloques = []
    for tipo, titulo in TITULOS_RELACION.items():
        principales = relevantes(rel, tipo)
        if tipo is TipoRelacion.CAT_CAT:
            graficos = [figuras("cramer")] if principales else []
        else:
            graficos = [
                figuras(id_figura_relacion(tipo, x.variable_a, x.variable_b))
                for x in principales[: config.MAX_GRAFICOS_BIVARIADOS]
            ]
        bloques.append(
            {
                "titulo": titulo,
                "filas": [
                    {
                        "a": x.variable_a,
                        "b": x.variable_b,
                        "medida": NOMBRE_MEDIDA[x.medida],
                        "valor": f"{x.valor:.3f}",
                        "fuerza": x.fuerza.value,
                        "p": f"{x.p_ajustado:.3g}",
                        "n": x.n_filas,
                    }
                    for x in principales
                ],
                "figuras": [g for g in graficos if g],
            }
        )
    return {"omitido": rel.omitido_por, "mapa": figuras("mapa-calor"), "bloques": bloques}


def _atipicos(r: ResultadoDataset, figuras: _Figuras) -> dict | None:
    at = r.atipicos
    if at is None:
        return None
    metodos = (MetodoAtipico.ZSCORE, MetodoAtipico.IQR)
    total = r.dataset.filas_limpias or 1
    variables = [v for v, _ in variables_con_atipicos(at, total)]
    alta = [a for a in at.registros if a.alta_confianza][:MAX_REGISTROS_ATIPICOS]
    columnas = list(r.dataset.datos_limpios.columns)
    return {
        "omitido": at.omitido_if_por,
        "por_variable": [
            {
                "variable": variable,
                "valores": [
                    f"{conteos.get(m, (0, 0.0))[0]} ({conteos.get(m, (0, 0.0))[1]:.1f}%)"
                    for m in metodos
                ],
            }
            for variable, conteos in at.por_variable.items()
        ],
        "metodos": [m.value for m in metodos],
        "figuras": [
            g
            for g in [figuras(f"atip-{v}") for v in variables[: config.MAX_GRAFICOS_BIVARIADOS]]
            + [figuras("atip-if")]
            if g
        ],
        "columnas": columnas,
        "alta_total": sum(1 for a in at.registros if a.alta_confianza),
        "alta": [
            {
                "fila": a.indice_fila,
                "metodos": ", ".join(sorted(m.value for m in a.metodos)),
                "puntaje": "—" if a.puntaje_if is None else f"{a.puntaje_if:.3f}",
                "valores": [
                    _valor_celda(v)
                    for v in r.dataset.datos_limpios.loc[a.indice_fila, columnas].tolist()
                ],
            }
            for a in alta
        ],
    }


def _grupos(r: ResultadoDataset, figuras: _Figuras) -> list[dict]:
    salida = []
    for x in sorted(r.agrupamientos, key=lambda a: not a.principal):
        salida.append(
            {
                "etiqueta": "Método principal" if x.principal else "Método alternativo",
                "metodo": x.metodo.value,
                "n_grupos": len([g for g in x.grupos if g.id != -1]),
                "silhouette": "—" if x.silhouette is None else f"{x.silhouette:.3f}",
                "criterio": x.criterio,
                "parametros": ", ".join(f"{k} = {v}" for k, v in x.parametros.items()),
                "variables": ", ".join(x.variables_usadas),
                "muestreado": x.muestreado,
                "figura": figuras(id_figura_grupos(x.metodo)),
                "grupos": [
                    {
                        "titulo": "Sin grupo (ruido)" if g.id == -1 else f"Grupo {g.id + 1}",
                        "tamano": g.tamano,
                        "porcentaje": f"{g.porcentaje:.1f}%",
                        "lineas": lineas_perfil(g),
                    }
                    for g in x.grupos
                ],
            }
        )
    return salida


def _dataset(r: ResultadoDataset, indice: int) -> dict:
    figuras = _Figuras(r, indice)
    variables = [
        {
            "nombre": v.nombre,
            "tipo": v.tipo_final.etiqueta,
            "estadisticas": _filas_estadisticas(v.estadisticas),
            "figura": figuras(f"var-{v.nombre}"),
        }
        for v in r.dataset.variables_activas()
        if v.estadisticas is not None
    ]
    avisos_grupos = [a.mensaje for a in r.avisos if a.seccion == "Grupos"]
    return {
        "indice": indice,
        "nombre": r.dataset.nombre,
        "resumen": [h.texto for h in r.resumen_ejecutivo],
        "calidad": _calidad(r),
        "variables": variables,
        "relaciones": _relaciones(r, figuras),
        "atipicos": _atipicos(r, figuras),
        "grupos": _grupos(r, figuras),
        "grupos_omitido": avisos_grupos[0] if avisos_grupos else None,
        "avisos": [f"{a.seccion}: {a.mensaje}" for a in r.avisos],
    }


def _metodologia() -> list[str]:
    return [
        "Tipos de variable detectados con reglas sobre los valores (números con formato, fechas, "
        "valores sí/no, identificadores).",
        "Limpieza: se eliminan filas duplicadas exactas y columnas vacías o constantes.",
        f"Correlaciones: Pearson, o Spearman si una variable tiene asimetría mayor a "
        f"{config.ASIMETRIA_SPEARMAN:g} o más de {config.PCT_ATIPICOS_SPEARMAN:g}% de atípicos; "
        f"se reportan si |r| ≥ {config.R_MIN_HALLAZGO} (fuerte desde {config.R_FUERTE}).",
        f"Categórica–numérica: η² (se reporta desde {config.ETA2_MIN * 100:.0f}% de variación "
        f"explicada). Categórica–categórica: V de Cramér corregida (desde {config.CRAMER_MIN}).",
        f"Tendencias: Spearman con el tiempo (|ρ| ≥ {config.RHO_TENDENCIA}).",
        f"Significancia: p < {config.ALFA} tras la corrección de Benjamini-Hochberg.",
        f"Atípicos: Z-score (|z| > {config.Z_UMBRAL:g}), IQR ({config.IQR_FACTOR} × IQR) e "
        f"Isolation Forest ({config.IF_N_ESTIMATORS} árboles). Alta confianza: Isolation Forest "
        "y al menos un método por variable.",
        f"Grupos: K-means (k entre {config.K_MIN} y {config.K_MAX} por silhouette máximo) y "
        "DBSCAN (eps en la rodilla de la curva de distancias), solo con variables numéricas "
        "escaladas.",
        f"Perfiles de grupo: una variable se describe como «por encima/por debajo del "
        f"promedio» desde {config.DIF_MINIMA_PERFIL:g} desv. est.; las categorías se comparan "
        f"en grupos de al menos {config.MIN_REGISTROS_PERFIL} registros (comunes si son "
        f"{config.LIFT_MINIMO:g}× más frecuentes que en el total, escasas por debajo de "
        f"{config.LIFT_ESCASO:g}×). Con silhouette menor a {config.SILHOUETTE_CLARA:g} los "
        f"grupos se califican de débiles y por debajo de {config.SILHOUETTE_MINIMA:g} no se "
        "afirma que existan.",
        f"Faltantes: columnas con más de {config.PCT_FALTANTES_MULTIVARIADO:.0f}% de vacíos no "
        "entran a técnicas multivariadas; en el resto se rellenan con la mediana.",
        f"Resultados reproducibles con semilla fija ({config.SEMILLA}).",
    ]


def generar_html(resultado: ResultadoAnalisis) -> str:
    """Renderiza el reporte completo como una cadena HTML."""
    todos = [h for r in resultado.resultados for h in r.hallazgos]
    resumen = [
        {"texto": h.texto, "dataset": h.dataset} for h in priorizar(todos)[: config.RESUMEN_MAX]
    ]
    plantilla = _entorno.get_template("reporte.html.j2")
    return plantilla.render(
        fecha=resultado.fecha.strftime("%d/%m/%Y %H:%M"),
        version=resultado.version,
        archivos=[r.dataset.nombre for r in resultado.resultados],
        resumen=resumen,
        datasets=[_dataset(r, i) for i, r in enumerate(resultado.resultados, start=1)],
        metodologia=_metodologia(),
        errores=[f"{e.dataset}: {e.mensaje}" for e in resultado.errores_archivo],
        plotly_js=get_plotlyjs(),
    )


def exportar_html(resultado: ResultadoAnalisis, destino: str | Path) -> Path:
    """Escribe el reporte autocontenido; crea las carpetas necesarias y sobrescribe si existe."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(generar_html(resultado), encoding="utf-8")
    return destino
