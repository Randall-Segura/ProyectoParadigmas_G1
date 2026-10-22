"""Gráficos automáticos con Plotly.

Toda figura sale de ``nueva_figura``, que garantiza título, ejes con nombre y leyenda.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from autoeda import config
from autoeda.descriptivo import etiquetas_categoria
from autoeda.hallazgos import id_figura_grupos, id_figura_relacion, variables_con_atipicos
from autoeda.modelos import (
    Dataset,
    Figura,
    MetodoAtipico,
    Relacion,
    ResultadoAgrupamiento,
    ResultadoAtipicos,
    ResultadoRelaciones,
    TipoRelacion,
    TipoVariable,
)
from autoeda.relaciones import agrupar_categorias, coeficiente_mapa, relevantes

PLANTILLA = "plotly_white"
PALETA = px.colors.qualitative.Safe
COLOR_PRINCIPAL = PALETA[0]
COLOR_RESALTE = "#CC3311"


def nueva_figura(
    id: str,
    titulo: str,
    seccion: str,
    fig: go.Figure,
    eje_x: str | None = None,
    eje_y: str | None = None,
    variable: str | None = None,
) -> Figura:
    """Aplica estilo común y devuelve la ``Figura`` lista para mostrar o exportar."""
    fig.update_layout(
        template=PLANTILLA,
        title={"text": titulo, "x": 0.01, "xanchor": "left"},
        colorway=PALETA,
        margin={"l": 60, "r": 20, "t": 60, "b": 50},
        showlegend=len(fig.data) > 1,
        font={"family": "Segoe UI, Roboto, Helvetica, Arial, sans-serif", "size": 13},
    )
    if eje_x is not None:
        fig.update_xaxes(title_text=eje_x)
    if eje_y is not None:
        fig.update_yaxes(title_text=eje_y)
    return Figura(id=id, titulo=titulo, seccion=seccion, figura=fig, variable=variable)


def figura_numerica(dataset: Dataset, nombre: str) -> Figura:
    """Histograma con diagrama de caja de una variable numérica."""
    serie = dataset.datos_limpios[nombre].dropna()
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.25, 0.75], vertical_spacing=0.04
    )
    fig.add_trace(
        go.Box(
            x=serie,
            name=nombre,
            marker_color=COLOR_PRINCIPAL,
            boxpoints="outliers",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(x=serie, name=nombre, marker_color=COLOR_PRINCIPAL, showlegend=False),
        row=2,
        col=1,
    )
    fig.update_yaxes(showticklabels=False, row=1, col=1)
    fig.update_yaxes(title_text="Frecuencia", row=2, col=1)
    fig.update_xaxes(title_text=nombre, row=2, col=1)
    figura = nueva_figura(
        f"var-{nombre}", f"Distribución de {nombre}", "Variables", fig, variable=nombre
    )
    figura.figura.update_layout(showlegend=False)
    return figura


def figura_categorica(dataset: Dataset, nombre: str) -> Figura:
    """Barras de las categorías más frecuentes."""
    serie = etiquetas_categoria(dataset.datos_limpios[nombre])
    conteos = serie.value_counts().head(config.MAX_CATEGORIAS)
    fig = go.Figure(
        go.Bar(
            x=conteos.index.astype(str), y=conteos.values, marker_color=COLOR_PRINCIPAL, name=nombre
        )
    )
    titulo = (
        f"Categorías más frecuentes de {nombre}"
        if len(conteos) == config.MAX_CATEGORIAS
        else f"Frecuencia de {nombre}"
    )
    return nueva_figura(
        f"var-{nombre}",
        titulo,
        "Variables",
        fig,
        eje_x=nombre,
        eje_y="Número de registros",
        variable=nombre,
    )


def figura_temporal(dataset: Dataset, nombre: str) -> Figura:
    """Número de registros a lo largo del tiempo."""
    fechas = dataset.datos_limpios[nombre].dropna()
    rango_dias = (fechas.max() - fechas.min()).days
    periodo = "D" if rango_dias <= 90 else "W" if rango_dias <= 730 else "M"
    conteos = fechas.dt.to_period(periodo).dt.start_time.value_counts().sort_index()
    fig = go.Figure(
        go.Scatter(
            x=conteos.index,
            y=conteos.values,
            mode="lines+markers",
            line={"color": COLOR_PRINCIPAL},
            name=nombre,
        )
    )
    return nueva_figura(
        f"var-{nombre}",
        f"Registros a lo largo del tiempo según {nombre}",
        "Variables",
        fig,
        eje_x=nombre,
        eje_y="Número de registros",
        variable=nombre,
    )


def figuras_variables(dataset: Dataset) -> list[Figura]:
    """Un gráfico por variable activa, según su tipo."""
    figuras = []
    for v in dataset.variables_activas():
        if v.tipo_final is TipoVariable.NUMERICA:
            figuras.append(figura_numerica(dataset, v.nombre))
        elif v.tipo_final in (TipoVariable.CATEGORICA, TipoVariable.LOGICA):
            figuras.append(figura_categorica(dataset, v.nombre))
        elif v.tipo_final is TipoVariable.TEMPORAL:
            figuras.append(figura_temporal(dataset, v.nombre))
    return figuras


# --- Relaciones ---------------------------------------------------------------------------

NOMBRE_COEFICIENTE = {"pearson": "Pearson", "spearman": "Spearman"}
ESCALA_DIVERGENTE = "RdBu"


def figura_mapa_calor(resultado: ResultadoRelaciones) -> Figura:
    """Matriz de correlación; Spearman si algún par relevante lo usa; si no, Pearson."""
    coeficiente = coeficiente_mapa(resultado)
    matriz = resultado.matriz_spearman if coeficiente == "spearman" else resultado.matriz_pearson
    nombres = list(matriz.columns)
    elegido = [
        [
            resultado.coeficiente_elegido.get((a, b))
            or resultado.coeficiente_elegido.get((b, a))
            or "—"
            for b in nombres
        ]
        for a in nombres
    ]
    datos_hover = np.dstack(
        [resultado.matriz_pearson.to_numpy(), resultado.matriz_spearman.to_numpy()]
    )
    fig = go.Figure(
        go.Heatmap(
            z=matriz.to_numpy(),
            x=nombres,
            y=nombres,
            zmin=-1,
            zmax=1,
            colorscale=ESCALA_DIVERGENTE,
            text=np.round(matriz.to_numpy(), 2),
            texttemplate="%{text}",
            customdata=np.dstack([datos_hover, np.array(elegido, dtype=object)]),
            hovertemplate=(
                "%{y} – %{x}<br>r (Pearson) = %{customdata[0]:.2f}"
                "<br>ρ (Spearman) = %{customdata[1]:.2f}"
                "<br>Coeficiente del par: %{customdata[2]}<extra></extra>"
            ),
            colorbar={"title": NOMBRE_COEFICIENTE[coeficiente]},
        )
    )
    fig.update_yaxes(autorange="reversed")
    return nueva_figura(
        "mapa-calor",
        f"Matriz de correlación ({NOMBRE_COEFICIENTE[coeficiente]})",
        "Relaciones",
        fig,
        eje_x="Variable",
        eje_y="Variable",
    )


def _linea_tendencia(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pendiente, intercepto = np.polyfit(x, y, 1)
    xs = np.array([x.min(), x.max()])
    return xs, pendiente * xs + intercepto


def figura_dispersion(dataset: Dataset, relacion: Relacion) -> Figura:
    """Dispersión de un par numérico con su línea de tendencia."""
    a, b = relacion.variable_a, relacion.variable_b
    par = dataset.datos_limpios[[a, b]].dropna().astype(float)
    fig = go.Figure(
        go.Scattergl(
            x=par[a],
            y=par[b],
            mode="markers",
            name="Registros",
            marker={"color": COLOR_PRINCIPAL, "opacity": 0.6, "size": 6},
        )
    )
    xs, ys = _linea_tendencia(par[a].to_numpy(), par[b].to_numpy())
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            name="Tendencia lineal",
            line={"color": COLOR_RESALTE, "width": 2},
        )
    )
    return nueva_figura(
        id_figura_relacion(relacion.tipo, a, b),
        f"{b} frente a {a}",
        "Relaciones",
        fig,
        eje_x=a,
        eje_y=b,
    )


def figura_cajas(dataset: Dataset, relacion: Relacion) -> Figura:
    """Diagramas de caja de una numérica por categoría, ordenados por mediana."""
    cat, num = relacion.variable_a, relacion.variable_b
    par = pd.DataFrame(
        {cat: agrupar_categorias(dataset.datos_limpios[cat]), num: dataset.datos_limpios[num]}
    ).dropna()
    orden = par.groupby(cat)[num].median().sort_values().index.tolist()
    fig = go.Figure(
        go.Box(
            x=par[cat].astype(str),
            y=par[num].astype(float),
            name=num,
            marker_color=COLOR_PRINCIPAL,
            boxpoints="outliers",
        )
    )
    fig.update_xaxes(categoryorder="array", categoryarray=[str(o) for o in orden])
    return nueva_figura(
        id_figura_relacion(relacion.tipo, cat, num),
        f"{num} según {cat}",
        "Relaciones",
        fig,
        eje_x=cat,
        eje_y=num,
    )


def figura_cramer(resultado: ResultadoRelaciones) -> Figura | None:
    """Mapa de calor de V de Cramér entre categóricas (``None`` si no hay pares)."""
    pares = [r for r in resultado.relaciones if r.tipo is TipoRelacion.CAT_CAT]
    if not pares:
        return None
    nombres = sorted({r.variable_a for r in pares} | {r.variable_b for r in pares})
    matriz = pd.DataFrame(np.eye(len(nombres)), index=nombres, columns=nombres)
    for r in pares:
        matriz.loc[r.variable_a, r.variable_b] = matriz.loc[r.variable_b, r.variable_a] = r.valor
    fig = go.Figure(
        go.Heatmap(
            z=matriz.to_numpy(),
            x=nombres,
            y=nombres,
            zmin=0,
            zmax=1,
            colorscale="Blues",
            text=np.round(matriz.to_numpy(), 2),
            texttemplate="%{text}",
            hovertemplate="%{y} – %{x}<br>V de Cramér = %{z:.2f}<extra></extra>",
            colorbar={"title": "V"},
        )
    )
    fig.update_yaxes(autorange="reversed")
    return nueva_figura(
        "cramer",
        "Asociación entre variables categóricas (V de Cramér)",
        "Relaciones",
        fig,
        eje_x="Variable",
        eje_y="Variable",
    )


def figura_tendencia(dataset: Dataset, relacion: Relacion) -> Figura:
    """Promedio por período de una numérica con su tendencia lineal."""
    fecha, num = relacion.variable_a, relacion.variable_b
    par = dataset.datos_limpios[[fecha, num]].dropna()
    rango_dias = (par[fecha].max() - par[fecha].min()).days
    periodo = "D" if rango_dias <= 90 else "W" if rango_dias <= 730 else "M"
    serie = par.groupby(par[fecha].dt.to_period(periodo).dt.start_time)[num].mean()
    fig = go.Figure(
        go.Scatter(
            x=serie.index,
            y=serie.values,
            mode="lines+markers",
            name="Promedio del período",
            line={"color": COLOR_PRINCIPAL},
        )
    )
    ordinal = serie.index.map(pd.Timestamp.toordinal).to_numpy(dtype=float)
    xs, ys = _linea_tendencia(ordinal, serie.to_numpy(dtype=float))
    fig.add_trace(
        go.Scatter(
            x=[pd.Timestamp.fromordinal(int(x)) for x in xs],
            y=ys,
            mode="lines",
            name="Tendencia",
            line={"color": COLOR_RESALTE, "dash": "dash"},
        )
    )
    return nueva_figura(
        id_figura_relacion(relacion.tipo, fecha, num),
        f"Evolución de {num} en el tiempo",
        "Relaciones",
        fig,
        eje_x=fecha,
        eje_y=f"{num} (promedio)",
    )


def figuras_relaciones(dataset: Dataset, resultado: ResultadoRelaciones) -> list[Figura]:
    """Mapa de calor, pares relevantes (máx. 10 por tipo), Cramér y tendencias."""
    figuras = []
    if resultado.matriz_pearson is not None:
        figuras.append(figura_mapa_calor(resultado))
    limite = config.MAX_GRAFICOS_BIVARIADOS
    figuras += [
        figura_dispersion(dataset, r) for r in relevantes(resultado, TipoRelacion.NUM_NUM)[:limite]
    ]
    figuras += [
        figura_cajas(dataset, r) for r in relevantes(resultado, TipoRelacion.CAT_NUM)[:limite]
    ]
    if (cramer := figura_cramer(resultado)) is not None:
        figuras.append(cramer)
    figuras += [
        figura_tendencia(dataset, r) for r in relevantes(resultado, TipoRelacion.TEMPORAL)[:limite]
    ]
    return figuras


# --- Atípicos -----------------------------------------------------------------------------


def figura_atipicos_variable(
    dataset: Dataset, resultado: ResultadoAtipicos, variable: str
) -> Figura:
    """Diagrama de caja con los atípicos resaltados según el método que los detectó."""
    serie = dataset.datos_limpios[variable].dropna().astype(float)
    fig = go.Figure(
        go.Box(
            x=serie, name=variable, marker_color=COLOR_PRINCIPAL, boxpoints=False, showlegend=False
        )
    )
    etiquetas = {
        frozenset({MetodoAtipico.ZSCORE, MetodoAtipico.IQR}): ("Z-score e IQR", COLOR_RESALTE),
        frozenset({MetodoAtipico.IQR}): ("Solo IQR", PALETA[2]),
        frozenset({MetodoAtipico.ZSCORE}): ("Solo Z-score", PALETA[3]),
    }
    grupos: dict[str, list] = {}
    for a in resultado.registros:
        if variable not in a.variables:
            continue
        univariados = frozenset(a.metodos - {MetodoAtipico.ISOLATION_FOREST})
        grupos.setdefault(univariados, []).append(serie.get(a.indice_fila))
    for metodos, valores in grupos.items():
        nombre, color = etiquetas.get(metodos, ("Atípico", COLOR_RESALTE))
        fig.add_trace(
            go.Scatter(
                x=valores,
                y=[variable] * len(valores),
                mode="markers",
                name=nombre,
                marker={"color": color, "size": 9, "symbol": "x"},
            )
        )
    figura = nueva_figura(
        f"atip-{variable}",
        f"Valores atípicos en {variable}",
        "Atípicos",
        fig,
        eje_x=variable,
        eje_y="",
        variable=variable,
    )
    figura.figura.update_layout(showlegend=bool(grupos))
    return figura


def figura_isolation_forest(
    dataset: Dataset, resultado: ResultadoAtipicos, matriz: pd.DataFrame
) -> Figura:
    """Dispersión de las dos numéricas con más atípicos, coloreada por puntaje de anomalía."""
    total = dataset.filas_limpias or 1
    candidatas = [v for v, _ in variables_con_atipicos(resultado, total) if v in matriz.columns]
    ejes = (candidatas + [c for c in matriz.columns if c not in candidatas])[:2]
    puntajes = pd.Series(
        {a.indice_fila: a.puntaje_if for a in resultado.registros if a.puntaje_if is not None}
    )
    anomalos = {
        a.indice_fila for a in resultado.registros if MetodoAtipico.ISOLATION_FOREST in a.metodos
    }
    normales = matriz.index.difference(list(anomalos))
    fig = go.Figure(
        go.Scattergl(
            x=matriz.loc[normales, ejes[0]],
            y=matriz.loc[normales, ejes[1]],
            mode="markers",
            name="Registros normales",
            marker={"color": "#BBBBBB", "size": 5, "opacity": 0.6},
        )
    )
    lista = sorted(anomalos)
    fig.add_trace(
        go.Scatter(
            x=matriz.loc[lista, ejes[0]],
            y=matriz.loc[lista, ejes[1]],
            mode="markers",
            name="Anómalos (Isolation Forest)",
            marker={
                "color": puntajes.reindex(lista).to_numpy(),
                "colorscale": "OrRd",
                "size": 9,
                "symbol": "x",
                "showscale": True,
                "colorbar": {"title": "Puntaje"},
            },
        )
    )
    figura = nueva_figura(
        "atip-if",
        "Registros anómalos según Isolation Forest",
        "Atípicos",
        fig,
        eje_x=ejes[0],
        eje_y=ejes[1],
    )
    figura.figura.update_layout(
        legend={"orientation": "h", "yanchor": "top", "y": -0.18, "xanchor": "left", "x": 0}
    )
    return figura


def figuras_atipicos(
    dataset: Dataset, resultado: ResultadoAtipicos, matriz: pd.DataFrame | None
) -> list[Figura]:
    """Cajas por variable con atípicos (máx. 10) y dispersión de Isolation Forest."""
    total = dataset.filas_limpias or 1
    variables = [v for v, _ in variables_con_atipicos(resultado, total)]
    figuras = [
        figura_atipicos_variable(dataset, resultado, v)
        for v in variables[: config.MAX_GRAFICOS_BIVARIADOS]
    ]
    if resultado.omitido_if_por is None and matriz is not None:
        figuras.append(figura_isolation_forest(dataset, resultado, matriz))
    return figuras


# --- Grupos -------------------------------------------------------------------------------


def figura_grupos(resultado: ResultadoAgrupamiento) -> Figura:
    """Dispersión en 2D (PCA) coloreada por grupo; el ruido de DBSCAN en gris."""
    proyeccion = resultado.proyeccion_2d
    etiquetas = np.asarray(resultado.etiquetas)
    fig = go.Figure()
    for i, gid in enumerate(sorted(set(etiquetas))):
        mascara = etiquetas == gid
        es_ruido = gid == -1
        fig.add_trace(
            go.Scattergl(
                x=proyeccion["pc1"][mascara],
                y=proyeccion["pc2"][mascara],
                mode="markers",
                name="Sin grupo (ruido)" if es_ruido else f"Grupo {gid + 1}",
                marker={
                    "color": "#AAAAAA" if es_ruido else PALETA[i % len(PALETA)],
                    "size": 5 if es_ruido else 7,
                    "opacity": 0.5 if es_ruido else 0.75,
                },
            )
        )
    var1, var2 = resultado.varianza_explicada
    titulo = f"Grupos encontrados con {resultado.metodo.value}"
    return nueva_figura(
        id_figura_grupos(resultado.metodo),
        titulo,
        "Grupos",
        fig,
        eje_x=f"Componente 1 ({var1:.0f}%)",
        eje_y=f"Componente 2 ({var2:.0f}%)",
    )


def figuras_grupos(resultados: list[ResultadoAgrupamiento]) -> list[Figura]:
    """Una dispersión 2D por método de agrupamiento."""
    return [figura_grupos(r) for r in resultados]
