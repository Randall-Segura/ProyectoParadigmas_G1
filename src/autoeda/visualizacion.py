"""Gráficos interactivos para el panel y el reporte autónomo."""

from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from autoeda import config
from autoeda.app.lectura_grafico import nombre_legible
from autoeda.atipicos import _univariados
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

PALETA = [
    "#087D58",
    "#397DA1",
    "#AE6C2A",
    "#8871A2",
    "#709445",
    "#B66055",
    "#298F95",
    "#566C9A",
    "#A78839",
    "#876D68",
]
COLOR_PRINCIPAL = PALETA[0]
COLOR_RESALTE = "#995020"
TINTA = "#1C3028"
TINTA_SECUNDARIA = "#596860"
COLOR_REFERENCIA = "#74827B"
FUENTE = '-apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif'
ESCALA_SECUENCIAL = ["#F0F6F1", "#C2E5D3", "#82C8A4", "#349571", "#086346"]
ESCALA_DIVERGENTE = ["#985727", "#E4BD96", "#F4F5F0", "#A2D8BB", "#116D4D"]
SIMBOLOS_GRUPO = [
    "circle",
    "diamond",
    "square",
    "triangle-up",
    "cross",
    "triangle-down",
    "star",
    "triangle-left",
    "pentagon",
    "triangle-right",
]
MESES = (
    "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre"
).split()
CONFIG_GRAFICO = {
    "displaylogo": False,
    "displayModeBar": False,
    "scrollZoom": False,
    "locale": "es",
    "locales": {
        "es": {
            "dictionary": {
                "median:": "Mediana",
                "min:": "Mínimo",
                "max:": "Máximo",
                "q1:": "Cuartil 1",
                "q3:": "Cuartil 3",
                "mean:": "Media",
                "lower fence:": "Bigote inferior",
                "upper fence:": "Bigote superior",
                "Zoom": "Ampliar",
                "Pan": "Desplazar",
                "Reset axes": "Restablecer ejes",
                "Download plot as a PNG": "Descargar gráfico como PNG",
            },
            "format": {"months": MESES, "shortMonths": [mes[:3] for mes in MESES]},
        }
    },
}
ESTILO_CAJA = {
    "line": {"color": COLOR_PRINCIPAL, "width": 1.8},
    "fillcolor": "rgba(42, 165, 111, 0.20)",
    "marker": {"color": COLOR_PRINCIPAL, "size": 5, "opacity": 0.65},
    "whiskerwidth": 0.42,
}
LINEA_TENDENCIA = {"color": COLOR_REFERENCIA, "width": 1.8, "dash": "dash"}
DEGRADADO_TEMPORAL = {
    "type": "vertical",
    "colorscale": [[0, "rgba(44, 166, 113, 0.018)"], [1, "rgba(44, 166, 113, 0.19)"]],
}
HOVER_COORDENADAS = "%{meta[0]}  <b>%{x:,.6~g}</b><br>%{meta[1]}  <b>%{y:,.6~g}</b>"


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
        template="plotly_white",
        title={
            "text": titulo,
            "x": 0,
            "xref": "paper",
            "xanchor": "left",
            "font": {"size": 18, "color": TINTA},
        },
        colorway=PALETA,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin={"l": 32, "r": 24, "t": 48, "b": 36},
        bargap=0.20,
        barcornerradius=4,
        separators=",.",
        showlegend=sum(t.showlegend is not False for t in fig.data) > 1,
        legend={
            "orientation": "h",
            "y": -0.25,
            "yanchor": "top",
            "x": 0,
            "itemsizing": "constant",
            "font": {"size": 11, "color": TINTA_SECUNDARIA},
        },
        font={"family": FUENTE, "size": 12, "color": TINTA},
        hovermode="closest",
        hoverdistance=30,
        dragmode="pan",
        hoverlabel={
            "align": "left",
            "bgcolor": "#FFFFFF",
            "bordercolor": "#A8BDB0",
            "font": {"family": FUENTE, "color": TINTA, "size": 12},
            "namelength": -1,
        },
    )
    ejes = {
        "automargin": True,
        "gridcolor": "#DAE3DC",
        "griddash": "3px,5px",
        "nticks": 5,
        "ticks": "",
        "showline": False,
        "zeroline": False,
        "tickfont": {"size": 11, "color": TINTA_SECUNDARIA},
        "title_font": {"size": 11, "color": TINTA_SECUNDARIA},
        "title_standoff": 9,
        "separatethousands": True,
    }
    fig.update_xaxes(showgrid=False, **ejes)
    fig.update_yaxes(showgrid=True, **ejes)
    if eje_x is not None:
        fig.update_xaxes(title_text=nombre_legible(eje_x))
    if eje_y is not None:
        fig.update_yaxes(title_text=nombre_legible(eje_y))
    return Figura(id=id, titulo=titulo, seccion=seccion, figura=fig, variable=variable)


def figura_numerica(dataset: Dataset, nombre: str) -> Figura:
    """Histograma con diagrama de caja de una variable numérica."""
    serie = dataset.datos_limpios[nombre].dropna()
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.14, 0.86], vertical_spacing=0.06
    )
    fig.add_trace(
        go.Box(
            x=serie,
            name=nombre_legible(nombre),
            xhoverformat=",.6~g",
            boxpoints="outliers",
            showlegend=False,
            **ESTILO_CAJA,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=serie,
            name=nombre_legible(nombre),
            showlegend=False,
            marker_color="#46A580",
            hovertemplate=(
                "<b>%{fullData.name}</b>  %{x}<br>Registros  <b>%{y:,d}</b><extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Registros", rangemode="tozero", row=2, col=1)
    fig.update_xaxes(title_text=nombre_legible(nombre), row=2, col=1)
    figura = nueva_figura(
        f"var-{nombre}", f"Distribución de {nombre}", "Variables", fig, variable=nombre
    )
    fig.update_yaxes(visible=False, row=1, col=1)
    fig.update_layout(bargap=0.09)
    return figura


def _etiquetas_eje(nombres) -> dict:
    """Conserva las categorías y acorta sus rótulos cuando ocupan demasiado espacio."""
    return {
        "type": "category",
        "labelalias": {nombre: nombre[:15] + "…" for nombre in nombres if len(nombre) > 16},
    }


def figura_categorica(dataset: Dataset, nombre: str) -> Figura:
    """Barras de las categorías más frecuentes."""
    serie = etiquetas_categoria(dataset.datos_limpios[nombre])
    conteos = serie.value_counts().head(config.MAX_CATEGORIAS)
    etiquetas = conteos.index.astype(str)
    fig = go.Figure(
        go.Bar(
            x=etiquetas,
            y=conteos.values,
            hovertext=etiquetas,
            name=nombre_legible(nombre),
            marker_color=[
                COLOR_PRINCIPAL if valor == conteos.max() else "#74BB96" for valor in conteos
            ],
            customdata=(conteos / max(len(serie), 1)).to_numpy(),
            texttemplate="%{y:,d}" if len(conteos) <= 8 else None,
            textposition="outside",
            textfont={"size": 12, "color": TINTA},
            cliponaxis=False,
            hovertemplate=(
                "<b>%{hovertext}</b><br>Registros  <b>%{y:,d}</b>"
                "<br>%{customdata:.1%} del total<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(**_etiquetas_eje(etiquetas), tickmode="linear", dtick=1)
    fig.update_yaxes(rangemode="tozero")
    if 0 < len(conteos) <= 8:
        fig.update_yaxes(range=[0, float(conteos.max()) * 1.18])
    if not conteos.empty and conteos.max() <= 5:
        fig.update_yaxes(dtick=1)
    titulo = (
        f"Categorías más frecuentes de {nombre}"
        if len(conteos) == config.MAX_CATEGORIAS
        else f"Frecuencia de {nombre}"
    )
    figura = nueva_figura(
        f"var-{nombre}",
        titulo,
        "Variables",
        fig,
        eje_x=nombre,
        eje_y="Número de registros",
        variable=nombre,
    )
    fig.update_layout(bargap=0.32)
    return figura


def _periodos(fechas: pd.Series) -> pd.Series:
    dias = (fechas.max() - fechas.min()).days
    frecuencia = "D" if dias <= 90 else "W" if dias <= 730 else "M"
    return fechas.dt.to_period(frecuencia)


def _traza_temporal(serie: pd.Series, nombre: str, *, conteo: bool) -> go.Scatter:
    """Dibuja cada período completo; un intervalo sin promedio queda como hueco."""
    frecuencia = serie.index.freqstr
    calendario = pd.period_range(serie.index.min(), serie.index.max(), freq=frecuencia)
    serie = serie.reindex(calendario, fill_value=0 if conteo else np.nan)
    formato = {
        "D": "%{x|%d %b %Y}",
        "M": "%{x|%B %Y}",
    }.get(frecuencia, "Semana del %{x|%d %b %Y}")
    valor = "%{y:,d}" if conteo else "%{y:,.6~g}"
    return go.Scatter(
        x=calendario.start_time,
        y=serie.to_numpy(),
        mode="lines+markers" if serie.count() <= 16 or serie.isna().any() else "lines",
        line={"color": COLOR_PRINCIPAL, "width": 3.2},
        marker={"color": COLOR_PRINCIPAL, "size": 6, "line": {"color": "white", "width": 1}},
        name=nombre,
        connectgaps=False,
        fill="tozeroy" if conteo and len(serie) > 1 else None,
        fillgradient=DEGRADADO_TEMPORAL if conteo and len(serie) > 1 else None,
        hovertemplate=f"<b>{formato}</b><br>%{{fullData.name}}  <b>{valor}</b><extra></extra>",
    )


def _ejes_temporales(fig: go.Figure) -> None:
    fig.update_xaxes(
        type="date",
        showspikes=True,
        spikemode="across",
        spikesnap="hovered data",
        spikethickness=1,
        spikedash="solid",
        spikecolor="#90AC9C",
        tickformatstops=[
            {"dtickrange": [None, "M1"], "value": "%d %b\n%Y"},
            {"dtickrange": ["M1", "M12"], "value": "%b\n%Y"},
            {"dtickrange": ["M12", None], "value": "%Y"},
        ],
    )
    fig.update_yaxes(side="right")
    if fig.data and len(fig.data[0].x) == 1:
        fecha = pd.Timestamp(fig.data[0].x[0])
        margen = pd.Timedelta(hours=12)
        fig.update_xaxes(
            range=[fecha - margen, fecha + margen],
            tickmode="array",
            tickvals=[fecha],
            ticktext=[f"{fecha.day} {MESES[fecha.month - 1][:3]} {fecha.year}"],
        )


def figura_temporal(dataset: Dataset, nombre: str) -> Figura:
    """Número de registros a lo largo del tiempo."""
    fechas = dataset.datos_limpios[nombre].dropna()
    fig = go.Figure()
    if not fechas.empty:
        conteos = _periodos(fechas).value_counts().sort_index()
        fig.add_trace(_traza_temporal(conteos, "Registros", conteo=True))
    figura = nueva_figura(
        f"var-{nombre}",
        f"Registros a lo largo del tiempo según {nombre}",
        "Variables",
        fig,
        eje_x=nombre,
        eje_y="Número de registros",
        variable=nombre,
    )
    _ejes_temporales(fig)
    fig.update_yaxes(rangemode="tozero")
    if fig.data and max(fig.data[0].y) <= 5:
        fig.update_yaxes(dtick=1)
    return figura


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


def _formato_matriz(nombres: list[str], *, divergente: bool) -> dict:
    minimo = -1 if divergente else 0
    return {
        "zmin": minimo,
        "zmax": 1,
        "colorscale": ESCALA_DIVERGENTE if divergente else ESCALA_SECUENCIAL,
        "xgap": 3 if len(nombres) <= 10 else 1,
        "ygap": 3 if len(nombres) <= 10 else 1,
        "texttemplate": "%{z:.2f}" if len(nombres) <= 10 else None,
        "hoverongaps": False,
        "colorbar": {
            "thickness": 7,
            "len": 0.72,
            "outlinewidth": 0,
            "tickvals": [minimo, (minimo + 1) / 2, 1],
            "tickfont": {"size": 10, "color": TINTA_SECUNDARIA},
            "xpad": 6,
        },
    }


def _ejes_matriz(fig: go.Figure, nombres: list[str]) -> None:
    etiquetas = _etiquetas_eje(nombres)
    fig.update_xaxes(**etiquetas, showgrid=False)
    fig.update_yaxes(**etiquetas, showgrid=False, autorange="reversed")
    if len(nombres) <= 10:
        fig.update_xaxes(tickmode="linear", dtick=1)
        fig.update_yaxes(tickmode="linear", dtick=1)


def _nombres_matriz(nombres: list[str]) -> list[list[str]]:
    completos = [escape(nombre_legible(nombre)) for nombre in nombres]
    return [[a if a == b else f"{a}<br>{b}" for b in completos] for a in completos]


def figura_mapa_calor(resultado: ResultadoRelaciones) -> Figura:
    """Matriz de correlación; Spearman si algún par relevante lo usa; si no, Pearson."""
    coeficiente = coeficiente_mapa(resultado)
    matriz = resultado.matriz_spearman if coeficiente == "spearman" else resultado.matriz_pearson
    nombres = list(matriz.columns)
    elegido = [
        [
            NOMBRE_COEFICIENTE.get(
                resultado.coeficiente_elegido.get((a, b))
                or resultado.coeficiente_elegido.get((b, a)),
                "—",
            )
            for b in nombres
        ]
        for a in nombres
    ]
    datos_hover = np.dstack(
        [resultado.matriz_pearson.to_numpy(), resultado.matriz_spearman.to_numpy()]
    )
    fig = go.Figure(
        go.Heatmap(
            name=NOMBRE_COEFICIENTE[coeficiente],
            z=matriz.to_numpy(),
            x=nombres,
            y=nombres,
            hovertext=_nombres_matriz(nombres),
            customdata=np.dstack([datos_hover, np.array(elegido, dtype=object)]),
            hovertemplate=(
                "<b>%{hovertext}</b><br>Pearson  <b>%{customdata[0]:.2f}</b>"
                "<br>Spearman  <b>%{customdata[1]:.2f}</b>"
                "<br>Coeficiente elegido  %{customdata[2]}<extra></extra>"
            ),
            **_formato_matriz(nombres, divergente=True),
        )
    )
    figura = nueva_figura(
        "mapa-calor",
        f"Matriz de correlación ({NOMBRE_COEFICIENTE[coeficiente]})",
        "Relaciones",
        fig,
    )
    _ejes_matriz(fig, nombres)
    return figura


def _linea_tendencia(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs = np.array([x.min(), x.max()])
    if y.min() == y.max():
        return xs, np.full(2, y[0])
    centro = x.mean()
    pendiente, intercepto = np.polyfit(x - centro, y, 1)
    return xs, pendiente * (xs - centro) + intercepto


def _nube_puntos(total: int, **opciones) -> go.Scatter | go.Scattergl:
    """Usa SVG en figuras pequeñas para conservar nitidez y contextos WebGL del reporte."""
    traza = go.Scatter if total <= 2_000 else go.Scattergl
    return traza(mode="markers", **opciones)


def figura_dispersion(dataset: Dataset, relacion: Relacion) -> Figura:
    """Dispersión de un par numérico con su línea de tendencia."""
    a, b = relacion.variable_a, relacion.variable_b
    par = dataset.datos_limpios[[a, b]].dropna().astype(float)
    fig = go.Figure(
        _nube_puntos(
            len(par),
            x=par[a],
            y=par[b],
            name="Registros",
            meta=[nombre_legible(a), nombre_legible(b)],
            marker={
                "color": "rgba(16, 142, 96, 0.52)",
                "size": 7,
                "line": {"color": "rgba(3, 103, 68, 0.58)", "width": 0.55},
            },
            hovertemplate=HOVER_COORDENADAS + "<extra></extra>",
        )
    )
    xs, ys = _linea_tendencia(par[a].to_numpy(), par[b].to_numpy())
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            name="Tendencia lineal",
            line=LINEA_TENDENCIA,
            hoverinfo="skip",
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
            meta=nombre_legible(num),
            hovertemplate="<b>%{x}</b><br>%{meta}  <b>%{y:,.6~g}</b><extra></extra>",
            yhoverformat=",.6~g",
            boxpoints="outliers",
            **ESTILO_CAJA,
        )
    )
    nombres = [str(o) for o in orden]
    fig.update_xaxes(
        **_etiquetas_eje(nombres),
        categoryorder="array",
        categoryarray=nombres,
        tickmode="linear",
        dtick=1,
    )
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
    matriz = pd.DataFrame(np.nan, index=nombres, columns=nombres)
    for nombre in nombres:
        matriz.loc[nombre, nombre] = 1
    for r in pares:
        matriz.loc[r.variable_a, r.variable_b] = matriz.loc[r.variable_b, r.variable_a] = r.valor
    fig = go.Figure(
        go.Heatmap(
            name="V de Cramér",
            z=matriz.to_numpy(),
            x=nombres,
            y=nombres,
            hovertext=_nombres_matriz(nombres),
            hovertemplate="<b>%{hovertext}</b><br>V de Cramér  <b>%{z:.2f}</b><extra></extra>",
            **_formato_matriz(nombres, divergente=False),
        )
    )
    figura = nueva_figura(
        "cramer",
        "Asociación entre variables categóricas (V de Cramér)",
        "Relaciones",
        fig,
    )
    _ejes_matriz(fig, nombres)
    return figura


def figura_tendencia(dataset: Dataset, relacion: Relacion) -> Figura:
    """Promedio por período de una numérica con su tendencia lineal."""
    fecha, num = relacion.variable_a, relacion.variable_b
    par = dataset.datos_limpios[[fecha, num]].dropna()
    fig = go.Figure()
    serie = par.groupby(_periodos(par[fecha]))[num].mean()
    if not serie.empty:
        fig.add_trace(_traza_temporal(serie, f"Promedio de {nombre_legible(num)}", conteo=False))
    if len(serie) >= 2:
        fechas = serie.index.start_time
        ordinal = fechas.map(pd.Timestamp.toordinal).to_numpy(dtype=float)
        _, ys = _linea_tendencia(ordinal, serie.to_numpy(dtype=float))
        fig.add_trace(
            go.Scatter(
                x=[fechas[0], fechas[-1]],
                y=ys,
                mode="lines",
                name="Tendencia lineal",
                line=LINEA_TENDENCIA,
                hoverinfo="skip",
            )
        )
        datos = fig.data[0]
        valores = np.asarray(datos.y, dtype=float)
        if np.isfinite(valores).all() and min(valores.min(), ys.min()) >= 0:
            minimo, maximo = min(valores.min(), ys.min()), max(valores.max(), ys.max())
            if maximo > minimo:
                # El degradado termina en el borde visible. El dominio sigue a los datos.
                margen = (maximo - minimo) * 0.08
                inferior = max(0, minimo - margen)
                fig.update_yaxes(range=[inferior, maximo + margen])
                datos.update(
                    fill="tozeroy",
                    fillgradient={**DEGRADADO_TEMPORAL, "start": inferior, "stop": maximo},
                )
    figura = nueva_figura(
        id_figura_relacion(relacion.tipo, fecha, num),
        f"Evolución de {num} en el tiempo",
        "Relaciones",
        fig,
        eje_x=fecha,
        eje_y=f"{num} (promedio)",
    )
    _ejes_temporales(fig)
    return figura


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
            x=serie,
            y0=variable,
            name=nombre_legible(variable),
            boxpoints=False,
            showlegend=False,
            xhoverformat=",.6~g",
            **ESTILO_CAJA,
        )
    )
    # Un registro puede tener Z-score en una variable e IQR en otra.
    marcados = _univariados(serie)
    z = set(marcados.get(MetodoAtipico.ZSCORE, ()))
    iqr = set(marcados.get(MetodoAtipico.IQR, ()))
    seleccion = {a.indice_fila for a in resultado.registros if variable in a.variables}
    for indices, nombre, color, simbolo in [
        (z & iqr, "Z-score e IQR", COLOR_RESALTE, "diamond"),
        (iqr - z, "Solo IQR", PALETA[1], "circle"),
        (z - iqr, "Solo Z-score", PALETA[3], "triangle-up"),
    ]:
        valores = serie[serie.index.isin(indices & seleccion)]
        if valores.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=valores,
                y=[variable] * len(valores),
                mode="markers",
                name=nombre,
                marker={
                    "color": color,
                    "size": 10,
                    "symbol": simbolo,
                    "line": {"color": "white", "width": 1},
                },
                meta=nombre_legible(variable),
                customdata=valores.index,
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>%{meta}  <b>%{x:,.6~g}</b>"
                    "<br>Índice  %{customdata}<extra></extra>"
                ),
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
    fig.update_layout(showlegend=len(fig.data) > 1)
    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(visible=False)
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
        _nube_puntos(
            len(matriz),
            x=matriz.loc[normales, ejes[0]],
            y=matriz.loc[normales, ejes[1]],
            name="Registros normales",
            meta=[nombre_legible(eje) for eje in ejes],
            marker={"color": "rgba(94, 149, 122, 0.47)", "size": 6},
            hovertemplate="<b>Registro normal</b><br>" + HOVER_COORDENADAS + "<extra></extra>",
        )
    )
    lista = sorted(anomalos)
    fig.add_trace(
        go.Scatter(
            x=matriz.loc[lista, ejes[0]],
            y=matriz.loc[lista, ejes[1]],
            mode="markers",
            name="Anómalos (Isolation Forest)",
            meta=[nombre_legible(eje) for eje in ejes],
            customdata=lista,
            hovertemplate=(
                "<b>Índice %{customdata}</b><br>"
                + HOVER_COORDENADAS
                + "<br>Puntaje de anomalía  <b>%{marker.color:.3f}</b><extra></extra>"
            ),
            marker={
                "color": puntajes.reindex(lista).to_numpy(),
                "colorscale": ["#EDBA7B", "#C77B3C", "#834429"],
                "size": 9,
                "symbol": "diamond",
                "line": {"color": "#754127", "width": 0.7},
                "showscale": bool(lista),
                "colorbar": {
                    "title": {"text": "Puntaje", "font": {"size": 10}},
                    "thickness": 7,
                    "len": 0.65,
                    "outlinewidth": 0,
                    "nticks": 4,
                    "xpad": 6,
                    "tickfont": {"size": 10, "color": TINTA_SECUNDARIA},
                },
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
    for gid in sorted(set(etiquetas)):
        mascara = etiquetas == gid
        es_ruido = gid == -1
        fig.add_trace(
            _nube_puntos(
                len(etiquetas),
                x=proyeccion["pc1"][mascara],
                y=proyeccion["pc2"][mascara],
                name="Sin grupo (ruido)" if es_ruido else f"Grupo {gid + 1}",
                meta=["Componente 1", "Componente 2"],
                hovertemplate="<b>%{fullData.name}</b><br>" + HOVER_COORDENADAS + "<extra></extra>",
                marker={
                    "color": "#84928A" if es_ruido else PALETA[gid % len(PALETA)],
                    "symbol": "x" if es_ruido else SIMBOLOS_GRUPO[gid % len(SIMBOLOS_GRUPO)],
                    "size": 5 if es_ruido else 8,
                    "opacity": 0.52 if es_ruido else 0.78,
                    "line": {"color": "white", "width": 0.65},
                },
            )
        )
    var1, var2 = resultado.varianza_explicada
    titulo = f"Grupos encontrados con {resultado.metodo.value}"
    figura = nueva_figura(
        id_figura_grupos(resultado.metodo),
        titulo,
        "Grupos",
        fig,
        eje_x=f"Componente 1 ({var1:.0f}%)",
        eje_y=f"Componente 2 ({var2:.0f}%)",
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return figura


def figuras_grupos(resultados: list[ResultadoAgrupamiento]) -> list[Figura]:
    """Una dispersión 2D por método de agrupamiento."""
    return [figura_grupos(r) for r in resultados]
