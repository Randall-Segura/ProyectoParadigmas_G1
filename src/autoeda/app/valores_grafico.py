"""Valores de los trazados Plotly para su consulta en una tabla accesible."""

from __future__ import annotations

import base64
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from autoeda.app.lectura_grafico import nombre_legible
from autoeda.modelos import Figura


def _valores(datos) -> np.ndarray:
    # Plotly conserva los vectores como dtype + base64 al reconstruir una figura de JSON.
    if isinstance(datos, dict) and "bdata" in datos:
        valores = np.frombuffer(base64.b64decode(datos["bdata"]), dtype=datos["dtype"])
        if forma := datos.get("shape"):
            return valores.reshape(tuple(int(n) for n in forma.split(",")))
        return valores
    return np.asarray(datos) if datos is not None else np.array([])


def _encabezado(nombre: str, ocupados: tuple[str, ...]) -> str:
    if nombre not in ocupados:
        return nombre
    n = 2
    while f"{nombre} ({n})" in ocupados:
        n += 1
    return f"{nombre} ({n})"


def _tabla_mapa(traza, es_matriz_pares: bool) -> pd.DataFrame:
    x, y, z = _valores(traza.x), _valores(traza.y), _valores(traza.z)
    medida = traza.name or traza.colorbar.title.text or "Valor"
    if es_matriz_pares and len(x) > 1 and np.array_equal(x, y):
        # Las dos mitades del mapa representan las mismas parejas.
        filas, columnas = np.triu_indices(len(x), k=1)
    else:
        filas, columnas = np.indices(z.shape)
        filas, columnas = filas.ravel(), columnas.ravel()
    return pd.DataFrame(
        {
            "Variable A": y[filas],
            "Variable B": x[columnas],
            _encabezado(medida, ("Variable A", "Variable B")): z[filas, columnas],
        }
    )


def _tabla_atipicos(figura: Figura, trazas: tuple) -> pd.DataFrame:
    variable = nombre_legible(figura.variable)
    caja = trazas[0]
    muestras = _valores(caja.y if caja.orientation == "v" or caja.x is None else caja.x)
    tabla = pd.DataFrame({variable: muestras})
    # Una marca es una de las muestras de la caja. Conserva las repeticiones reales del valor.
    marcas = defaultdict(deque)
    for traza in trazas[1:]:
        puntos = traza.y if caja.orientation == "v" or caja.x is None else traza.x
        for valor in _valores(puntos):
            marcas[valor].append(traza.name)
    tabla[_encabezado("Detección", (variable,))] = [
        marcas[v].popleft() if marcas.get(v) else "Sin marcar" for v in muestras
    ]
    return tabla


def tabla_grafico(figura: Figura) -> pd.DataFrame:
    """Devuelve los valores representados, sin duplicar muestras, ajustes o pares simétricos."""
    grafico = figura.figura
    trazas = grafico.data
    if not trazas:
        return pd.DataFrame()

    primera = trazas[0]
    if primera.type == "heatmap":
        return _tabla_mapa(primera, figura.id in {"mapa-calor", "cramer"})
    histograma = next((t for t in trazas if t.type == "histogram"), None)
    if histograma is not None:
        muestras = (
            histograma.y if histograma.orientation == "h" or histograma.x is None else histograma.x
        )
        columna = figura.variable or histograma.name or "Valor"
        return pd.DataFrame({nombre_legible(columna): _valores(muestras)})
    if figura.variable and figura.id.startswith("atip-") and primera.type == "box":
        return _tabla_atipicos(figura, trazas)

    eje_x = nombre_legible(grafico.layout.xaxis.title.text or "X")
    eje_y = nombre_legible(grafico.layout.yaxis.title.text or "Y")
    if primera.type == "bar" and figura.variable:
        categoria = nombre_legible(figura.variable)
        conteo = _encabezado("Número de registros", (categoria,))
        categorias, conteos = (
            (primera.y, primera.x) if primera.orientation == "h" else (primera.x, primera.y)
        )
        return pd.DataFrame({categoria: _valores(categorias), conteo: _valores(conteos)})

    eje_y = _encabezado(eje_y, (eje_x,))
    agrupa = figura.id.startswith("grupos-")
    isolation_forest = figura.id == "atip-if" and figura.variable is None
    grupo = _encabezado("Grupo" if agrupa else "Detección", (eje_x, eje_y))
    puntaje = _encabezado("Puntaje de anomalía", (eje_x, eje_y, grupo))
    es_temporal = figura.id.startswith("tend-") or (
        figura.variable is not None and primera.type == "scatter"
    )
    tablas = []
    # Solo estas dos familias dividen sus observaciones en varias trazas.
    for traza in trazas if agrupa or isolation_forest else (primera,):
        x = _valores(traza.x)
        if es_temporal:
            x = pd.to_datetime(x)
        tabla = pd.DataFrame({eje_x: x, eje_y: _valores(traza.y)})
        if agrupa or isolation_forest:
            tabla[grupo] = traza.name
        if isolation_forest and traza.marker.colorscale and traza.marker.color is not None:
            tabla[puntaje] = _valores(traza.marker.color)
        tablas.append(tabla)
    return pd.concat(tablas, ignore_index=True) if len(tablas) > 1 else tablas[0]
