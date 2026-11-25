"""Regenera las miniaturas de los ejemplos a partir de los datos de ejemplo.

Uso: uv run python scripts/generar_graficos_portada.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "datos" / "ejemplos"
DESTINO = RAIZ / "src" / "autoeda" / "app" / "assets"
TAMANO_BANDA = (900, 195)


def guardar(imagen, nombre, tamano):
    imagen = imagen.resize(tamano, Image.Resampling.LANCZOS)
    paleta = imagen.quantize(colors=200, method=Image.Quantize.FASTOCTREE)
    paleta.save(DESTINO / nombre, optimize=True)


def banda(series, nombre, color, tipo):
    ancho, alto = TAMANO_BANDA
    imagen = Image.new("RGBA", TAMANO_BANDA)
    dibujo = ImageDraw.Draw(imagen)
    izq, der, arriba, base = 8, ancho - 8, 14, alto - 8
    for nivel in np.linspace(arriba, base, 4):
        dibujo.line([(izq, nivel), (der, nivel)], fill=(*color, 34), width=2)
    minimo = min(s.min() for s in series) * 0.94 if tipo == "linea" else 0
    maximo = max(s.max() for s in series)
    hueco = 18
    unidad = (der - izq - hueco * (len(series) - 1)) / sum(len(s) for s in series)
    cursor = izq
    for serie in series:
        niveles = base - (base - arriba) * (np.asarray(serie) - minimo) / (maximo - minimo)
        centros = cursor + (np.arange(len(serie)) + 0.5) * unidad
        if tipo == "linea":
            puntos = list(zip(centros, niveles, strict=True))
            dibujo.polygon([*puntos, (centros[-1], base), (centros[0], base)], fill=(*color, 26))
            dibujo.line(puntos, fill=(*color, 255), width=5, joint="curve")
            for x, y in puntos:
                dibujo.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(*color, 255))
        else:
            for x, y in zip(centros, niveles, strict=True):
                if y < base:
                    medio = unidad * 0.38
                    dibujo.rectangle((x - medio, y, x + medio, base), fill=(*color, 218))
        cursor += len(serie) * unidad + hueco
    guardar(imagen, nombre, TAMANO_BANDA)


def main():
    DESTINO.mkdir(parents=True, exist_ok=True)
    clientes = pd.read_csv(DATOS / "clientes.csv").drop_duplicates()
    conteos, _ = np.histogram(clientes.ingresos.dropna(), bins=38)
    banda([conteos], "clientes.png", (43, 104, 77), "barras")

    consumo = pd.read_csv(
        DATOS / "consumo_electrico.csv", sep=";", decimal=",", parse_dates=["fecha"]
    )
    mensual = consumo.resample("MS", on="fecha").consumo_mensual.mean()
    banda([mensual], "consumo.png", (52, 127, 112), "linea")

    meses = []
    for archivo in sorted(DATOS.glob("ventas_2026_*.xlsx")):
        ventas = pd.read_excel(archivo)
        inicio = ventas.fecha.min().to_period("M").start_time
        dias = pd.date_range(inicio, inicio + pd.offsets.MonthEnd(0))
        meses.append(ventas.groupby("fecha").total.sum().reindex(dias, fill_value=0))
    banda(meses, "ventas.png", (104, 139, 75), "barras")


if __name__ == "__main__":
    main()
