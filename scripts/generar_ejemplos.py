"""Genera los datasets de ejemplo en datos/ejemplos/ con patrones sembrados conocidos.

- clientes.csv: 3 grupos en edad × ingresos; r ≈ 0.87 entre inversion_publicidad y ventas;
  region explica ≈ 42% de costo_logistico; 15 duplicados; 3% de faltantes.
- consumo_electrico.csv (separador ';' y coma decimal): 5% de atípicos en consumo_mensual y
  tendencia creciente en el tiempo.
- ventas_2026_01..03.xlsx: mismas columnas, para probar el apilado.

Uso: uv run python scripts/generar_ejemplos.py
"""

from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 42
DESTINO = Path(__file__).resolve().parent.parent / "datos" / "ejemplos"
FECHA_FIJA = datetime(2026, 1, 1)


def clientes(rng: np.random.Generator) -> pd.DataFrame:
    n = 1000
    grupo = rng.choice(3, size=n, p=[0.40, 0.35, 0.25])
    edad = np.array([25, 42, 65])[grupo] + rng.normal(0, 3, n)
    ingresos = np.array([1500, 4500, 2800])[grupo] + rng.normal(0, 250, n)
    inversion = np.array([150, 850, 450])[grupo] + rng.normal(0, 90, n)
    ventas = 1000 + 3 * inversion + rng.normal(0, 530, n)
    premium = rng.random(n) < np.array([0.1, 0.6, 0.3])[grupo]

    regiones = np.array(["Norte", "Sur", "Este", "Oeste"])
    region = rng.choice(regiones, n)
    efecto = (
        pd.Series(region).map({"Norte": -1.0, "Sur": 1.0, "Este": 0.0, "Oeste": 0.0}).to_numpy()
    )
    costo = 100 + 20 * (efecto + rng.normal(0, np.sqrt(0.69), n))

    fechas = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    df = pd.DataFrame(
        {
            "id_cliente": [f"C{i:05d}" for i in range(1, n + 1)],
            "fecha_alta": fechas.strftime("%d/%m/%Y"),
            "edad": edad.round().astype(int),
            "ingresos": ingresos.round(2),
            "region": region,
            "es_premium": np.where(premium, "sí", "no"),
            "inversion_publicidad": inversion.round(2),
            "ventas": ventas.round(2),
            "costo_logistico": costo.round(2),
        }
    )
    for columna in ("costo_logistico", "es_premium"):
        faltantes = rng.choice(n, size=int(n * 0.03), replace=False)
        df[columna] = df[columna].astype(object)
        df.loc[faltantes, columna] = None
    duplicados = df.sample(15, random_state=SEMILLA)
    return pd.concat([df, duplicados]).sample(frac=1, random_state=SEMILLA).reset_index(drop=True)


def consumo_electrico(rng: np.random.Generator) -> pd.DataFrame:
    n = 1000
    fechas = pd.date_range("2022-01-01", periods=n, freq="D")
    tendencia = np.linspace(250, 350, n)
    consumo = tendencia + rng.normal(0, 25, n)
    atipicos = rng.choice(n, size=50, replace=False)
    consumo[atipicos] = tendencia[atipicos] + rng.choice([-1, 1], 50) * rng.uniform(150, 250, 50)
    return pd.DataFrame(
        {
            "fecha": fechas.strftime("%Y-%m-%d"),
            "tarifa": rng.choice(["residencial", "comercial"], n, p=[0.7, 0.3]),
            "temperatura": rng.normal(20, 6, n).round(1),
            "consumo_mensual": consumo.round(2),
        }
    )


def ventas_mes(rng: np.random.Generator, mes: int) -> pd.DataFrame:
    n = 300
    productos = {"Laptop": 900, "Monitor": 250, "Teclado": 40, "Mouse": 25, "Impresora": 180}
    producto = rng.choice(list(productos), n)
    cantidad = rng.integers(1, 10, n)
    precio = np.array([productos[p] for p in producto]) * rng.uniform(0.9, 1.1, n)
    dias = rng.integers(1, 29, n)
    return pd.DataFrame(
        {
            "fecha": [pd.Timestamp(2026, mes, int(d)) for d in dias],
            "producto": producto,
            "vendedor": rng.choice(["Ana", "Luis", "Marta", "Pedro"], n),
            "cantidad": cantidad,
            "precio_unitario": precio.round(2),
            "total": (cantidad * precio).round(2),
        }
    )


def main() -> None:
    rng = np.random.default_rng(SEMILLA)
    DESTINO.mkdir(parents=True, exist_ok=True)
    clientes(rng).to_csv(DESTINO / "clientes.csv", index=False)
    consumo_electrico(rng).to_csv(
        DESTINO / "consumo_electrico.csv", sep=";", decimal=",", index=False
    )
    for mes in (1, 2, 3):
        guardar_excel(ventas_mes(rng, mes), DESTINO / f"ventas_2026_{mes:02d}.xlsx", "ventas")
    print(f"Datasets de ejemplo generados en {DESTINO}")


def guardar_excel(df: pd.DataFrame, ruta: Path, hoja: str) -> None:
    """Escribe un .xlsx idéntico byte a byte en cada ejecución.

    Excel guarda la fecha de creación en sus propiedades y en cada entrada del zip; se fijan
    ambas para que regenerar los ejemplos no deje archivos modificados en git.
    """
    with pd.ExcelWriter(ruta, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=hoja)
        writer.book.properties.created = FECHA_FIJA
    contenido = io.BytesIO(ruta.read_bytes())
    # openpyxl pone la fecha actual en "modified" al guardar; se reemplaza por la fija.
    fecha_xml = FECHA_FIJA.strftime("%Y-%m-%dT%H:%M:%SZ").encode()
    patron_modificado = re.compile(rb"(<dcterms:modified[^>]*>)[^<]*(</dcterms:modified>)")
    with (
        zipfile.ZipFile(contenido) as origen,
        zipfile.ZipFile(ruta, "w", zipfile.ZIP_DEFLATED) as destino,
    ):
        for entrada in origen.infolist():
            info = zipfile.ZipInfo(entrada.filename, date_time=FECHA_FIJA.timetuple()[:6])
            info.compress_type = zipfile.ZIP_DEFLATED
            datos = origen.read(entrada.filename)
            if entrada.filename == "docProps/core.xml":
                datos = patron_modificado.sub(rb"\g<1>" + fecha_xml + rb"\g<2>", datos)
            destino.writestr(info, datos)


if __name__ == "__main__":
    main()
