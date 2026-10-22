"""Fixtures de datos sintéticos con semilla fija y patrones sembrados conocidos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SEMILLA = 42


def _rng() -> np.random.Generator:
    return np.random.default_rng(SEMILLA)


@pytest.fixture
def df_tipos_mixtos() -> pd.DataFrame:
    """Una columna por cada tipo detectable, con formatos difíciles."""
    rng = _rng()
    n = 200
    fechas = pd.date_range("2024-01-01", periods=n, freq="D")
    montos = rng.uniform(100, 5000, n)
    return pd.DataFrame(
        {
            "edad": rng.integers(18, 80, n).astype(float),
            "nivel": rng.integers(1, 6, n),
            "region": rng.choice(["Norte", "Sur", "Este", "Oeste"], n),
            "fecha_alta": fechas.strftime("%d/%m/%Y"),
            "activo": rng.choice(["sí", "no"], n),
            "precio": [
                f"${m:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".") for m in montos
            ],
            "descuento": [f"{p}%" for p in rng.integers(0, 60, n)],
            "id_cliente": [f"C{i:05d}" for i in range(n)],
            "comentario": [f"comentario libre número {i} con texto variado" for i in range(n)],
            "año_consumo (€)": rng.normal(1200, 300, n).round(2),
        }
    )


TIPOS_ESPERADOS = {
    "edad": "numerica",
    "nivel": "categorica",
    "region": "categorica",
    "fecha_alta": "temporal",
    "activo": "logica",
    "precio": "numerica",
    "descuento": "numerica",
    "id_cliente": "identificador",
    "comentario": "texto",
    "año_consumo (€)": "numerica",
}


@pytest.fixture
def tipos_esperados() -> dict[str, str]:
    return dict(TIPOS_ESPERADOS)


@pytest.fixture
def df_correlacion() -> pd.DataFrame:
    """inversion_publicidad y ventas con r sembrado ≈ 0.87."""
    rng = _rng()
    n = 500
    r = 0.87
    x = rng.normal(0, 1, n)
    y = r * x + np.sqrt(1 - r**2) * rng.normal(0, 1, n)
    return pd.DataFrame(
        {
            "inversion_publicidad": 1000 + 200 * x,
            "ventas": 5000 + 800 * y,
            "ruido": rng.normal(0, 1, n),
        }
    )


@pytest.fixture
def df_eta2() -> pd.DataFrame:
    """region explica ≈ 42% de la variación de costo_logistico."""
    rng = _rng()
    regiones = np.array(["Norte", "Sur", "Este", "Oeste"])
    n = 800
    region = rng.choice(regiones, n)
    efectos = {"Norte": -1.0, "Sur": 1.0, "Este": 0.0, "Oeste": 0.0}
    efecto = np.array([efectos[r] for r in region])
    # var(efecto) = 0.5; eta2 = 0.5 / (0.5 + s2) = 0.42 → s2 ≈ 0.69
    costo = 100 + 20 * (efecto + rng.normal(0, np.sqrt(0.69), n))
    return pd.DataFrame({"region": region, "costo_logistico": costo})


@pytest.fixture
def df_atipicos() -> tuple[pd.DataFrame, list[int]]:
    """consumo_mensual con 5% de atípicos sembrados; devuelve (df, índices sembrados)."""
    rng = _rng()
    n = 1000
    consumo = rng.normal(300, 30, n)
    temperatura = rng.normal(20, 5, n)
    indices = sorted(rng.choice(n, size=50, replace=False).tolist())
    consumo[indices] = rng.choice([-1, 1], 50) * rng.uniform(150, 250, 50) + 300
    return pd.DataFrame({"consumo_mensual": consumo, "temperatura": temperatura}), indices


def _grupos(centros: list[tuple[float, float]], n_por_grupo: int) -> pd.DataFrame:
    rng = _rng()
    partes = []
    for i, (cx, cy) in enumerate(centros):
        partes.append(
            pd.DataFrame(
                {
                    "edad": rng.normal(cx, 2.0, n_por_grupo),
                    "ingresos": rng.normal(cy, 2.0, n_por_grupo),
                    "grupo_real": i,
                }
            )
        )
    return pd.concat(partes, ignore_index=True)


@pytest.fixture
def df_grupos_3() -> pd.DataFrame:
    return _grupos([(25, 20), (45, 60), (65, 30)], 150)


@pytest.fixture
def df_grupos_4() -> pd.DataFrame:
    return _grupos([(25, 20), (45, 60), (65, 30), (30, 80)], 150)


@pytest.fixture
def escribir_csv(tmp_path: Path):
    """Fábrica: escribe un DataFrame como CSV con separador y codificación dados."""

    def _escribir(
        df: pd.DataFrame, nombre: str = "datos.csv", sep: str = ",", encoding: str = "utf-8"
    ) -> Path:
        ruta = tmp_path / nombre
        df.to_csv(ruta, sep=sep, encoding=encoding, index=False)
        return ruta

    return _escribir


@pytest.fixture
def escribir_excel(tmp_path: Path):
    """Fábrica: escribe un dict {hoja: DataFrame} como .xlsx."""

    def _escribir(hojas: dict[str, pd.DataFrame], nombre: str = "datos.xlsx") -> Path:
        ruta = tmp_path / nombre
        with pd.ExcelWriter(ruta, engine="openpyxl") as writer:
            for hoja, df in hojas.items():
                df.to_excel(writer, sheet_name=hoja, index=False)
        return ruta

    return _escribir
