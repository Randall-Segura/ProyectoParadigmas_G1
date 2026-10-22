"""Escenarios de aceptación con varios archivos y apilado."""

import numpy as np
import pandas as pd
import pytest

from autoeda import analizar
from autoeda.cli import main
from autoeda.modelos import TipoVariable
from autoeda.pipeline import detectar_grupos_apilables

COLUMNA_ORIGEN = "archivo de origen"


def _ventas(mes: int, n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(mes)
    return pd.DataFrame(
        {
            "producto": rng.choice(["A", "B", "C"], n),
            "cantidad": rng.normal(10, 2, n).round(2),
            "total": rng.normal(500, 50, n).round(2),
        }
    )


@pytest.fixture
def ventas(escribir_csv):
    rutas = [escribir_csv(_ventas(m), f"ventas_{m}.csv") for m in (1, 2, 3)]
    # mismo conjunto de columnas en otro orden
    rutas[2].write_text(
        pd.read_csv(rutas[2])[["total", "producto", "cantidad"]].to_csv(index=False),
        encoding="utf-8",
    )
    return rutas


def test_analiza_cada_archivo_por_separado(ventas):
    resultado = analizar(ventas)
    assert [r.dataset.nombre for r in resultado.resultados] == [
        "ventas_1.csv",
        "ventas_2.csv",
        "ventas_3.csv",
    ]


def test_detecta_apilables_y_apila(ventas, df_correlacion, escribir_csv):
    otro = escribir_csv(df_correlacion, "clientes.csv")
    previo = analizar([*ventas, otro])
    assert previo.apilables == [["ventas_1.csv", "ventas_2.csv", "ventas_3.csv"]]

    resultado = analizar([*ventas, otro], apilar=previo.apilables)
    apilado = resultado.resultado("Apilado (3 archivos)")
    ds = apilado.dataset
    assert ds.filas_originales == 240
    assert list(ds.datos_originales.columns) == ["producto", "cantidad", "total", COLUMNA_ORIGEN]
    origen = ds.variable(COLUMNA_ORIGEN)
    assert origen.tipo_final is TipoVariable.CATEGORICA
    assert set(ds.datos_limpios[COLUMNA_ORIGEN]) == {"ventas_1.csv", "ventas_2.csv", "ventas_3.csv"}
    assert any(t.accion == "apilar" for t in ds.registro_limpieza)
    assert len(ds.fuentes) == 3


def test_tipos_en_conflicto_usan_el_mas_general(escribir_csv):
    a = pd.DataFrame({"codigo": np.arange(60) * 1.5, "valor": np.arange(60.0)})
    b = pd.DataFrame({"codigo": ["x", "y", "z"] * 20, "valor": np.arange(60.0)})
    rutas = [escribir_csv(a, "a.csv"), escribir_csv(b, "b.csv")]
    resultado = analizar(rutas, apilar=[["a.csv", "b.csv"]])
    ds = resultado.resultado("Apilado (2 archivos)").dataset
    assert ds.variable("codigo").tipo_detectado is TipoVariable.CATEGORICA
    detalle = " ".join(t.detalle for t in ds.registro_limpieza)
    assert "codigo" in detalle and "tipo más general" in detalle


def test_columnas_distintas_no_son_apilables(df_correlacion, df_eta2, escribir_csv):
    rutas = [escribir_csv(df_correlacion, "a.csv"), escribir_csv(df_eta2, "b.csv")]
    resultado = analizar(rutas)
    assert resultado.apilables == []
    with pytest.raises(ValueError):
        analizar(rutas, apilar=[["a.csv", "b.csv"]])


def test_archivo_danado_no_impide_los_demas(ventas, tmp_path):
    roto = tmp_path / "roto.xlsx"
    roto.write_bytes(b"no es excel")
    resultado = analizar([*ventas, roto])
    assert len(resultado.resultados) == 3
    assert [e.dataset for e in resultado.errores_archivo] == ["roto.xlsx"]


def test_detectar_grupos_sin_analizar(ventas):
    assert detectar_grupos_apilables(ventas) == [["ventas_1.csv", "ventas_2.csv", "ventas_3.csv"]]


def test_cli_apilar(ventas, capsys):
    assert (
        main(["analizar", *map(str, ventas), "--apilar", "-o", str(ventas[0].parent / "r.html")])
        == 0
    )
    assert "Dataset: Apilado (3 archivos)" in capsys.readouterr().out
