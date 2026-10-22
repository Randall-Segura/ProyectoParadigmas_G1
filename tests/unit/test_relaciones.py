import numpy as np
import pandas as pd
import pytest

from autoeda.carga import cargar
from autoeda.descriptivo import describir
from autoeda.limpieza import limpiar
from autoeda.modelos import Ajustes, Fuerza, TipoRelacion
from autoeda.relaciones import analizar_relaciones, coeficiente_mapa, cramer_v
from autoeda.tipos import tipar_dataset


def _relaciones(df, escribir_csv, nombre="datos.csv"):
    ds = cargar(escribir_csv(df, nombre))[0][0]
    tipar_dataset(ds, Ajustes())
    limpiar(ds, Ajustes())
    describir(ds)
    return analizar_relaciones(ds)


def _buscar(resultado, tipo, a, b):
    return next(
        r for r in resultado.relaciones if r.tipo is tipo and {r.variable_a, r.variable_b} == {a, b}
    )


def test_recupera_correlacion_sembrada(df_correlacion, escribir_csv):
    r = _relaciones(df_correlacion, escribir_csv)
    rel = _buscar(r, TipoRelacion.NUM_NUM, "inversion_publicidad", "ventas")
    assert rel.medida == "pearson"
    assert rel.valor == pytest.approx(0.87, abs=0.05)
    assert rel.fuerza is Fuerza.FUERTE
    assert rel.direccion == "positiva"
    assert rel.relevante
    ruido = _buscar(r, TipoRelacion.NUM_NUM, "ventas", "ruido")
    assert not ruido.relevante
    assert r.matriz_pearson.shape == (3, 3)
    assert r.matriz_spearman.shape == (3, 3)


def test_elige_spearman_con_asimetria(escribir_csv):
    rng = np.random.default_rng(1)
    x = rng.exponential(1.0, 400)
    df = pd.DataFrame({"x": x, "y": x**3 + rng.exponential(0.1, 400)})
    r = _relaciones(df, escribir_csv)
    rel = _buscar(r, TipoRelacion.NUM_NUM, "x", "y")
    assert rel.medida == "spearman"
    assert r.coeficiente_elegido[("x", "y")] == "spearman"
    assert coeficiente_mapa(r) == "spearman"


def test_eta_cuadrado_sembrado(df_eta2, escribir_csv):
    r = _relaciones(df_eta2, escribir_csv)
    rel = _buscar(r, TipoRelacion.CAT_NUM, "region", "costo_logistico")
    assert rel.medida == "eta2"
    assert rel.valor == pytest.approx(0.42, abs=0.05)
    assert rel.relevante
    assert rel.variable_a == "region"


def test_cramer_v_tabla_conocida():
    perfecta = pd.crosstab(pd.Series(list("aabb") * 50), pd.Series(list("xxyy") * 50))
    independiente = pd.crosstab(pd.Series(list("ab") * 100), pd.Series(list("xxyy") * 50))
    assert cramer_v(perfecta) == pytest.approx(1.0, abs=0.02)
    assert cramer_v(independiente) == pytest.approx(0.0, abs=0.02)


def test_asociacion_entre_categoricas(escribir_csv):
    rng = np.random.default_rng(3)
    plan = rng.choice(["básico", "pro"], 600)
    soporte = np.where(
        rng.random(600) < 0.85, np.where(plan == "pro", "prioritario", "normal"), "normal"
    )
    # gasto evita que la limpieza deje solo 4 filas únicas
    gasto = rng.normal(100, 10, 600)
    r = _relaciones(pd.DataFrame({"plan": plan, "soporte": soporte, "gasto": gasto}), escribir_csv)
    rel = _buscar(r, TipoRelacion.CAT_CAT, "plan", "soporte")
    assert rel.medida == "cramer_v"
    assert rel.valor >= 0.3 and rel.relevante


def test_benjamini_hochberg(df_tipos_mixtos, escribir_csv):
    r = _relaciones(df_tipos_mixtos, escribir_csv)
    assert r.relaciones
    for rel in r.relaciones:
        assert rel.p_ajustado >= rel.p_valor - 1e-12
        assert rel.p_ajustado <= 1


@pytest.mark.parametrize(
    "pendiente,esperado", [(1.0, "creciente"), (-1.0, "decreciente"), (0.0, "estable")]
)
def test_tendencia_temporal(escribir_csv, pendiente, esperado):
    rng = np.random.default_rng(5)
    n = 200
    fechas = pd.date_range("2024-01-01", periods=n, freq="D")
    valor = pendiente * np.arange(n) + rng.normal(0, 20, n)
    df = pd.DataFrame({"fecha": fechas.strftime("%Y-%m-%d"), "valor": valor})
    r = _relaciones(df, escribir_csv)
    rel = _buscar(r, TipoRelacion.TEMPORAL, "fecha", "valor")
    assert rel.variable_a == "fecha"
    assert rel.direccion == esperado
    assert rel.relevante is (esperado != "estable")


def test_usa_pares_completos(df_correlacion, escribir_csv):
    df = df_correlacion.copy()
    df.loc[:99, "ventas"] = np.nan
    r = _relaciones(df, escribir_csv)
    rel = _buscar(r, TipoRelacion.NUM_NUM, "inversion_publicidad", "ventas")
    assert rel.n_filas == len(df) - 100


def test_omite_con_menos_de_dos_numericas(df_eta2, escribir_csv):
    r = _relaciones(df_eta2, escribir_csv)
    assert r.matriz_pearson is None
    assert r.omitido_por and "numéricas" in r.omitido_por
    assert any(rel.tipo is TipoRelacion.CAT_NUM for rel in r.relaciones)
