"""Las lecturas del gráfico deben corresponder al perfil o al modelo que representa."""

import numpy as np
import pandas as pd
import pytest

from autoeda.app.lectura_grafico import lectura_grafico, nombre_legible
from autoeda.descriptivo import describir
from autoeda.hallazgos import id_figura_relacion
from autoeda.modelos import (
    Atipico,
    Dataset,
    Figura,
    Fuerza,
    Grupo,
    MetodoAtipico,
    MetodoGrupo,
    Relacion,
    ResultadoAgrupamiento,
    ResultadoAtipicos,
    ResultadoDataset,
    ResultadoRelaciones,
    TipoRelacion,
    TipoVariable,
    Variable,
)


def _figura(id_figura, variable=None):
    return Figura(id_figura, "Vista original", "Sección", None, variable)


def _relacion(tipo, a, b, medida, valor):
    return Relacion(tipo, a, b, medida, valor, 0.001, 0.002, 1205, Fuerza.FUERTE, True)


def test_perfiles_con_unidades_categorias_y_faltantes():
    tabla = pd.DataFrame(
        {
            "Coste_USD (€)": [1234.50, 1234.54, 1234.52, np.nan],
            "etiqueta": ["<Norte_1>", None, None, "<Norte_1>"],
            "día_de_Alta": pd.to_datetime(["2025-12-30", "2026-01-01", None, "2026-01-02"]),
        }
    )
    tipos = (TipoVariable.NUMERICA, TipoVariable.CATEGORICA, TipoVariable.TEMPORAL)
    variables = [
        Variable(c, tipo, tipo, n_faltantes=int(tabla[c].isna().sum()))
        for c, tipo in zip(tabla, tipos, strict=True)
    ]
    ds = Dataset("prueba", [], tabla, tabla, variables)
    describir(ds)
    r = ResultadoDataset(ds)
    numerica, categorica, temporal = [lectura_grafico(r, _figura(f"var-{n}", n)) for n in tabla]
    assert numerica.titulo == "Distribución de Coste USD (€)"
    assert (numerica.valor, numerica.detalle) == ("1.234,52", "3 valores presentes")
    assert (categorica.valor, categorica.detalle) == ("<Norte_1>", "2 registros · 50 % del total")
    assert (temporal.valor, temporal.detalle) == ("3", "30 dic 2025 – 2 ene 2026")
    assert nombre_legible("_IVA_%") == "_IVA %"


@pytest.mark.parametrize(
    ("tipo", "medida", "dato", "etiqueta", "valor"),
    [
        (TipoRelacion.NUM_NUM, "spearman", -0.8204, "Correlación de Spearman", "-0,82"),
        (TipoRelacion.NUM_NUM, "pearson", 0.7678, "Correlación de Pearson", "0,77"),
        (
            TipoRelacion.TEMPORAL,
            "spearman_tiempo",
            -0.64,
            "Correlación con el tiempo · Spearman",
            "-0,64",
        ),
        (TipoRelacion.CAT_NUM, "eta2", 0.2141, "Varianza entre categorías (η²)", "21,41 %"),
    ],
)
def test_lectura_del_par_usa_medida_y_filas_originales(tipo, medida, dato, etiqueta, valor):
    par = _relacion(tipo, "lunes-festivo", "Precio_USD", medida, dato)
    r = ResultadoDataset(Dataset("tabla", [], pd.DataFrame()))
    r.relaciones = ResultadoRelaciones(relaciones=[par])
    figura = _figura(id_figura_relacion(tipo, par.variable_a, par.variable_b))
    lectura = lectura_grafico(r, figura)
    assert (lectura.etiqueta, lectura.valor, lectura.detalle) == (
        etiqueta,
        valor,
        "1.205 pares analizados",
    )


def test_mapa_compara_el_modulo_del_coeficiente_mostrado_y_omite_la_diagonal():
    nombres = ["Coste_USD", "ventas", "saldo_sin_IVA"]
    pearson = pd.DataFrame(np.eye(3), columns=nombres, index=nombres)
    spearman = pd.DataFrame(
        [[1, 0.72, np.nan], [0.72, 1, -0.93], [np.nan, -0.93, 1]], columns=nombres, index=nombres
    )
    r = ResultadoDataset(Dataset("tabla", [], pd.DataFrame()))
    r.relaciones = ResultadoRelaciones(
        matriz_pearson=pearson,
        matriz_spearman=spearman,
        relaciones=[_relacion(TipoRelacion.NUM_NUM, *nombres[:2], "spearman", 0.72)],
    )
    mapa = lectura_grafico(r, _figura("mapa-calor"))
    assert (mapa.etiqueta, mapa.valor, mapa.detalle) == (
        "Correlación más fuerte · Spearman",
        "-0,93",
        "ventas y saldo sin IVA",
    )


def test_mapa_categorico_no_elige_una_autocorrelacion_ni_una_relacion_numerica():
    r = ResultadoDataset(Dataset("tabla", [], pd.DataFrame()))
    r.relaciones = ResultadoRelaciones(
        relaciones=[
            _relacion(TipoRelacion.CAT_CAT, "zona", "canal", "cramer_v", 0.39),
            _relacion(TipoRelacion.CAT_CAT, "zona", "region", "cramer_v", 0.81),
            _relacion(TipoRelacion.NUM_NUM, "coste", "ingreso", "pearson", 0.99),
        ]
    )
    cramer = lectura_grafico(r, _figura("cramer"))
    assert (cramer.valor, cramer.detalle) == ("0,81", "zona y region")


def test_atipicos_no_duplican_registros_y_dbscan_excluye_ruido():
    tipo = TipoVariable.NUMERICA
    ds = Dataset(
        "archivo", [], pd.DataFrame(index=range(4)), variables=[Variable("if", tipo, tipo)]
    )
    r = ResultadoDataset(ds)
    r.atipicos = ResultadoAtipicos(
        registros=[
            Atipico(0, {MetodoAtipico.ZSCORE, MetodoAtipico.IQR}, ["if"]),
            Atipico(1, {MetodoAtipico.ISOLATION_FOREST, MetodoAtipico.IQR}, ["if"]),
            Atipico(2, {MetodoAtipico.IQR}, ["otra"]),
        ]
    )
    r.agrupamientos = [
        ResultadoAgrupamiento(
            MetodoGrupo.DBSCAN, {}, "", None, [0, 0, 0, -1], [Grupo(-1, 1, 25), Grupo(0, 3, 75)], []
        )
    ]
    # La variable «if» y el gráfico multivariado comparten el id histórico.
    assert lectura_grafico(r, _figura("atip-if", "if")).valor == "2"
    assert lectura_grafico(r, _figura("atip-if")).valor == "1"
    grupos = lectura_grafico(r, _figura("grupos-dbscan"))
    assert (grupos.valor, grupos.detalle) == ("1", "4 registros · 1 sin grupo")


def test_id_de_par_ambiguo_recurre_a_un_dato_del_conjunto():
    r = ResultadoDataset(Dataset("Conjunto", [], pd.DataFrame(index=range(2))))
    r.relaciones = ResultadoRelaciones(
        relaciones=[
            _relacion(TipoRelacion.NUM_NUM, "a-b", "c", "pearson", -0.8),
            _relacion(TipoRelacion.NUM_NUM, "a", "b-c", "pearson", 0.9),
        ]
    )
    ambiguo = lectura_grafico(r, _figura("disp-a-b-c"))
    assert (ambiguo.titulo, ambiguo.etiqueta, ambiguo.valor) == (
        "Vista original",
        "Registros del conjunto",
        "2",
    )
