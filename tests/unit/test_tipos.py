import pandas as pd
import pytest

from autoeda.carga import cargar
from autoeda.modelos import Ajustes, TipoVariable
from autoeda.tipos import convertir, detectar_tipo, tipar_dataset


def test_detecta_tipos_en_columnas_mixtas(df_tipos_mixtos, tipos_esperados):
    aciertos = sum(
        detectar_tipo(df_tipos_mixtos[c]).value == esperado
        for c, esperado in tipos_esperados.items()
    )
    assert aciertos / len(tipos_esperados) >= 0.95


def test_detecta_tipos_tras_leer_csv(df_tipos_mixtos, tipos_esperados, escribir_csv):
    ruta = escribir_csv(df_tipos_mixtos, sep=";")
    ds = cargar(ruta)[0][0]
    tipar_dataset(ds, Ajustes())
    detectados = {v.nombre: v.tipo_detectado.value for v in ds.variables}
    assert detectados == tipos_esperados


@pytest.mark.parametrize(
    "valores,esperado",
    [
        (["1.234,50", "2.000,00", "15,75"], [1234.5, 2000.0, 15.75]),
        (["1,234.50", "2,000.00", "15.75"], [1234.5, 2000.0, 15.75]),
        (["45%", "10%", "0%"], [45.0, 10.0, 0.0]),
        (["$500", "€1.200", "$ 3"], [500.0, 1200.0, 3.0]),
        (["₡17.875", "₡0", "₡1.250.000"], [17875.0, 0.0, 1250000.0]),
        (["¢5.000", "¢11.016,08", "-¢250"], [5000.0, 11016.08, -250.0]),
    ],
)
def test_convierte_numeros_con_formato(valores, esperado):
    serie = pd.Series(valores * 10)
    assert detectar_tipo(serie) is TipoVariable.NUMERICA
    convertida, transformacion = convertir(serie, TipoVariable.NUMERICA)
    assert convertida.iloc[:3].tolist() == pytest.approx(esperado)
    assert transformacion is not None and transformacion.accion == "convertir_tipo"


@pytest.mark.parametrize(
    "valores",
    [["sí", "no"], ["Si", "NO"], ["true", "false"], ["1", "0"], ["S", "N"], ["verdadero", "falso"]],
)
def test_detecta_logicas(valores):
    assert detectar_tipo(pd.Series(valores * 20)) is TipoVariable.LOGICA


@pytest.mark.parametrize("dtype", ["object", "str"])
def test_logica_conserva_vacios(dtype):
    serie = pd.Series(["sí", None, "no", "sí", None] * 10, dtype=dtype)
    convertida, _ = convertir(serie, TipoVariable.LOGICA)
    assert convertida.isna().sum() == 20
    assert convertida.dropna().tolist() == [True, False, True] * 10


def test_logica_vacios_tras_leer_csv(escribir_csv):
    df = pd.DataFrame({"activo": ["sí", "no", None, "sí"] * 25, "x": range(100)})
    ds = cargar(escribir_csv(df))[0][0]
    tipar_dataset(ds, Ajustes())
    assert ds.variable("activo").tipo_final is TipoVariable.LOGICA
    assert ds.datos_limpios["activo"].isna().sum() == 25


def test_fechas_en_varios_formatos():
    assert (
        detectar_tipo(pd.Series(["2024-01-15", "2024-02-20", "2024-03-05"] * 10))
        is TipoVariable.TEMPORAL
    )
    assert (
        detectar_tipo(pd.Series(["15/01/2024", "20/02/2024", "31/03/2024"] * 10))
        is TipoVariable.TEMPORAL
    )


def test_tipo_forzado_reemplaza_detectado(df_tipos_mixtos, escribir_csv):
    ds = cargar(escribir_csv(df_tipos_mixtos))[0][0]
    tipar_dataset(ds, Ajustes(tipos_forzados={"nivel": TipoVariable.NUMERICA}))
    nivel = ds.variable("nivel")
    assert nivel.tipo_detectado is TipoVariable.CATEGORICA
    assert nivel.tipo_final is TipoVariable.NUMERICA
    assert pd.api.types.is_numeric_dtype(ds.datos_limpios["nivel"])
