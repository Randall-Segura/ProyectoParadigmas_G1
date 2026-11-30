"""Montos en colones y celdas en blanco leídos desde CSV."""

import pandas as pd
import pytest

from autoeda.carga import cargar
from autoeda.modelos import Ajustes, TipoVariable
from autoeda.tipos import tipar_dataset


def _tipar(ruta):
    ds = cargar(ruta)[0][0]
    tipar_dataset(ds, Ajustes())
    return ds, {v.nombre: v for v in ds.variables}


def test_montos_en_colones_son_numericos(tmp_path):
    ruta = tmp_path / "visitas.csv"
    filas = ["₡17.875", "₡14.942", "₡0", "₡1.250.000", ""] * 10
    pd.DataFrame({"pago (CRC)": filas, "zona": ["Jacó", "Quepos"] * 25}).to_csv(ruta, index=False)
    ds, variables = _tipar(ruta)
    assert variables["pago (CRC)"].tipo_final is TipoVariable.NUMERICA
    assert ds.datos_limpios["pago (CRC)"].iloc[:5].tolist()[:4] == [
        17875.0,
        14942.0,
        0.0,
        1250000.0,
    ]


def test_miles_con_punto_sin_simbolo_no_se_leen_como_decimales(tmp_path):
    ruta = tmp_path / "precios.csv"
    ruta.write_text("precio\n" + "60.000\n15.000\n125.000\n8.500\n" * 5, encoding="utf-8")
    ds, variables = _tipar(ruta)
    assert variables["precio"].tipo_final is TipoVariable.NUMERICA
    assert ds.datos_limpios["precio"].iloc[:4].tolist() == [60000.0, 15000.0, 125000.0, 8500.0]


def test_decimales_con_punto_se_conservan(tmp_path):
    ruta = tmp_path / "medidas.csv"
    ruta.write_text("medida\n" + "1.5\n2.25\n3.75\n10.5\n" * 5, encoding="utf-8")
    ds, _ = _tipar(ruta)
    assert ds.datos_limpios["medida"].iloc[:4].tolist() == pytest.approx([1.5, 2.25, 3.75, 10.5])


def test_celdas_solo_con_espacios_son_vacias(tmp_path):
    ruta = tmp_path / "espacios.csv"
    ruta.write_text('km,pago\n45,  \n,   \n65," $ 17,55 "\n' + ",  \n" * 7, encoding="utf-8")
    ds = cargar(ruta)[0][0]
    assert ds.datos_originales["pago"].notna().sum() == 1
