"""Contrato de la API pública."""

import inspect
import socket

import pytest

import autoeda
from autoeda import Ajustes, ResultadoAnalisis, TipoVariable, analizar


def test_firma_de_analizar():
    parametros = inspect.signature(analizar).parameters
    assert list(parametros) == ["rutas", "ajustes", "apilar"]
    assert parametros["ajustes"].default is None
    assert parametros["apilar"].default is None


def test_exporta_api_publica():
    for nombre in ("analizar", "Ajustes", "ResultadoAnalisis", "TipoVariable"):
        assert hasattr(autoeda, nombre)


@pytest.mark.parametrize("rutas", [[], "no_existe.csv", ["a.csv", "b.xlsx"]])
def test_valueerror_sin_archivos_validos(rutas):
    with pytest.raises(ValueError):
        analizar(rutas)


def test_archivo_danado_no_lanza(tmp_path, df_correlacion, escribir_csv):
    roto = tmp_path / "roto.xlsx"
    roto.write_bytes(b"no es excel")
    resultado = analizar([roto, escribir_csv(df_correlacion)])
    assert isinstance(resultado, ResultadoAnalisis)
    assert len(resultado.resultados) == 1
    assert [a.dataset for a in resultado.errores_archivo] == ["roto.xlsx"]


@pytest.mark.parametrize(
    "ajustes",
    [
        Ajustes(columnas_excluidas=frozenset({"no_existe"})),
        Ajustes(tipos_forzados={"no_existe": TipoVariable.NUMERICA}),
        Ajustes(columnas_excluidas=frozenset({"inversion_publicidad", "ventas", "ruido"})),
        Ajustes(k_grupos=1),
        Ajustes(k_grupos=11),
    ],
)
def test_ajustes_invalidos(df_correlacion, escribir_csv, ajustes):
    with pytest.raises(ValueError):
        analizar(escribir_csv(df_correlacion), ajustes)


def test_ajustes_globales_se_aplican_donde_existe_la_columna(df_correlacion, df_eta2, escribir_csv):
    rutas = [escribir_csv(df_correlacion, "a.csv"), escribir_csv(df_eta2, "b.csv")]
    resultado = analizar(rutas, Ajustes(columnas_excluidas=frozenset({"ruido"})))
    assert resultado.resultado("a.csv").dataset.variable("ruido").excluida


def test_sin_acceso_a_red(monkeypatch, df_tipos_mixtos, escribir_csv):
    def _bloqueado(*args, **kwargs):
        raise AssertionError("El análisis intentó abrir una conexión de red")

    monkeypatch.setattr(socket, "socket", _bloqueado)
    monkeypatch.setattr(socket, "create_connection", _bloqueado)
    analizar(escribir_csv(df_tipos_mixtos))
