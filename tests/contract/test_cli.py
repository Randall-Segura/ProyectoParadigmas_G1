"""Contrato de la línea de comandos, subcomando ``analizar``."""

import pytest

from autoeda.cli import main


def test_codigo_0_con_archivo_valido(df_tipos_mixtos, escribir_csv, capsys):
    assert main(["analizar", str(escribir_csv(df_tipos_mixtos))]) == 0
    salida = capsys.readouterr().out
    assert "Dataset: datos.csv" in salida
    assert "Resumen ejecutivo:" in salida


def test_codigo_1_si_ningun_archivo_se_analiza(tmp_path, capsys):
    roto = tmp_path / "roto.csv"
    roto.write_bytes(b"")
    assert main(["analizar", str(roto)]) == 1
    assert "vacío" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [
        ["--tipo", "edad"],
        ["--tipo", "edad=decimal"],
        ["--excluir", "no_existe"],
        ["--tipo", "no_existe=numerica"],
        ["--opcion-desconocida"],
    ],
)
def test_codigo_2_argumentos_invalidos(df_tipos_mixtos, escribir_csv, extra):
    assert main(["analizar", str(escribir_csv(df_tipos_mixtos)), *extra]) == 2


def test_tipo_y_excluir_validos(df_tipos_mixtos, escribir_csv, capsys):
    ruta = str(escribir_csv(df_tipos_mixtos))
    assert main(["analizar", ruta, "--tipo", "nivel=numerica", "--excluir", "comentario"]) == 0


def test_silencioso_sin_stdout(df_tipos_mixtos, escribir_csv, capsys):
    assert main(["analizar", str(escribir_csv(df_tipos_mixtos)), "--silencioso"]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("k,esperado", [("3", 0), ("1", 2), ("99", 2), ("tres", 2)])
def test_opcion_k(df_grupos_3, escribir_csv, capsys, k, esperado):
    assert main(["analizar", str(escribir_csv(df_grupos_3)), "--k", k]) == esperado
