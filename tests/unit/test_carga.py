import hashlib

import pandas as pd
import pytest

from autoeda.carga import cargar


def _hash(ruta) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_detecta_separador(df_correlacion, escribir_csv, sep):
    ruta = escribir_csv(df_correlacion, sep=sep)
    datasets, avisos = cargar(ruta)
    assert len(datasets) == 1
    assert list(datasets[0].datos_originales.columns) == list(df_correlacion.columns)
    assert datasets[0].fuentes[0].separador == sep
    assert not avisos


@pytest.mark.parametrize("encoding", ["utf-8", "latin-1"])
def test_detecta_codificacion(escribir_csv, encoding):
    df = pd.DataFrame({"región": ["Señor", "Ñandú", "Árbol", "Café"] * 10, "valor": range(40)})
    ruta = escribir_csv(df, sep=";", encoding=encoding)
    datasets, _ = cargar(ruta)
    cols = list(datasets[0].datos_originales.columns)
    assert cols == ["región", "valor"]
    assert "Ñandú" in set(datasets[0].datos_originales["región"])


def test_excel_varias_hojas_y_hoja_vacia(escribir_excel, df_correlacion, df_eta2):
    ruta = escribir_excel({"ventas": df_correlacion, "costos": df_eta2, "vacia": pd.DataFrame()})
    datasets, avisos = cargar(ruta)
    nombres = [d.nombre for d in datasets]
    assert nombres == ["datos.xlsx › ventas", "datos.xlsx › costos"]
    assert any("vacia" in a.mensaje for a in avisos)


def test_encabezados_duplicados_se_renombran(tmp_path):
    ruta = tmp_path / "dup.csv"
    ruta.write_text("a,b,a,a\n1,2,3,4\n5,6,7,8\n", encoding="utf-8")
    datasets, _ = cargar(ruta)
    ds = datasets[0]
    assert list(ds.datos_originales.columns) == ["a", "b", "a_2", "a_3"]
    assert any(t.accion == "renombrar_columna" for t in ds.registro_limpieza)


@pytest.mark.parametrize(
    "nombre,contenido",
    [("vacio.csv", b""), ("roto.xlsx", b"esto no es un excel"), ("datos.json", b"{}")],
)
def test_archivo_invalido_no_lanza(tmp_path, nombre, contenido):
    ruta = tmp_path / nombre
    ruta.write_bytes(contenido)
    datasets, avisos = cargar(ruta)
    assert datasets == []
    assert len(avisos) == 1
    assert avisos[0].mensaje


def test_archivo_original_intacto(df_tipos_mixtos, escribir_csv):
    ruta = escribir_csv(df_tipos_mixtos)
    antes = _hash(ruta)
    cargar(ruta)
    assert _hash(ruta) == antes


def test_acepta_objeto_tipo_archivo(df_correlacion, escribir_csv):
    ruta = escribir_csv(df_correlacion, nombre="subido.csv")
    with open(ruta, "rb") as f:
        datasets, _ = cargar(f)
    assert datasets[0].nombre == "subido.csv"
