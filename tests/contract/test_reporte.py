"""Contrato del reporte exportado."""

import re

import numpy as np
import pytest
from markupsafe import escape

from autoeda import analizar, exportar_html, exportar_pdf, pdf_disponible
from autoeda.cli import main

SECCIONES_DATASET = ["Datos y calidad", "Variables", "Relaciones", "Atípicos", "Grupos", "Avisos"]


@pytest.fixture(scope="module")
def resultado(tmp_path_factory):
    import pandas as pd

    rng = np.random.default_rng(42)
    n = 300
    grupo = rng.choice(3, n)
    df = pd.DataFrame(
        {
            "edad": np.array([25, 45, 65])[grupo] + rng.normal(0, 2, n),
            "ingresos": np.array([20, 60, 30])[grupo] + rng.normal(0, 2, n),
            "region": rng.choice(["Norte", "Sur"], n),
            "ventas": rng.normal(100, 10, n),
        }
    )
    df["gasto"] = df["ingresos"] * 2 + rng.normal(0, 3, n)  # relación relevante con ingresos
    df.loc[:149, "ventas"] = np.nan  # 50% faltantes → fuera de técnicas multivariadas
    df.loc[150:170, "ingresos"] = np.nan  # se rellenan con la mediana
    ruta = tmp_path_factory.mktemp("datos") / "clientes.csv"
    df.to_csv(ruta, index=False)
    return analizar(ruta)


@pytest.fixture(scope="module")
def html(resultado, tmp_path_factory):
    destino = tmp_path_factory.mktemp("reporte") / "reporte.html"
    return exportar_html(resultado, destino).read_text(encoding="utf-8")


def _sin_scripts(html: str) -> str:
    return re.sub(r"<script\b[^>]*>.*?</script>", "", html, flags=re.S)


def test_secciones_en_orden(html):
    ids = ["encabezado", "resumen", "ds-1"]
    ids += [f"ds-1-{s}" for s in ("calidad", "variables", "relaciones", "atipicos", "grupos")]
    ids += ["ds-1-avisos", "metodologia"]
    posiciones = [html.index(f'id="{i}"') for i in ids]
    assert posiciones == sorted(posiciones)
    for titulo in [*SECCIONES_DATASET, "Resumen ejecutivo", "Metodología"]:
        assert f">{titulo}</h" in html


def test_sin_recursos_externos(html):
    cuerpo = _sin_scripts(html)
    assert not re.search(r"""(src|href)\s*=\s*["']https?://""", cuerpo)
    assert not re.search(r"<script[^>]+src=", html)
    assert not re.search(r"<link[^>]+stylesheet", html)


def test_plotly_incluido_una_vez(html):
    assert html.count("* plotly.js v") == 1


def test_hallazgo_antes_de_cada_grafico(html, resultado):
    r = resultado.resultados[0]
    for figura in r.figuras:
        textos = [h.texto for h in r.hallazgos if h.figura_id == figura.id]
        if not textos:
            continue
        pos_texto = html.index(str(escape(textos[0])))
        pos_figura = html.index(f'id="fig-1-{figura.id}"')
        assert pos_texto < pos_figura


def test_datos_y_calidad_imputacion_y_exclusion(html):
    seccion = html[html.index('id="ds-1-calidad"') : html.index('id="ds-1-variables"')]
    assert "Celdas rellenadas" in seccion
    assert re.search(r"ingresos</td>.*?<td[^>]*>21</td>", seccion, flags=re.S)
    assert "más de 40% de faltantes" in seccion and "ventas" in seccion


def test_relaciones_con_p_ajustado_y_filas(html):
    seccion = html[html.index('id="ds-1-relaciones"') : html.index('id="ds-1-atipicos"')]
    assert "p ajustado" in seccion and "Filas usadas" in seccion


def test_exportacion_determinista(resultado, tmp_path):
    a = exportar_html(resultado, tmp_path / "a.html").read_text(encoding="utf-8")
    b = exportar_html(resultado, tmp_path / "b.html").read_text(encoding="utf-8")
    assert a == b


def test_pdf_no_disponible_da_instrucciones(resultado, tmp_path, monkeypatch):
    import autoeda.reporte.pdf as pdf

    monkeypatch.setattr(pdf, "pdf_disponible", lambda: False)
    with pytest.raises(RuntimeError, match="playwright"):
        exportar_pdf(resultado, tmp_path / "r.pdf")
    assert isinstance(pdf_disponible(), bool)


def test_cli_crea_carpeta_de_salida(df_tipos_mixtos, escribir_csv, tmp_path):
    destino = tmp_path / "carpeta" / "nueva" / "r.html"
    assert main(["analizar", str(escribir_csv(df_tipos_mixtos)), "-o", str(destino)]) == 0
    assert destino.exists()


def test_encabezado_con_html_no_rompe_los_graficos(escribir_csv, tmp_path):
    import pandas as pd

    columna = "x</script><img src=1 onerror=alert(1)>"
    df = pd.DataFrame({columna: [1.0, 2, 3, 4, 5, 6], "y": [2.0, 4, 5, 9, 9, 12]})
    html = exportar_html(analizar(escribir_csv(df)), tmp_path / "r.html").read_text(
        encoding="utf-8"
    )
    # Cada <script> se cierra una sola vez: el encabezado no termina ningún bloque antes de tiempo.
    assert html.count("</script>") == len(re.findall(r"<script\b", html))
    assert "<img src=1" not in html


def test_nombre_de_descarga_sin_caracteres_no_permitidos():
    from autoeda.reporte.html import _nombre_descarga

    assert _nombre_descarga("Distribución de a/b: <c>") == "Distribución de a b c"
    assert _nombre_descarga("<>") == "grafico"
