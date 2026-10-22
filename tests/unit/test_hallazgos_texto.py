"""Redacción de hallazgos: sin lenguaje causal y con el formato de los ejemplos del enunciado."""

import re

import pytest

from autoeda import analizar
from autoeda.config import VERBOS_PROHIBIDOS
from autoeda.hallazgos import validar_texto
from autoeda.modelos import CategoriaHallazgo

FIXTURES = ["df_tipos_mixtos", "df_correlacion", "df_eta2", "df_grupos_3"]


@pytest.mark.parametrize("fixture", FIXTURES)
def test_sin_verbos_causales(request, escribir_csv, fixture):
    df = request.getfixturevalue(fixture)
    resultado = analizar(escribir_csv(df)).resultados[0]
    assert resultado.hallazgos
    for h in resultado.hallazgos:
        assert not any(v in h.texto.lower() for v in VERBOS_PROHIBIDOS), h.texto


def test_validar_texto_rechaza_causalidad():
    with pytest.raises(AssertionError):
        validar_texto("La publicidad causa más ventas.")


def test_formato_correlacion(df_correlacion, escribir_csv):
    r = analizar(escribir_csv(df_correlacion)).resultados[0]
    textos = [h.texto for h in r.hallazgos if h.categoria is CategoriaHallazgo.RELACION]
    frase = next(t for t in textos if "inversion_publicidad" in t and "ventas" in t)
    valor = float(re.search(r"r=(0\.\d{2})", frase).group(1))
    assert valor == pytest.approx(0.87, abs=0.05)
    assert "fuerte" in frase


def test_formato_varianza_explicada(df_eta2, escribir_csv):
    r = analizar(escribir_csv(df_eta2)).resultados[0]
    frase = next(h.texto for h in r.hallazgos if "explica" in h.texto)
    assert frase.startswith("La variable region explica un ")
    pct = int(re.search(r"explica un (\d+)%", frase).group(1))
    assert 37 <= pct <= 47
