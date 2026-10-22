"""Dos ejecuciones sobre el mismo dataset producen resultados idénticos."""

from pathlib import Path

import pytest

from autoeda import analizar

CLIENTES = Path(__file__).resolve().parents[2] / "datos" / "ejemplos" / "clientes.csv"


@pytest.mark.skipif(not CLIENTES.exists(), reason="Ejecute scripts/generar_ejemplos.py")
def test_resultados_identicos():
    a = analizar(CLIENTES).resultados[0]
    b = analizar(CLIENTES).resultados[0]

    assert [h.texto for h in a.hallazgos] == [h.texto for h in b.hallazgos]
    assert [(x.metodo, list(x.etiquetas)) for x in a.agrupamientos] == [
        (x.metodo, list(x.etiquetas)) for x in b.agrupamientos
    ]
    assert [(x.indice_fila, sorted(x.metodos), x.puntaje_if) for x in a.atipicos.registros] == [
        (x.indice_fila, sorted(x.metodos), x.puntaje_if) for x in b.atipicos.registros
    ]
    assert [(r.variable_a, r.variable_b, r.valor) for r in a.relaciones.relaciones] == [
        (r.variable_a, r.variable_b, r.valor) for r in b.relaciones.relaciones
    ]
