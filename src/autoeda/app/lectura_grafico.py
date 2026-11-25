"""Encabezados de gráficos basados en los resultados ya calculados, en texto plano."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from itertools import combinations

import pandas as pd

from autoeda.atipicos import filas_atipicas_en
from autoeda.hallazgos import id_figura_grupos, id_figura_relacion
from autoeda.modelos import (
    EstadisticasCategoricas,
    EstadisticasNumericas,
    EstadisticasTemporales,
    Figura,
    MetodoAtipico,
    Relacion,
    ResultadoDataset,
    ResultadoRelaciones,
    TipoRelacion,
    Variable,
)
from autoeda.relaciones import coeficiente_mapa


@dataclass(frozen=True)
class LecturaGrafico:
    titulo: str
    etiqueta: str
    valor: str
    detalle: str


def nombre_legible(nombre: str) -> str:
    """Separa palabras en identificadores, conservando mayúsculas, símbolos y unidades."""
    return re.sub(r"(?<=[^\s_])_+(?=[^\s_])", " ", nombre)


def numero_legible(valor: float) -> str:
    """Número localizado con precisión adicional en magnitudes pequeñas."""
    if not math.isfinite(valor):
        return "—"
    if valor == 0:
        return "0"
    magnitud = abs(valor)
    if magnitud < 1e-5 or magnitud >= 1e12:
        mantisa, exponente = f"{valor:.2e}".split("e")
        potencia = str(int(exponente)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"{mantisa.rstrip('0').rstrip('.').replace('.', ',')} × 10{potencia}"
    decimales = max(2, 1 - math.floor(math.log10(magnitud)))
    texto = f"{valor:,.{decimales}f}".rstrip("0").rstrip(".")
    return texto.translate(str.maketrans(".,", ",."))


def _entero(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _cantidad(n: int, singular: str, plural: str) -> str:
    return f"{_entero(n)} {singular if n == 1 else plural}"


def fecha_legible(fecha: pd.Timestamp) -> str:
    """Día, mes abreviado y año en español, independientemente del idioma del sistema."""
    meses = ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sept", "oct", "nov", "dic")
    return f"{fecha.day} {meses[fecha.month - 1]} {fecha.year}"


def _distribucion(variable: Variable, filas: int) -> LecturaGrafico | None:
    nombre = nombre_legible(variable.nombre)
    est = variable.estadisticas
    if isinstance(est, EstadisticasNumericas):
        return LecturaGrafico(
            f"Distribución de {nombre}",
            "Mediana",
            numero_legible(est.mediana),
            _cantidad(est.conteo, "valor presente", "valores presentes"),
        )
    if isinstance(est, EstadisticasCategoricas) and est.frecuencias:
        categoria, conteo, pct = est.frecuencias[0]
        empatada = len(est.frecuencias) > 1 and est.frecuencias[1][1] == conteo
        etiqueta = "Categoría más frecuente" if not empatada else "Categoría con frecuencia máxima"
        return LecturaGrafico(
            f"Distribución de {nombre}",
            etiqueta,
            categoria,
            f"{_cantidad(conteo, 'registro', 'registros')} · {numero_legible(pct)} % del total",
        )
    if isinstance(est, EstadisticasTemporales):
        inicio, fin = fecha_legible(est.fecha_min), fecha_legible(est.fecha_max)
        return LecturaGrafico(
            f"Registros por {nombre}",
            "Registros con fecha",
            _entero(filas - variable.n_faltantes),
            inicio if inicio == fin else f"{inicio} – {fin}",
        )
    return None


def _par(relacion: Relacion) -> LecturaGrafico:
    a, b = nombre_legible(relacion.variable_a), nombre_legible(relacion.variable_b)
    titulo = {
        TipoRelacion.NUM_NUM: f"Relación entre {a} y {b}",
        TipoRelacion.CAT_NUM: f"{b} por {a}",
        TipoRelacion.TEMPORAL: f"Evolución de {b}",
    }[relacion.tipo]
    etiqueta = {
        "pearson": "Correlación de Pearson",
        "spearman": "Correlación de Spearman",
        "spearman_tiempo": "Correlación con el tiempo · Spearman",
        "eta2": "Varianza entre categorías (η²)",
    }.get(relacion.medida, relacion.medida)
    valor = (
        f"{numero_legible(relacion.valor * 100)} %"
        if relacion.medida == "eta2"
        else numero_legible(relacion.valor)
    )
    detalle = _cantidad(relacion.n_filas, "par analizado", "pares analizados")
    return LecturaGrafico(titulo, etiqueta, valor, detalle)


def _mapa(resultado: ResultadoRelaciones) -> LecturaGrafico | None:
    metodo = coeficiente_mapa(resultado)
    matriz = resultado.matriz_spearman if metodo == "spearman" else resultado.matriz_pearson
    if matriz is None:
        return None
    nombres = matriz.columns
    valores = matriz.to_numpy(copy=False)
    # Compara cada par una sola vez, sin incluir las autocorrelaciones de la diagonal.
    pares = ((valores[i, j], i, j) for i, j in combinations(range(len(nombres)), 2))
    mejor = max((p for p in pares if math.isfinite(p[0])), key=lambda p: abs(p[0]), default=None)
    if mejor is None:
        return LecturaGrafico(
            "Matriz de correlación", "Variables en la matriz", _entero(len(nombres)), metodo.title()
        )
    valor, i, j = mejor
    return LecturaGrafico(
        "Matriz de correlación",
        f"Correlación más fuerte · {metodo.title()}",
        numero_legible(valor),
        f"{nombre_legible(nombres[i])} y {nombre_legible(nombres[j])}",
    )


def lectura_grafico(resultado: ResultadoDataset, figura: Figura) -> LecturaGrafico:
    """Describe la figura usando sus variables, pares, detecciones o grupos originales."""
    dataset = resultado.dataset
    filas = dataset.filas_limpias
    if figura.variable is not None:
        variable = next((v for v in dataset.variables if v.nombre == figura.variable), None)
        if variable and figura.id == f"var-{variable.nombre}":
            if lectura := _distribucion(variable, filas):
                return lectura
        if variable and resultado.atipicos and figura.id == f"atip-{variable.nombre}":
            n = filas_atipicas_en(resultado.atipicos, variable.nombre)
            return LecturaGrafico(
                f"Atípicos en {nombre_legible(variable.nombre)}",
                "Registros atípicos",
                _entero(n),
                _cantidad(filas - variable.n_faltantes, "valor analizado", "valores analizados"),
            )
    elif figura.id == "atip-if" and resultado.atipicos:
        n = sum(MetodoAtipico.ISOLATION_FOREST in a.metodos for a in resultado.atipicos.registros)
        return LecturaGrafico(
            "Detección de anomalías", "Registros anómalos", _entero(n), "Isolation Forest"
        )

    relaciones = resultado.relaciones
    if figura.id == "mapa-calor" and relaciones:
        if lectura := _mapa(relaciones):
            return lectura
    elif figura.id == "cramer" and relaciones:
        pares = (r for r in relaciones.relaciones if r.tipo is TipoRelacion.CAT_CAT)
        mejor = max(
            (r for r in pares if math.isfinite(r.valor)), key=lambda r: r.valor, default=None
        )
        if mejor is not None:
            return LecturaGrafico(
                "Asociación entre categorías",
                "Mayor V de Cramér",
                numero_legible(mejor.valor),
                f"{nombre_legible(mejor.variable_a)} y {nombre_legible(mejor.variable_b)}",
            )
    elif relaciones and figura.id.startswith(("disp-", "cajas-", "tend-")):
        candidatos = [
            r
            for r in relaciones.relaciones
            if id_figura_relacion(r.tipo, r.variable_a, r.variable_b) == figura.id
        ]
        # Un guion puede formar parte del nombre de una variable. No adivinar un par ambiguo.
        if len(candidatos) == 1:
            return _par(candidatos[0])

    for resultado_grupo in resultado.agrupamientos:
        if figura.id == id_figura_grupos(resultado_grupo.metodo):
            grupos = resultado_grupo.grupos
            ruido = sum(g.tamano for g in grupos if g.id == -1)
            detalle = _cantidad(sum(g.tamano for g in grupos), "registro", "registros")
            if ruido:
                detalle += f" · {_entero(ruido)} sin grupo"
            return LecturaGrafico(
                f"Agrupamiento con {resultado_grupo.metodo.value}",
                "Grupos encontrados",
                _entero(sum(g.id != -1 for g in grupos)),
                detalle,
            )
    return LecturaGrafico(figura.titulo, "Registros del conjunto", _entero(filas), dataset.nombre)
