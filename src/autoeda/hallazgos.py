"""Hallazgos en lenguaje natural: plantillas en español y priorización.

Las frases se construyen con plantillas locales (sin modelo de lenguaje) y nunca afirman
causalidad.
"""

from __future__ import annotations

import re

from autoeda import config
from autoeda.atipicos import filas_atipicas_en
from autoeda.modelos import (
    CategoriaHallazgo,
    Dataset,
    Grupo,
    Hallazgo,
    MetodoGrupo,
    ResultadoAgrupamiento,
    ResultadoAtipicos,
    ResultadoRelaciones,
    TipoRelacion,
    TipoVariable,
)
from autoeda.relaciones import relevantes


def nombre_legible(nombre: str) -> str:
    """Separa palabras en identificadores, conservando mayúsculas, símbolos y unidades."""
    return re.sub(r"(?<=[^\s_])_+(?=[^\s_])", " ", nombre)


def formatear_numero(valor: float, decimales: int = 2) -> str:
    """Número con punto decimal, como en ``r=0.87``."""
    return f"{valor:.{decimales}f}"


def formatear_pct(valor: float) -> str:
    """Porcentaje legible: entero desde 10%, un decimal por debajo (``42%``, ``5.3%``)."""
    if abs(valor) >= 10 or float(valor).is_integer():
        return f"{valor:.0f}%"
    return f"{valor:.1f}%"


def validar_texto(texto: str) -> str:
    """Comprueba que la frase no use verbos causales; devuelve el texto si es válido."""
    minusculas = texto.lower()
    for verbo in config.VERBOS_PROHIBIDOS:
        if verbo in minusculas:
            raise AssertionError(f"Hallazgo con lenguaje causal ('{verbo}'): {texto}")
    return texto


def nuevo(
    texto: str,
    categoria: CategoriaHallazgo,
    relevancia: float,
    dataset: str,
    figura_id: str | None = None,
) -> Hallazgo:
    """Crea un ``Hallazgo`` validando su redacción."""
    return Hallazgo(
        texto=validar_texto(texto),
        categoria=categoria,
        relevancia=relevancia,
        dataset=dataset,
        figura_id=figura_id,
    )


def priorizar(hallazgos: list[Hallazgo]) -> list[Hallazgo]:
    """Ordena por relevancia descendente y luego por texto (orden estable y determinista)."""
    return sorted(hallazgos, key=lambda h: (-h.relevancia, h.texto))


def resumen_ejecutivo(hallazgos: list[Hallazgo]) -> list[Hallazgo]:
    """Los hallazgos principales: hasta ``RESUMEN_MAX`` ítems."""
    return priorizar(hallazgos)[: config.RESUMEN_MAX]


def hallazgos_calidad(dataset: Dataset) -> list[Hallazgo]:
    """Faltantes, duplicados y columnas excluidas."""
    nombre = dataset.nombre
    salida = []
    duplicados = next(
        (t.filas_afectadas for t in dataset.registro_limpieza if t.accion == "eliminar_duplicados"),
        0,
    )
    if duplicados:
        pct = duplicados / dataset.filas_originales * 100
        relevancia = 0.9 if pct > config.PCT_DUPLICADOS_ALERTA else 0.4
        salida.append(
            nuevo(
                f"Se eliminaron {duplicados} filas duplicadas ({formatear_pct(pct)} del archivo).",
                CategoriaHallazgo.CALIDAD,
                relevancia,
                nombre,
            )
        )

    for v in dataset.variables:
        if v.excluida:
            continue
        if v.pct_faltantes > config.PCT_FALTANTES_ALERTA:
            salida.append(
                nuevo(
                    f"La variable {v.nombre} tiene un {formatear_pct(v.pct_faltantes)} de valores "
                    "faltantes.",
                    CategoriaHallazgo.CALIDAD,
                    0.9,
                    nombre,
                    f"var-{v.nombre}",
                )
            )

    excluidas = [v for v in dataset.variables if v.excluida and "usuario" not in v.motivo_exclusion]
    if excluidas:
        detalle = "; ".join(f"{v.nombre} ({v.motivo_exclusion})" for v in excluidas)
        salida.append(
            nuevo(
                f"Se excluyeron del análisis {len(excluidas)} columnas: {detalle}.",
                CategoriaHallazgo.CALIDAD,
                0.3,
                nombre,
            )
        )
    return salida


def hallazgos_distribucion(dataset: Dataset) -> list[Hallazgo]:
    """Asimetría fuerte en numéricas y categorías dominantes."""
    nombre = dataset.nombre
    salida = []
    for v in dataset.variables_activas(TipoVariable.NUMERICA):
        e = v.estadisticas
        if e is None or abs(e.asimetria) <= config.ASIMETRIA_FUERTE:
            continue
        lado = (
            "valores altos poco frecuentes" if e.asimetria > 0 else "valores bajos poco frecuentes"
        )
        salida.append(
            nuevo(
                f"La variable {v.nombre} tiene una distribución asimétrica ({lado}): la media "
                f"({formatear_numero(e.media)}) se aleja de la mediana "
                f"({formatear_numero(e.mediana)}).",
                CategoriaHallazgo.DISTRIBUCION,
                min(0.6, abs(e.asimetria) / 5),
                nombre,
                f"var-{v.nombre}",
            )
        )

    for v in dataset.variables_activas(TipoVariable.CATEGORICA, TipoVariable.LOGICA):
        e = v.estadisticas
        if e is None or not e.frecuencias:
            continue
        categoria, _, pct = e.frecuencias[0]
        if pct > config.PCT_CATEGORIA_DOMINANTE:
            salida.append(
                nuevo(
                    f"En la variable {v.nombre}, la categoría «{categoria}» concentra el "
                    f"{formatear_pct(pct)} de los registros.",
                    CategoriaHallazgo.DISTRIBUCION,
                    min(0.5, pct / 200),
                    nombre,
                    f"var-{v.nombre}",
                )
            )
    return salida


def id_figura_relacion(tipo: TipoRelacion, a: str, b: str) -> str:
    """Identificador de la figura que ilustra una relación."""
    prefijo = {
        TipoRelacion.NUM_NUM: "disp",
        TipoRelacion.CAT_NUM: "cajas",
        TipoRelacion.CAT_CAT: "cramer",
        TipoRelacion.TEMPORAL: "tend",
    }[tipo]
    return "cramer" if tipo is TipoRelacion.CAT_CAT else f"{prefijo}-{a}-{b}"


def hallazgos_relaciones(dataset: str, resultado: ResultadoRelaciones) -> list[Hallazgo]:
    """Una frase por relación relevante; enlazada a su figura si está entre las graficadas."""
    salida = []
    for tipo in TipoRelacion:
        for i, r in enumerate(relevantes(resultado, tipo)):
            graficada = i < config.MAX_GRAFICOS_BIVARIADOS or tipo is TipoRelacion.CAT_CAT
            figura = id_figura_relacion(tipo, r.variable_a, r.variable_b) if graficada else None
            valor = formatear_numero(r.valor)
            if tipo is TipoRelacion.NUM_NUM:
                simbolo = "r" if r.medida == "pearson" else "ρ"
                texto = (
                    f"Existe una {r.fuerza.value} correlación {r.direccion} ({simbolo}={valor}) "
                    f"entre {r.variable_a} y {r.variable_b}."
                )
                categoria, relevancia = CategoriaHallazgo.RELACION, abs(r.valor)
            elif tipo is TipoRelacion.CAT_NUM:
                texto = (
                    f"La variable {r.variable_a} explica un {formatear_pct(r.valor * 100)} de la "
                    f"variación en {r.variable_b}."
                )
                categoria, relevancia = CategoriaHallazgo.RELACION, r.valor**0.5
            elif tipo is TipoRelacion.CAT_CAT:
                texto = (
                    f"Las variables {r.variable_a} y {r.variable_b} están asociadas "
                    f"(asociación {r.fuerza.value}, V={valor})."
                )
                categoria, relevancia = CategoriaHallazgo.RELACION, r.valor
            else:
                texto = (
                    f"La variable {r.variable_b} muestra una tendencia {r.direccion} a lo largo "
                    f"del tiempo según {r.variable_a} (ρ={valor})."
                )
                categoria, relevancia = CategoriaHallazgo.TENDENCIA, abs(r.valor)
            salida.append(nuevo(texto, categoria, relevancia, dataset, figura))
    return salida


def variables_con_atipicos(
    resultado: ResultadoAtipicos, total_filas: int
) -> list[tuple[str, float]]:
    """(variable, % de registros atípicos) con al menos 1%, de mayor a menor."""
    pares = [
        (variable, filas_atipicas_en(resultado, variable) / total_filas * 100)
        for variable in resultado.por_variable
    ]
    return sorted((p for p in pares if p[1] >= 1), key=lambda p: (-p[1], p[0]))


def hallazgos_atipicos(
    dataset: str, resultado: ResultadoAtipicos, total_filas: int
) -> list[Hallazgo]:
    """Proporción de atípicos por variable y registros de alta confianza."""
    salida = []
    for i, (variable, pct) in enumerate(variables_con_atipicos(resultado, total_filas)):
        figura = f"atip-{variable}" if i < config.MAX_GRAFICOS_BIVARIADOS else None
        salida.append(
            nuevo(
                f"El {formatear_pct(pct)} de los registros tienen valores atípicos en {variable}.",
                CategoriaHallazgo.ATIPICO,
                min(1.0, pct / 10) * 0.8,
                dataset,
                figura,
            )
        )
    alta = [a for a in resultado.registros if a.alta_confianza]
    if alta:
        pct = len(alta) / total_filas * 100
        if len(alta) == 1:
            texto = f"1 registro ({formatear_pct(pct)}) es atípico de alta confianza: lo detectan"
        else:
            texto = (
                f"{len(alta)} registros ({formatear_pct(pct)}) son atípicos de alta confianza: "
                "los detectan"
            )
        texto += " Isolation Forest y al menos un método por variable."
        salida.append(
            nuevo(
                texto,
                CategoriaHallazgo.ATIPICO,
                min(1.0, pct / 10) * 0.8,
                dataset,
                "atip-if",
            )
        )
    return salida


def id_figura_grupos(metodo: MetodoGrupo) -> str:
    """Identificador de la figura de grupos de un método."""
    return f"grupos-{metodo.name.lower()}"


def _lista(nombres: list[str]) -> str:
    return nombres[0] if len(nombres) == 1 else f"{', '.join(nombres[:-1])} y {nombres[-1]}"


def lineas_perfil(g: Grupo) -> list[str]:
    """Líneas del perfil de un grupo para las tarjetas del panel y del reporte."""
    if g.id == -1:
        return []
    lineas = [
        f"{v}: {abs(d):.1f} desv. est. {'por encima' if d > 0 else 'por debajo'} del promedio"
        for v, d in g.perfil_numerico
    ]
    lineas += [
        f"{v}: {p * 100:.0f}% «{c}» ({lift:.1f}× el total)" for v, c, p, lift in g.perfil_categorico
    ]
    lineas += [
        f"{v}: {'solo ' if p else ''}{p * 100:.0f}% «{c}» (frente al {t * 100:.0f}% del total)"
        for v, c, p, t in g.categorias_escasas
    ]
    return lineas or ["Sin diferencias notables frente al promedio general."]


def _frase_grupo(g: Grupo) -> str:
    """Describe un grupo con su diferencia numérica principal y sus categorías distintivas."""
    pct = formatear_pct(g.porcentaje)
    if g.porcentaje < config.PCT_SUBGRUPO:
        sujeto = f"El grupo {g.id + 1} es un subgrupo pequeño ({pct} de los registros) que"
    else:
        sujeto = f"El grupo {g.id + 1} ({pct} de los registros)"
    partes = []
    if g.perfil_numerico:
        variable, diferencia = g.perfil_numerico[0]
        nivel = "por encima" if diferencia > 0 else "por debajo"
        partes.append(f"tiene {variable} {nivel} del promedio")
    if g.perfil_categorico:
        variable, categoria, proporcion, _ = max(g.perfil_categorico, key=lambda c: c[3])
        partes.append(f"el {formatear_pct(proporcion * 100)} es «{categoria}» en {variable}")
    if g.categorias_escasas:
        variable, categoria, proporcion, total = min(
            g.categorias_escasas, key=lambda c: c[2] / c[3]
        )
        cantidad = (
            f"solo el {formatear_pct(proporcion * 100)} es" if proporcion else "no tiene registros"
        )
        partes.append(
            f"{cantidad} «{categoria}» en {variable} "
            f"(frente al {formatear_pct(total * 100)} del total)"
        )
    if not partes:
        return f"{sujeto} no se diferencia del promedio general en ninguna variable."
    return f"{sujeto} {_lista(partes)}."


def hallazgos_grupos(dataset: str, resultados: list[ResultadoAgrupamiento]) -> list[Hallazgo]:
    """Número de grupos, perfil de cada uno y registros sin grupo, del método principal."""
    principal = next((r for r in resultados if r.principal), None)
    if principal is None:
        return []
    figura = id_figura_grupos(principal.metodo)
    calidad = max(0.0, principal.silhouette or 0.0)
    grupos = [g for g in principal.grupos if g.id != -1]
    if len(grupos) < 2:
        return []
    metodo = principal.metodo.value

    if calidad < config.SILHOUETTE_MINIMA:
        return [
            nuevo(
                f"No se encontraron agrupaciones claras: los {len(grupos)} grupos de {metodo} "
                f"se superponen (silhouette={formatear_numero(calidad)}).",
                CategoriaHallazgo.GRUPO,
                calidad,
                dataset,
                figura,
            )
        ]

    distintivas: list[str] = []
    for g in grupos:
        for variable, _ in g.perfil_numerico[:2]:
            if variable not in distintivas:
                distintivas.append(variable)
    calificativo = (
        "principales" if calidad >= config.SILHOUETTE_CLARA else "débiles y poco separadas"
    )
    segun = f" según {_lista(distintivas[:3])}" if distintivas else ""
    salida = [
        nuevo(
            f"Se detectaron {len(grupos)} agrupaciones {calificativo}{segun} ({metodo}).",
            CategoriaHallazgo.GRUPO,
            calidad,
            dataset,
            figura,
        )
    ]
    salida.extend(
        nuevo(_frase_grupo(g), CategoriaHallazgo.GRUPO, calidad * 0.7, dataset, figura)
        for g in grupos
    )
    ruido = next((g for g in principal.grupos if g.id == -1), None)
    if ruido and ruido.tamano:
        verbo = "registro no pertenece" if ruido.tamano == 1 else "registros no pertenecen"
        salida.append(
            nuevo(
                f"{ruido.tamano} {verbo} a ningún grupo (DBSCAN los considera ruido).",
                CategoriaHallazgo.GRUPO,
                0.3,
                dataset,
                figura,
            )
        )
    return salida
