"""Entidades del análisis.

Todas viven en memoria; nada se persiste salvo el reporte exportado.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

import pandas as pd

from autoeda import config


class TipoVariable(StrEnum):
    """Tipo de una columna según su contenido."""

    NUMERICA = "numerica"
    CATEGORICA = "categorica"
    TEMPORAL = "temporal"
    LOGICA = "logica"
    IDENTIFICADOR = "identificador"
    TEXTO = "texto"

    @property
    def etiqueta(self) -> str:
        """Nombre legible en español."""
        return {
            "numerica": "Numérica",
            "categorica": "Categórica",
            "temporal": "Temporal",
            "logica": "Lógica",
            "identificador": "Identificador",
            "texto": "Texto libre",
        }[self.value]


class TipoRelacion(StrEnum):
    """Familia de relación entre dos variables."""

    NUM_NUM = "num_num"
    CAT_NUM = "cat_num"
    CAT_CAT = "cat_cat"
    TEMPORAL = "temporal"


class Fuerza(StrEnum):
    """Intensidad de una relación."""

    DEBIL = "débil"
    MODERADA = "moderada"
    FUERTE = "fuerte"


class MetodoAtipico(StrEnum):
    """Método que marcó un valor o registro como atípico."""

    ZSCORE = "Z-score"
    IQR = "IQR"
    ISOLATION_FOREST = "Isolation Forest"


class MetodoGrupo(StrEnum):
    """Algoritmo de agrupamiento."""

    KMEANS = "K-means"
    DBSCAN = "DBSCAN"


class CategoriaHallazgo(StrEnum):
    """Tema de un hallazgo, usado para agruparlos y priorizarlos."""

    CALIDAD = "calidad"
    DISTRIBUCION = "distribucion"
    RELACION = "relacion"
    TENDENCIA = "tendencia"
    ATIPICO = "atipico"
    GRUPO = "grupo"


ACCIONES_LIMPIEZA = (
    "eliminar_duplicados",
    "excluir_columna",
    "convertir_tipo",
    "renombrar_columna",
    "imputar_mediana",
    "apilar",
    "muestreo",
)


@dataclass(frozen=True)
class Ajustes:
    """Ajustes opcionales del usuario. Vacío = análisis 100% automático."""

    tipos_forzados: Mapping[str, TipoVariable] = field(default_factory=dict)
    columnas_excluidas: frozenset[str] = frozenset()
    k_grupos: int | None = None

    def validar(self, columnas: list[str], n_filas: int) -> None:
        """Lanza ``ValueError`` en español si los ajustes no son aplicables al dataset."""
        faltan = [c for c in [*self.tipos_forzados, *self.columnas_excluidas] if c not in columnas]
        if faltan:
            raise ValueError(
                f"Columnas inexistentes en el dataset: {', '.join(sorted(set(faltan)))}"
            )
        if columnas and set(columnas) <= set(self.columnas_excluidas):
            raise ValueError("No se pueden excluir todas las columnas.")
        if self.k_grupos is not None:
            maximo = min(config.K_MAX, n_filas // 10)
            if not config.K_MIN <= self.k_grupos <= maximo:
                raise ValueError(
                    f"El número de grupos debe cumplir 2 ≤ k ≤ {maximo} "
                    f"(mínimo entre 10 y filas/10) para este dataset."
                )

    def restringir(self, columnas: list[str]) -> Ajustes:
        """Copia con solo las columnas presentes en ``columnas`` (ajustes globales)."""
        return Ajustes(
            tipos_forzados={c: t for c, t in self.tipos_forzados.items() if c in columnas},
            columnas_excluidas=frozenset(c for c in self.columnas_excluidas if c in columnas),
            k_grupos=self.k_grupos,
        )

    @property
    def columnas_mencionadas(self) -> set[str]:
        """Columnas que aparecen en tipos forzados o exclusiones."""
        return set(self.tipos_forzados) | set(self.columnas_excluidas)

    @property
    def vacio(self) -> bool:
        """True si no hay ningún ajuste (análisis 100% automático)."""
        return not self.tipos_forzados and not self.columnas_excluidas and self.k_grupos is None


@dataclass
class FuenteDatos:
    """Origen de un dataset: archivo, hoja y formato detectado."""

    ruta: str
    hoja: str | None = None
    codificacion: str | None = None
    separador: str | None = None


@dataclass
class Transformacion:
    """Paso de limpieza registrado."""

    accion: str
    columnas: list[str]
    filas_afectadas: int
    detalle: str

    def __post_init__(self) -> None:
        if self.accion not in ACCIONES_LIMPIEZA:
            raise ValueError(f"Acción de limpieza desconocida: {self.accion}")


@dataclass
class Aviso:
    """Mensaje para el usuario: técnica omitida, muestreo o error de archivo."""

    dataset: str
    seccion: str
    mensaje: str


@dataclass
class EstadisticasNumericas:
    """Resumen descriptivo de una variable numérica."""

    conteo: int
    media: float
    mediana: float
    desviacion: float
    minimo: float
    maximo: float
    q1: float
    q3: float
    asimetria: float
    curtosis: float


@dataclass
class EstadisticasCategoricas:
    """Resumen de una variable categórica o lógica."""

    n_categorias: int
    moda: str
    frecuencias: list[tuple[str, int, float]]  # (categoría, conteo, %), top 20


@dataclass
class EstadisticasTemporales:
    """Rango y frecuencia de una variable de fecha."""

    fecha_min: pd.Timestamp
    fecha_max: pd.Timestamp
    frecuencia_aprox: str  # diaria/semanal/mensual/anual/irregular


Estadisticas = EstadisticasNumericas | EstadisticasCategoricas | EstadisticasTemporales


@dataclass
class Variable:
    """Columna de un dataset con su tipo, calidad y estadísticas."""

    nombre: str
    tipo_detectado: TipoVariable
    tipo_final: TipoVariable
    excluida: bool = False
    motivo_exclusion: str | None = None
    n_faltantes: int = 0
    pct_faltantes: float = 0.0
    n_unicos: int = 0
    estadisticas: Estadisticas | None = None
    n_imputados: int = 0

    def __post_init__(self) -> None:
        if self.excluida and not self.motivo_exclusion:
            raise ValueError(f"La variable {self.nombre} está excluida sin motivo.")

    def excluir(self, motivo: str) -> None:
        """Marca la variable como excluida del análisis con su motivo."""
        self.excluida = True
        self.motivo_exclusion = motivo

    @property
    def apta_multivariado(self) -> bool:
        """Numérica activa con ≤ 40% de faltantes (entra a atípicos y grupos)."""
        return (
            self.tipo_final is TipoVariable.NUMERICA
            and not self.excluida
            and self.pct_faltantes <= config.PCT_FALTANTES_MULTIVARIADO
        )


@dataclass
class Dataset:
    """Tabla analizable: un CSV, una hoja de Excel o un apilado de varios archivos."""

    nombre: str
    fuentes: list[FuenteDatos]
    datos_originales: pd.DataFrame
    datos_limpios: pd.DataFrame | None = None
    variables: list[Variable] = field(default_factory=list)
    registro_limpieza: list[Transformacion] = field(default_factory=list)
    # Tipos fijados al construir el dataset (p. ej. al apilar); prevalecen sobre la detección.
    tipos_base: dict[str, TipoVariable] = field(default_factory=dict)

    @property
    def filas_originales(self) -> int:
        """Filas leídas del archivo."""
        return len(self.datos_originales)

    @property
    def filas_limpias(self) -> int:
        """Filas tras eliminar duplicados."""
        return len(self.datos_limpios) if self.datos_limpios is not None else self.filas_originales

    def variable(self, nombre: str) -> Variable:
        """Variable por nombre; ``KeyError`` si no existe."""
        for v in self.variables:
            if v.nombre == nombre:
                return v
        raise KeyError(nombre)

    def variables_activas(self, *tipos: TipoVariable) -> list[Variable]:
        """Variables no excluidas, opcionalmente filtradas por tipo final."""
        return [
            v for v in self.variables if not v.excluida and (not tipos or v.tipo_final in tipos)
        ]


@dataclass
class Relacion:
    """Medida de asociación entre dos variables, con significancia ajustada."""

    tipo: TipoRelacion
    variable_a: str
    variable_b: str
    medida: str  # pearson, spearman, eta2, cramer_v, spearman_tiempo
    valor: float
    p_valor: float
    p_ajustado: float
    n_filas: int
    fuerza: Fuerza
    relevante: bool
    direccion: str | None = None


@dataclass
class ResultadoRelaciones:
    """Matrices de correlación y todas las relaciones calculadas."""

    matriz_pearson: pd.DataFrame | None = None
    matriz_spearman: pd.DataFrame | None = None
    coeficiente_elegido: dict[tuple[str, str], str] = field(default_factory=dict)
    relaciones: list[Relacion] = field(default_factory=list)
    omitido_por: str | None = None


@dataclass
class Atipico:
    """Registro marcado como atípico y los métodos que lo detectaron."""

    indice_fila: Any
    metodos: set[MetodoAtipico]
    variables: list[str] = field(default_factory=list)
    puntaje_if: float | None = None

    @property
    def alta_confianza(self) -> bool:
        """Marcado por Isolation Forest y al menos un método univariado."""
        return MetodoAtipico.ISOLATION_FOREST in self.metodos and len(self.metodos) > 1


@dataclass
class ResultadoAtipicos:
    """Atípicos por variable y por registro."""

    por_variable: dict[str, dict[MetodoAtipico, tuple[int, float]]] = field(default_factory=dict)
    registros: list[Atipico] = field(default_factory=list)
    omitido_if_por: str | None = None
    omitido_por: str | None = None


@dataclass
class Grupo:
    """Grupo de registros similares con su perfil distintivo."""

    id: int  # -1 = ruido (DBSCAN)
    tamano: int
    porcentaje: float
    # (variable, diferencia en desv. est.); solo diferencias de al menos DIF_MINIMA_PERFIL
    perfil_numerico: list[tuple[str, float]] = field(default_factory=list)
    # (variable, categoría, proporción en el grupo, lift) de la categoría más sobrerrepresentada
    perfil_categorico: list[tuple[str, str, float, float]] = field(default_factory=list)
    # (variable, categoría, proporción en el grupo, proporción en el total) de la categoría
    # más subrepresentada, en variables con 3 o más categorías
    categorias_escasas: list[tuple[str, str, float, float]] = field(default_factory=list)


@dataclass
class ResultadoAgrupamiento:
    """Resultado de un algoritmo de agrupamiento."""

    metodo: MetodoGrupo
    parametros: dict[str, Any]
    criterio: str
    silhouette: float | None
    etiquetas: Any
    grupos: list[Grupo]
    variables_usadas: list[str]
    proyeccion_2d: pd.DataFrame | None = None
    varianza_explicada: tuple[float, float] | None = None
    muestreado: bool = False
    principal: bool = False
    omitido_por: str | None = None


@dataclass
class Figura:
    """Gráfico Plotly con identificador estable y sección del reporte."""

    id: str
    titulo: str
    seccion: str
    figura: Any  # plotly.graph_objects.Figure
    variable: str | None = None


@dataclass
class Hallazgo:
    """Frase en español con su relevancia (0–1) y el gráfico que la ilustra."""

    texto: str
    categoria: CategoriaHallazgo
    relevancia: float
    dataset: str
    figura_id: str | None = None

    def __post_init__(self) -> None:
        self.relevancia = float(min(1.0, max(0.0, self.relevancia)))


@dataclass
class ResultadoDataset:
    """Todo lo calculado para un dataset."""

    dataset: Dataset
    ajustes: Ajustes = field(default_factory=Ajustes)
    relaciones: ResultadoRelaciones | None = None
    atipicos: ResultadoAtipicos | None = None
    agrupamientos: list[ResultadoAgrupamiento] = field(default_factory=list)
    figuras: list[Figura] = field(default_factory=list)
    hallazgos: list[Hallazgo] = field(default_factory=list)
    avisos: list[Aviso] = field(default_factory=list)
    duracion_s: float = 0.0

    @property
    def resumen_ejecutivo(self) -> list[Hallazgo]:
        """Hallazgos principales del dataset, por relevancia."""
        from autoeda.hallazgos import resumen_ejecutivo

        return resumen_ejecutivo(self.hallazgos)

    def figura(self, figura_id: str) -> Figura | None:
        """Figura por identificador, o ``None``."""
        return next((f for f in self.figuras if f.id == figura_id), None)


@dataclass
class ResultadoAnalisis:
    """Salida de ``analizar``: un resultado por dataset y los errores de carga."""

    resultados: list[ResultadoDataset] = field(default_factory=list)
    errores_archivo: list[Aviso] = field(default_factory=list)
    apilables: list[list[str]] = field(default_factory=list)
    fecha: datetime = field(default_factory=datetime.now)
    version: str = "0.0.0"

    def resultado(self, nombre: str) -> ResultadoDataset:
        """Resultado de un dataset por nombre; ``KeyError`` si no existe."""
        for r in self.resultados:
            if r.dataset.nombre == nombre:
                return r
        raise KeyError(nombre)
