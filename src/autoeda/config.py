"""Umbrales fijos y semilla del análisis.

Son fijos en esta versión: el usuario solo puede ajustar tipos de columna, columnas excluidas
y número de grupos (ver ``modelos.Ajustes``).
"""

SEMILLA = 42

# Atípicos
Z_UMBRAL = 3.0
IQR_FACTOR = 1.5
IF_N_ESTIMATORS = 200
MIN_FILAS_IF = 30

# Relaciones
R_MIN_HALLAZGO = 0.5
R_FUERTE = 0.7
ETA2_MIN = 0.10
CRAMER_MIN = 0.3
RHO_TENDENCIA = 0.3
ALFA = 0.05
ASIMETRIA_SPEARMAN = 1.0
PCT_ATIPICOS_SPEARMAN = 1.0

# Calidad de datos
PCT_FALTANTES_MULTIVARIADO = 40.0
PCT_FALTANTES_ALERTA = 20.0
PCT_DUPLICADOS_ALERTA = 5.0
ASIMETRIA_FUERTE = 1.0
PCT_CATEGORIA_DOMINANTE = 50.0

# Detección de tipos
PCT_PARSEABLE = 90.0
MAX_CATEGORIAS_ENTERO = 10
PCT_CARDINALIDAD_CATEGORICA = 5.0
MAX_CATEGORIAS_TEXTO = 50
PCT_UNICOS_IDENTIFICADOR = 95.0

# Gráficos y resumen
MAX_GRAFICOS_BIVARIADOS = 10
MAX_CATEGORIAS = 20
RESUMEN_MIN, RESUMEN_MAX = 5, 10

# Agrupamiento y muestreo
K_MIN, K_MAX = 2, 10
MUESTRA_SILHOUETTE = 2000
MUESTRA_DBSCAN = 20000
MAX_NUMERICAS_PARES = 20
MIN_FILAS_GRUPOS = 50
MIN_FILAS_GENERAL = 10

# Perfiles y redacción de grupos
DIF_MINIMA_PERFIL = 0.5  # desv. est. para decir "por encima/por debajo del promedio"
LIFT_MINIMO = 1.2  # categoría al menos 20% más común en el grupo que en el total
LIFT_ESCASO = 0.8  # categoría al menos 20% menos común en el grupo que en el total
MIN_ESPERADOS_ESCASA = 5  # registros que se esperarían de la categoría escasa en el grupo
MIN_REGISTROS_PERFIL = 30  # tamaño mínimo del grupo para comparar proporciones
PCT_SUBGRUPO = 5.0  # por debajo de este % del total, el grupo se presenta como subgrupo
SILHOUETTE_CLARA = 0.5  # desde aquí, agrupaciones "principales"
SILHOUETTE_MINIMA = 0.25  # por debajo, no se afirma que existan agrupaciones

# Redacción
VERBOS_PROHIBIDOS = ("causa", "provoca", "debido a")
