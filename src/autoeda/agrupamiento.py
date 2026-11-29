"""Agrupamiento automático.

Solo las variables numéricas aptas (≤ 40% de faltantes, imputadas con la mediana) forman los
grupos; las categóricas se usan después para describir cada grupo.

- K-means: k entre 2 y min(10, n/10) elegido por el coeficiente de silhouette máximo, salvo que
  el usuario fije k.
- DBSCAN: ``min_samples = max(5, 2·d)`` y ``eps`` en la "rodilla" de la curva de distancias al
  k-ésimo vecino.

El método principal es el de mayor silhouette (K-means si el usuario fijó k).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from autoeda import config
from autoeda.descriptivo import etiquetas_categoria
from autoeda.modelos import (
    Dataset,
    Grupo,
    MetodoGrupo,
    ResultadoAgrupamiento,
    TipoVariable,
)

SIN_DATO = "Sin dato"


def _silhouette(x: np.ndarray, etiquetas: np.ndarray) -> float | None:
    """Silhouette sin ruido (-1), sobre una muestra con semilla fija."""
    validos = etiquetas != -1
    if len(set(etiquetas[validos])) < 2 or validos.sum() < 3:
        return None
    muestra = min(config.MUESTRA_SILHOUETTE, int(validos.sum()))
    return float(
        silhouette_score(
            x[validos], etiquetas[validos], sample_size=muestra, random_state=config.SEMILLA
        )
    )


def _kmeans(x: np.ndarray, k: int) -> np.ndarray:
    modelo = KMeans(n_clusters=k, n_init=10, random_state=config.SEMILLA)
    return modelo.fit_predict(x)


def _muestra(x: np.ndarray, tamano: int) -> np.ndarray:
    """Filas al azar (semilla fija) si ``x`` supera ``tamano``; si no, ``x`` completa."""
    if len(x) <= tamano:
        return x
    indices = np.random.default_rng(config.SEMILLA).choice(len(x), tamano, replace=False)
    return x[np.sort(indices)]


def _rodilla(distancias: np.ndarray) -> float:
    """Punto de máxima distancia a la recta entre los extremos de la curva ordenada."""
    y = np.sort(distancias)
    x = np.linspace(0, 1, len(y))
    rango = y[-1] - y[0]
    if rango <= 0:
        return float(y[-1]) or 1e-6
    y_norm = (y - y[0]) / rango
    return float(y[int(np.argmax(np.abs(x - y_norm)))]) or 1e-6


def _dbscan(x: np.ndarray) -> tuple[np.ndarray, dict, bool]:
    n, d = x.shape
    min_samples = max(5, 2 * d)
    muestreado = n > config.MUESTRA_DBSCAN
    rng = np.random.default_rng(config.SEMILLA)
    indices = (
        np.sort(rng.choice(n, config.MUESTRA_DBSCAN, replace=False)) if muestreado else np.arange(n)
    )
    muestra = x[indices]

    vecinos = NearestNeighbors(n_neighbors=min(min_samples, len(muestra))).fit(muestra)
    distancias, _ = vecinos.kneighbors(muestra)
    eps = _rodilla(distancias[:, -1])
    modelo = DBSCAN(eps=eps, min_samples=min_samples).fit(muestra)

    etiquetas = np.full(n, -1)
    etiquetas[indices] = modelo.labels_
    if muestreado and len(modelo.core_sample_indices_):
        # Resto de filas: grupo del punto núcleo más cercano si está a menos de eps.
        nucleos = muestra[modelo.core_sample_indices_]
        cercano = NearestNeighbors(n_neighbors=1).fit(nucleos)
        resto = np.setdiff1d(np.arange(n), indices)
        dist, idx = cercano.kneighbors(x[resto])
        etiquetas_nucleo = modelo.labels_[modelo.core_sample_indices_]
        etiquetas[resto] = np.where(dist[:, 0] <= eps, etiquetas_nucleo[idx[:, 0]], -1)
    return etiquetas, {"eps": round(eps, 4), "min_samples": min_samples}, muestreado


def _perfiles(dataset: Dataset, matriz: pd.DataFrame, etiquetas: np.ndarray) -> list[Grupo]:
    n = len(etiquetas)
    medias, desvios = matriz.mean(), matriz.std().replace(0, 1)
    categoricas = {
        v.nombre: etiquetas_categoria(dataset.datos_limpios.loc[matriz.index, v.nombre])
        .fillna(SIN_DATO)
        .to_numpy()
        for v in dataset.variables_activas(TipoVariable.CATEGORICA, TipoVariable.LOGICA)
    }
    globales = {c: pd.Series(v).value_counts(normalize=True) for c, v in categoricas.items()}

    grupos = []
    for gid in sorted(set(etiquetas)):
        mascara = etiquetas == gid
        tamano = int(mascara.sum())
        grupo = Grupo(id=int(gid), tamano=tamano, porcentaje=tamano / n * 100)
        if gid != -1:
            diferencias = (matriz[mascara].mean() - medias) / desvios
            grupo.perfil_numerico = _perfil_numerico(diferencias)
            # Con pocos registros, un solo dato cambia las proporciones: no se comparan.
            if tamano >= config.MIN_REGISTROS_PERFIL:
                for variable, valores in categoricas.items():
                    proporciones = pd.Series(valores[mascara]).value_counts(normalize=True)
                    comun = _categoria_comun(variable, proporciones, globales[variable])
                    if comun:
                        grupo.perfil_categorico.append(comun)
                    escasa = _categoria_escasa(variable, proporciones, globales[variable], tamano)
                    if escasa:
                        grupo.categorias_escasas.append(escasa)
        grupos.append(grupo)
    return grupos


def _perfil_numerico(diferencias: pd.Series) -> list[tuple[str, float]]:
    """Hasta 3 variables que más se alejan del promedio, si lo hacen de forma notable."""
    notables = diferencias[diferencias.abs() >= config.DIF_MINIMA_PERFIL]
    orden = notables.abs().sort_values(ascending=False).index[:3]
    return [(c, float(notables[c])) for c in orden]


def _categoria_comun(
    variable: str, proporciones: pd.Series, globales: pd.Series
) -> tuple[str, str, float, float] | None:
    """Categoría más sobrerrepresentada en el grupo (lift > LIFT_MINIMO)."""
    lift = (proporciones / globales).dropna()
    if lift.empty:
        return None
    categoria = lift.idxmax()
    if lift[categoria] <= config.LIFT_MINIMO:
        return None
    return variable, str(categoria), float(proporciones[categoria]), float(lift[categoria])


def _categoria_escasa(
    variable: str, proporciones: pd.Series, globales: pd.Series, tamano: int
) -> tuple[str, str, float, float] | None:
    """Categoría casi ausente en el grupo, en variables de 3 o más categorías.

    En variables de dos categorías se deduce de la categoría común, así que no se informa.
    Solo cuentan categorías de las que se esperarían al menos ``MIN_ESPERADOS_ESCASA``
    registros en el grupo, para no confundir rareza global con ausencia en el grupo.
    """
    reales = globales.drop(SIN_DATO, errors="ignore")
    if len(reales) < 3:
        return None
    candidatas = reales[reales * tamano >= config.MIN_ESPERADOS_ESCASA]
    if candidatas.empty:
        return None
    en_grupo = proporciones.reindex(candidatas.index, fill_value=0.0)
    lift = en_grupo / candidatas
    categoria = lift.idxmin()
    if lift[categoria] >= config.LIFT_ESCASO:
        return None
    return variable, str(categoria), float(en_grupo[categoria]), float(candidatas[categoria])


def agrupar(
    dataset: Dataset, matriz: pd.DataFrame | None, k_usuario: int | None = None
) -> tuple[list[ResultadoAgrupamiento], str | None]:
    """Agrupa los registros con K-means y DBSCAN.

    Devuelve (resultados, motivo de omisión). Si no se cumplen las precondiciones (≥ 2
    numéricas aptas y ≥ 50 filas) los resultados están vacíos.
    """
    if matriz is None or matriz.shape[1] < 2:
        return [], (
            "El agrupamiento requiere al menos 2 variables numéricas aptas "
            f"(con ≤ {config.PCT_FALTANTES_MULTIVARIADO:.0f}% de faltantes)."
        )
    if len(matriz) < config.MIN_FILAS_GRUPOS:
        return [], (
            f"El agrupamiento requiere al menos {config.MIN_FILAS_GRUPOS} filas; "
            f"el dataset tiene {len(matriz)}."
        )

    x = StandardScaler().fit_transform(matriz)
    variables = list(matriz.columns)
    pca = PCA(n_components=2, random_state=config.SEMILLA).fit(x)
    proyeccion = pd.DataFrame(pca.transform(x), index=matriz.index, columns=["pc1", "pc2"])
    varianza = tuple(float(v * 100) for v in pca.explained_variance_ratio_)

    if k_usuario is not None:
        k, criterio = k_usuario, "k fijado por usuario"
        etiquetas_km = _kmeans(x, k)
    else:
        criterio = "silhouette máximo"
        maximo = min(config.K_MAX, len(matriz) // 10)
        # k se elige sobre una muestra (como DBSCAN); el modelo final usa todas las filas.
        muestra = _muestra(x, config.MUESTRA_DBSCAN)
        candidatos = []
        for k in range(config.K_MIN, maximo + 1):
            modelo = KMeans(n_clusters=k, n_init=10, random_state=config.SEMILLA).fit(muestra)
            candidatos.append((_silhouette(muestra, modelo.labels_) or -1.0, k, modelo))
        _, k, modelo = max(candidatos, key=lambda c: (c[0], -c[1]))
        if muestra is x:
            etiquetas_km = modelo.labels_
        else:  # ajuste final sobre todas las filas partiendo de los centros de la muestra
            final = KMeans(
                n_clusters=k, init=modelo.cluster_centers_, n_init=1, random_state=config.SEMILLA
            )
            etiquetas_km = final.fit_predict(x)

    etiquetas_db, parametros_db, muestreado = _dbscan(x)
    resultados = [
        ResultadoAgrupamiento(
            metodo=MetodoGrupo.KMEANS,
            parametros={"k": k},
            criterio=criterio,
            silhouette=_silhouette(x, etiquetas_km),
            etiquetas=etiquetas_km,
            grupos=_perfiles(dataset, matriz, etiquetas_km),
            variables_usadas=variables,
            proyeccion_2d=proyeccion,
            varianza_explicada=varianza,
        ),
        ResultadoAgrupamiento(
            metodo=MetodoGrupo.DBSCAN,
            parametros=parametros_db,
            criterio="rodilla k-distancia",
            silhouette=_silhouette(x, etiquetas_db),
            etiquetas=etiquetas_db,
            grupos=_perfiles(dataset, matriz, etiquetas_db),
            variables_usadas=variables,
            proyeccion_2d=proyeccion,
            varianza_explicada=varianza,
            muestreado=muestreado,
        ),
    ]
    if k_usuario is not None:
        resultados[0].principal = True
    else:
        mejor = max(resultados, key=lambda r: r.silhouette if r.silhouette is not None else -2)
        mejor.principal = True
    return resultados, None
