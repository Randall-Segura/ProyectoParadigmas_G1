"""autoeda: análisis exploratorio automatizado de datos tabulares."""

from autoeda.modelos import Ajustes, ResultadoAnalisis, ResultadoDataset, TipoVariable
from autoeda.pipeline import analizar
from autoeda.reporte.html import exportar_html
from autoeda.reporte.pdf import exportar_pdf, pdf_disponible

__all__ = [
    "Ajustes",
    "ResultadoAnalisis",
    "ResultadoDataset",
    "TipoVariable",
    "analizar",
    "exportar_html",
    "exportar_pdf",
    "pdf_disponible",
]
