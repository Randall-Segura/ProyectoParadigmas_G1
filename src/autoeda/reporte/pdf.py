"""Exportación a PDF.

Opcional: renderiza el mismo HTML con Chromium a través de ``playwright``. Instalar con
``uv sync --extra pdf`` y ``uv run playwright install chromium``.
"""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

from autoeda.modelos import ResultadoAnalisis
from autoeda.reporte.html import exportar_html

INSTRUCCIONES = (
    "La exportación a PDF requiere playwright con Chromium. Instálelo con "
    "`uv sync --extra pdf` y luego `uv run playwright install chromium`. "
    "Alternativa: abra el reporte HTML en el navegador y use Imprimir → Guardar como PDF."
)


@lru_cache(maxsize=1)
def pdf_disponible() -> bool:
    """True si playwright y su Chromium están instalados."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as p:
            return Path(p.chromium.executable_path).exists()
    except Exception:  # noqa: BLE001 - cualquier fallo de playwright = no disponible
        return False


def exportar_pdf(resultado: ResultadoAnalisis, destino: str | Path) -> Path:
    """Genera el reporte en PDF A4 con el mismo contenido que el HTML."""
    if not pdf_disponible():
        raise RuntimeError(INSTRUCCIONES)
    from playwright.sync_api import sync_playwright

    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as carpeta:
        html = exportar_html(resultado, Path(carpeta) / "reporte.html")
        with sync_playwright() as p:
            navegador = p.chromium.launch()
            pagina = navegador.new_page(viewport={"width": 760, "height": 1100})
            pagina.goto(html.as_uri(), wait_until="load")
            pagina.wait_for_timeout(1500)  # deja que Plotly termine de dibujar
            pagina.emulate_media(media="print")
            pagina.pdf(
                path=str(destino),
                format="A4",
                print_background=True,
                margin={"top": "15mm", "bottom": "15mm", "left": "12mm", "right": "12mm"},
            )
            navegador.close()
    return destino
