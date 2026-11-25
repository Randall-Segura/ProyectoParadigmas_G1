"""Línea de comandos.

autoeda analizar ARCHIVO [ARCHIVO ...] [-o SALIDA] [--pdf] [--excluir COL ...]
                 [--tipo COL=TIPO ...] [--k N] [--apilar] [--silencioso]
autoeda dashboard [--puerto 8501] [--sin-navegador]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from autoeda.modelos import Ajustes, ResultadoAnalisis, TipoVariable

SALIDA_OK, SALIDA_SIN_DATOS, SALIDA_ARGUMENTOS, SALIDA_SIN_PDF = 0, 1, 2, 3


class _ErrorArgumentos(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    """Parser que lanza excepción en vez de terminar el proceso (para devolver código 2)."""

    def error(self, message: str):  # noqa: D102
        """Convierte el error de argparse en una excepción propia."""
        raise _ErrorArgumentos(message)


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="autoeda", description="Análisis exploratorio automatizado de datos.")
    sub = parser.add_subparsers(dest="comando", required=True, parser_class=_Parser)

    analizar = sub.add_parser("analizar", help="Analiza uno o varios archivos CSV/Excel.")
    analizar.add_argument("archivos", nargs="+", metavar="ARCHIVO")
    analizar.add_argument(
        "--excluir", nargs="+", default=[], metavar="COL", help="Columnas a excluir del análisis."
    )
    analizar.add_argument(
        "--tipo",
        nargs="+",
        default=[],
        metavar="COL=TIPO",
        help="Fuerza el tipo de una columna: " + ", ".join(t.value for t in TipoVariable),
    )
    analizar.add_argument(
        "-o",
        "--salida",
        default="reporte_autoeda.html",
        metavar="SALIDA",
        help="Ruta del reporte HTML (por defecto reporte_autoeda.html).",
    )
    analizar.add_argument(
        "--pdf", action="store_true", help="Genera además el reporte en PDF (requiere extra pdf)."
    )
    analizar.add_argument(
        "--k", type=int, default=None, metavar="N", help="Fija el número de grupos de K-means."
    )
    analizar.add_argument(
        "--apilar",
        action="store_true",
        help="Apila además los archivos que tienen las mismas columnas.",
    )
    analizar.add_argument("--silencioso", action="store_true", help="No imprime el resumen.")

    dashboard = sub.add_parser("dashboard", help="Abre el dashboard local en el navegador.")
    dashboard.add_argument("--puerto", type=int, default=8501)
    dashboard.add_argument(
        "--sin-navegador", action="store_true", help="No abre el navegador automáticamente."
    )
    return parser


def _tipos_forzados(valores: list[str]) -> dict[str, TipoVariable]:
    tipos = {}
    for valor in valores:
        columna, separador, tipo = valor.rpartition("=")
        if not separador or not columna:
            raise _ErrorArgumentos(f"--tipo debe tener la forma COL=TIPO: '{valor}'")
        try:
            tipos[columna] = TipoVariable(tipo.strip().lower())
        except ValueError:
            validos = ", ".join(t.value for t in TipoVariable)
            raise _ErrorArgumentos(f"Tipo desconocido '{tipo}'. Use: {validos}") from None
    return tipos


def _formato_miles(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def imprimir_resumen(resultado: ResultadoAnalisis) -> None:
    """Bloque de consola por dataset: tamaño, resumen ejecutivo y avisos."""
    for r in resultado.resultados:
        ds = r.dataset
        duplicados = next(
            (t.filas_afectadas for t in ds.registro_limpieza if t.accion == "eliminar_duplicados"),
            0,
        )
        linea = (
            f"Dataset: {ds.nombre} ({_formato_miles(ds.filas_originales)} filas × "
            f"{len(ds.variables)} columnas"
        )
        linea += f", {duplicados} duplicados eliminados)" if duplicados else ")"
        print(linea)
        print("Resumen ejecutivo:")
        for i, h in enumerate(r.resumen_ejecutivo, start=1):
            print(f"  {i}. {h.texto}")
        if not r.resumen_ejecutivo:
            print("  (sin hallazgos destacados)")
        if r.avisos:
            print(f"Avisos: {len(r.avisos)}")
            for aviso in r.avisos:
                print(f"  - [{aviso.seccion}] {aviso.mensaje}")
        print()


def _analizar(args: argparse.Namespace) -> int:
    from autoeda.pipeline import analizar, detectar_grupos_apilables

    ajustes = Ajustes(
        tipos_forzados=_tipos_forzados(args.tipo),
        columnas_excluidas=frozenset(args.excluir),
        k_grupos=args.k,
    )
    if not any(Path(a).exists() for a in args.archivos):
        print("Error: ninguno de los archivos indicados existe.", file=sys.stderr)
        return SALIDA_SIN_DATOS
    try:
        grupos = detectar_grupos_apilables(args.archivos) if args.apilar else None
        resultado = analizar(args.archivos, ajustes, apilar=grupos)
    except ValueError as e:  # ajustes no aplicables (columnas inexistentes o k fuera de rango)
        print(f"Error: {e}", file=sys.stderr)
        return SALIDA_ARGUMENTOS

    for error in resultado.errores_archivo:
        print(f"Error en {error.dataset}: {error.mensaje}", file=sys.stderr)
    if not resultado.resultados:
        return SALIDA_SIN_DATOS
    if not args.silencioso:
        imprimir_resumen(resultado)

    from autoeda.reporte.html import exportar_html
    from autoeda.reporte.pdf import exportar_pdf

    reporte = exportar_html(resultado, args.salida).resolve()
    if not args.silencioso:
        print(f"Reporte: {reporte}")
    if args.pdf:
        try:
            pdf = exportar_pdf(resultado, reporte.with_suffix(".pdf"))
        except RuntimeError as e:
            print(f"Error: {e}", file=sys.stderr)
            return SALIDA_SIN_PDF
        if not args.silencioso:
            print(f"PDF: {pdf}")
    return SALIDA_OK


def _dashboard(args: argparse.Namespace) -> int:
    """Lanza Streamlit en modo headless (evita la pregunta de correo del primer arranque)."""
    script = Path(__file__).parent / "app" / "dashboard.py"
    url = f"http://localhost:{args.puerto}"
    print(f"Dashboard en {url} (Ctrl+C para detener)")
    if not args.sin_navegador:
        threading.Timer(3.0, webbrowser.open, args=(url,)).start()
    comando = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
        "--server.port",
        str(args.puerto),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    return subprocess.call(comando)


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada; devuelve el código de salida."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    try:
        args = _parser().parse_args(argv)
        if args.comando == "analizar":
            return _analizar(args)
        return _dashboard(args)
    except _ErrorArgumentos as e:
        print(f"Error: {e}", file=sys.stderr)
        return SALIDA_ARGUMENTOS
