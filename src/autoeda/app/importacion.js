// El selector nativo conserva la validación y el envío de los archivos.
(() => {
  function preparar() {
    const widget = document.querySelector(".st-key-importar-inicio, .st-key-seleccion_importar");
    const zona = widget?.querySelector('[data-testid="stFileUploaderDropzone"]');
    const boton = zona?.querySelector("button");
    if (!boton) return false;

    const titulo = widget.classList.contains("st-key-importar-inicio")
      ? "Importar archivos" : "Seleccionar archivos";
    const etiqueta = boton.querySelector("p");
    if (etiqueta) etiqueta.textContent = titulo;
    boton.setAttribute("aria-label", titulo);
    zona.querySelector("input")?.setAttribute("aria-label", "Seleccionar archivos CSV o Excel");

    const portada = widget.closest(".st-key-portada");
    if (portada && !portada.dataset.cargaPreparada) {
      portada.dataset.cargaPreparada = "true";
      portada.addEventListener("dragenter", evento => {
        if (Array.from(evento.dataTransfer.types).includes("Files")) {
          portada.classList.add("ae-recibiendo");
        }
      });
      portada.addEventListener("dragleave", evento => {
        if (!portada.contains(evento.relatedTarget)) portada.classList.remove("ae-recibiendo");
      });
      portada.addEventListener("drop", () => portada.classList.remove("ae-recibiendo"));
    }
    return true;
  }

  // El control se monta de forma asíncrona al abrir la portada o el diálogo.
  if (!preparar()) {
    const observador = new MutationObserver(() => {
      if (preparar()) observador.disconnect();
    });
    observador.observe(document.body, {childList: true, subtree: true});
    setTimeout(() => observador.disconnect(), 15000);
  }
})();
