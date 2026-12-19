// Le cadre de dessin de la page (bonus, jour 13).
// Trait blanc sur fond noir comme MNIST, 280 x 280 pixels (10 fois la taille d'une image MNIST).
function creerCadre(canvas) {
  const ctx = canvas.getContext("2d");
  let dessine = false;

  function effacer() {
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "white";
    ctx.lineWidth = 18;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
  }

  function position(e) {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * canvas.width / r.width,
            (e.clientY - r.top) * canvas.height / r.height];
  }

  canvas.addEventListener("pointerdown", (e) => {
    dessine = true;
    canvas.setPointerCapture(e.pointerId);
    const [x, y] = position(e);
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x, y);   // un simple clic fait un point
    ctx.stroke();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!dessine) return;
    ctx.lineTo(...position(e));
    ctx.stroke();
  });
  for (const fin of ["pointerup", "pointercancel"]) {
    canvas.addEventListener(fin, () => { dessine = false; });
  }

  effacer();
  return {
    effacer,
    image: () => new Promise((ok) => canvas.toBlob(ok, "image/png")),
  };
}
