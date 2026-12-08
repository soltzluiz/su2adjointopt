"""Monta as restricoes do constraints.yaml e entrega g(dv) >= 0 e a Jacobiana ao otimizador.

Tipos (uma linha de constraints.yaml cada; 'enabled: false' desliga sem apagar):
    thickness   espessura local         stations, xc, min_frac        (geometrica, Python)
    le_radius   raio do bordo de ataque  stations, min_frac, k_le      (geometrica, Python)
    volume      volume interno          min_frac                      (geometrica, Python)
    clearance   ferragem interna: distancia pele-pontos XYZ >= folga   points, clearance, rho, units (m|mm)  (geometrica)
    buffet      descolamento (sensor de Kenway-Martins do SU2)  max | max_rel     (aerodinamica, adjunto)
    aero        qualquer funcional do SU2 (functional: LIFT, MOMENT_Y, ...)  max | min | max_rel | min_rel
                (LIFT so faz sentido a alfa fixo: optimizer.yaml/condition/mode: fixed_alpha)

Para criar um tipo novo: classe em geometric.py (Python puro) ou AeroBound (funcional do SU2) e uma entrada em BUILDERS.
"""
import numpy as np

from . import clearance
from .aero import AeroBound
from .geometric import GeometricSet, LERadius, Surface, Thickness, Volume

DEFAULT_STATIONS = [0.1, 0.3, 0.5, 0.7, 0.9]

# tipo -> (construtor, chaves aceitas). Geometricas recebem a Surface; aerodinamicas, o Case.
BUILDERS = {
    "thickness": (lambda s, c, y: Thickness(s, y.get("stations", DEFAULT_STATIONS), y.get("xc", [0.05, 0.25, 0.5, 0.75]),
                                            y.get("min_frac", 0.95)), ("stations", "xc", "min_frac")),
    "le_radius": (lambda s, c, y: LERadius(s, y.get("stations", DEFAULT_STATIONS), y.get("min_frac", 0.90),
                                           int(y.get("k_le", 2))), ("stations", "min_frac", "k_le")),
    "volume": (lambda s, c, y: Volume(s, y.get("min_frac", 1.0)), ("min_frac",)),
    "clearance": (clearance.build, ("points", "clearance", "rho", "units")),
    "buffet": (lambda s, c, y: AeroBound("BUFFET", y.get("max"), None, y.get("max_rel"), None, c.viscous, c.fixed_cl),
               ("max", "max_rel")),
    "aero": (lambda s, c, y: AeroBound(y["functional"], y.get("max"), y.get("min"), y.get("max_rel"),
                                       y.get("min_rel"), c.viscous, c.fixed_cl), ("functional", "max", "min", "max_rel", "min_rel")),
}
GEOMETRIC = ("thickness", "le_radius", "volume", "clearance")


class ConstraintSet:
    """Restricoes ativas do caso. `functionals` diz ao pipeline quais adjuntos extras rodar por design."""

    def __init__(self, case, pipeline):
        geo, self.aero = [], []
        surf = None
        for y in case.constraints:
            t = y["type"]
            if t not in BUILDERS:
                raise SystemExit(f"constraints.yaml: tipo '{t}' desconhecido; validos: {sorted(BUILDERS)}")
            build, keys = BUILDERS[t]
            bad = set(y) - set(keys) - {"type", "enabled"}
            if bad:
                raise SystemExit(f"constraints.yaml ({t}): chave(s) desconhecida(s) {sorted(bad)}; validas: {list(keys)}")
            if t == "clearance" and "points" not in y:
                raise SystemExit("constraints.yaml (clearance): falta 'points' (arquivo(s) x y z da ferragem)")
            if t in GEOMETRIC:
                if surf is None:
                    surf = Surface(pipeline.mesh, pipeline.param, case.markers, case.sym_markers)
                geo.append(build(surf, case, y))
            else:
                self.aero.append(build(None, case, y))
        self.geo = GeometricSet(surf, geo) if geo else None
        self.functionals = sorted({a.functional for a in self.aero})
        self.names = (self.geo.names if self.geo else []) + [n for a in self.aero for n in a.names]

    def set_baseline(self, res0):
        """Valores do baseline (normalizacao e limites relativos das restricoes aerodinamicas)."""
        for a in self.aero:
            a.set_baseline(res0["functionals"][a.functional]["value"])

    def evaluate(self, dv, res):
        """g (m,) e Jacobiana (m, n_dv) no design dv; res = pipeline.evaluate(dv, self.functionals)."""
        gs, js = [], []
        if self.geo:
            g, J = self.geo.constraints_and_jac(dv)
            gs.append(g)
            js.append(J)
        for a in self.aero:
            g, J = a.value_and_grad(res)
            gs.append(g)
            js.append(J if J is not None else np.full((1, len(dv)), np.nan))
        if not gs:
            return np.zeros(0), np.zeros((0, len(dv)))
        return np.concatenate(gs), np.vstack(js)
