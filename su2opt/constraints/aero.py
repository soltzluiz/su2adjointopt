"""Restricoes aerodinamicas: um funcional do SU2 (coluna do history) com limite, gradiente pelo adjunto.

O valor vem do primal do design; o gradiente, de um adjunto + SU2_DOT so desse funcional (pipeline.py,
Pipeline.functional). Com C_L fixo o pipeline corrige o gradiente para C_L constante (ver la).

Normalizacao: g = (limite - F) / |F0| para 'max' (F <= limite) e (F - limite) / |F0| para 'min', com F0 o valor
no baseline. 'max_rel'/'min_rel' dao o limite como fracao de F0 (ex.: max_rel 1.0 = "nao piorar o baseline").
"""
import numpy as np

from ..config import OBJECTIVES

FAILED_G = -1.0   # valor da restricao num design rejeitado (o objetivo ja vem penalizado)


class AeroBound:
    def __init__(self, functional, max=None, min=None, max_rel=None, min_rel=None, viscous=True, fixed_cl=False):
        functional = functional.upper()
        if functional == "LIFT" and fixed_cl:
            raise SystemExit("constraints.yaml: restricao em LIFT com C_L fixo nao tem efeito (o SU2 ja impoe o C_L); "
                             "use com optimizer.yaml/condition/mode: fixed_alpha")
        if functional not in OBJECTIVES:
            raise SystemExit(f"constraints.yaml: funcional {functional} desconhecido (use um de {list(OBJECTIVES)})")
        if functional == "BUFFET" and not viscous:
            raise SystemExit("constraints.yaml: BUFFET (descolamento) exige solver viscoso (NAVIER_STOKES/RANS)")
        given = [k for k, v in dict(max=max, min=min, max_rel=max_rel, min_rel=min_rel).items() if v is not None]
        if len(given) != 1:
            raise SystemExit(f"constraints.yaml ({functional}): informe exatamente um de max, min, max_rel, min_rel")
        self.functional, self.kind = functional, given[0]
        self.limit = float(dict(max=max, min=min, max_rel=max_rel, min_rel=min_rel)[self.kind])
        self.col = OBJECTIVES[functional][1]
        sign = "<=" if self.kind.startswith("max") else ">="
        self.names = [f"{functional} {sign} {self.limit:g}{' x baseline' if self.kind.endswith('rel') else ''}"]

    def set_baseline(self, F0):
        self.F0 = F0
        self.bound = self.limit * F0 if self.kind.endswith("rel") else self.limit
        self.scale = abs(F0) if F0 != 0 else 1.0

    def value_and_grad(self, res):
        """(g, dg/ddv) a partir do resultado do design (pipeline.evaluate); gradiente None num design rejeitado."""
        if "failed" in res:
            return np.array([FAILED_G]), None
        f = res["functionals"][self.functional]
        s = 1.0 if self.kind.startswith("max") else -1.0
        g = s * (self.bound - f["value"]) / self.scale
        return np.array([g]), -s * np.array(f["grad"])[None, :] / self.scale
