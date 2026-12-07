"""Carrega um caso: uma pasta com um arquivo por assunto. E o unico lugar que le os arquivos do usuario.

    cases/<caso>/
        design.yaml        malha, caixa FFD, variaveis de projeto (DVs)
        solver.cfg         cfg do SU2 (fisica, numerica, objetivo) - editado como qualquer cfg do SU2
        solver_<etapa>.cfg opcional: so as chaves que mudam numa etapa (deform, primal, adjoint, dot, setup)
        constraints.yaml   restricoes (geometricas e aerodinamicas), uma por item, liga/desliga com enabled
        optimizer.yaml     otimizador e criterios de aceitacao de um design

O resto e detectado do solver.cfg: paredes, simetria, objetivo e sufixo do adjunto, nomes de arquivos, C_L fixo.
Chave desconhecida num yaml -> erro com a lista de chaves validas (erro de digitacao nao passa calado).
"""
import os

import yaml

from .su2 import names, read_cfg

STAGES = ("setup", "deform", "primal", "adjoint", "dot")

# OBJECTIVE_FUNCTION do SU2 -> (sufixo do arquivo adjunto, coluna do history.csv). Fonte: CConfig::GetObjFunc_Extension
OBJECTIVES = {
    "DRAG": ("_cd", "CD"), "LIFT": ("_cl", "CL"), "SIDEFORCE": ("_csf", "CSF"), "EFFICIENCY": ("_eff", "CEff"),
    "MOMENT_X": ("_cmx", "CMx"), "MOMENT_Y": ("_cmy", "CMy"), "MOMENT_Z": ("_cmz", "CMz"),
    "FORCE_X": ("_cfx", "CFx"), "FORCE_Y": ("_cfy", "CFy"), "FORCE_Z": ("_cfz", "CFz"),
    "BUFFET": ("_buffet", "Buffet"),       # sensor de descolamento de Kenway-Martins (so viscoso)
}
COMBO_SUFFIX = "_combo"                    # sufixo do SU2 quando OBJECTIVE_FUNCTION tem mais de um termo
VISCOUS = ("NAVIER_STOKES", "RANS", "INC_NAVIER_STOKES", "INC_RANS")


def _load_yaml(path, allowed, required=()):
    y = yaml.safe_load(open(path)) or {}
    bad = set(y) - set(allowed)
    if bad:
        raise SystemExit(f"{path}: chave(s) desconhecida(s) {sorted(bad)}; validas: {sorted(allowed)}")
    miss = [k for k in required if k not in y]
    if miss:
        raise SystemExit(f"{path}: faltam as chaves {miss}")
    return y


def _check_keys(d, allowed, where):
    bad = set(d or {}) - set(allowed)
    if bad:
        raise SystemExit(f"{where}: chave(s) desconhecida(s) {sorted(bad)}; validas: {sorted(allowed)}")
    return d or {}


class Case:
    def __init__(self, case_dir):
        self.dir = os.path.abspath(case_dir if os.path.isdir(case_dir) else os.path.dirname(case_dir))
        p = lambda f: os.path.join(self.dir, f)
        for f in ("design.yaml", "solver.cfg", "constraints.yaml", "optimizer.yaml"):
            if not os.path.exists(p(f)):
                raise SystemExit(f"{self.dir}: falta {f} (ver README, secao 'Estrutura de um caso')")
        self._design(p)
        self._solver(p)
        self._constraints(p)
        self._optimizer(p)

    # ---------------- design.yaml ----------------------------------------------------------------------------
    def _design(self, p):
        y = _load_yaml(p("design.yaml"), ("name", "mesh", "nproc", "work", "markers", "ffd", "dv"), ("mesh", "ffd"))
        self.name = y.get("name", os.path.basename(self.dir))
        self.mesh = p(y["mesh"])
        self.nproc = int(os.environ.get("SU2_NP", y.get("nproc", 4)))   # SU2_NP no ambiente tem prioridade
        self.work = p(y.get("work", "work"))
        self.mesh_ffd = os.path.join(self.work, "setup", "mesh_ffd.su2")
        self.markers_yaml = y.get("markers")

        f = _check_keys(y["ffd"], ("from_mesh", "tag", "degree", "definition"), "design.yaml/ffd")
        self.ffd_from_mesh = bool(f.get("from_mesh", False))
        self.ffd_tag = f.get("tag", "BOX")
        self.ffd_degree = tuple(f.get("degree", (0, 0, 0)))
        self.ffd_definition = f.get("definition")
        if not self.ffd_from_mesh and (self.ffd_definition is None or len(self.ffd_definition) != 24):
            raise SystemExit("design.yaml/ffd: 'definition' precisa de 24 numeros (8 vertices x,y,z) ou from_mesh: true")

        d = _check_keys(y.get("dv"), ("directions", "fix", "scale", "bound"), "design.yaml/dv")
        self.dv_directions = [tuple(map(float, v)) for v in d.get("directions", [[0, 0, 1]])]
        self.dv_fix = d.get("fix", "auto")
        self.dv_scale = float(d.get("scale", 0.01))       # x do otimizador = dv / scale
        self.dv_bound = float(d.get("bound", 1.0))        # |x| <= bound

    # ---------------- solver.cfg (+ solver_<etapa>.cfg) ------------------------------------------------------
    def _solver(self, p):
        self.cfg_path = p("solver.cfg")
        self.cfg = read_cfg(self.cfg_path)
        self.stage_cfg = {s: read_cfg(p(f"solver_{s}.cfg")) if os.path.exists(p(f"solver_{s}.cfg")) else {}
                          for s in STAGES}
        cfg = self.cfg

        # paredes: design.yaml/markers, senao DV_MARKER, senao as paredes declaradas no cfg
        wall = list(self.markers_yaml or names(cfg.get("DV_MARKER", "")))
        if not wall:
            for k in ("MARKER_EULER", "MARKER_HEATFLUX", "MARKER_ISOTHERMAL"):
                wall += names(cfg.get(k, ""))
        if not wall:
            raise SystemExit("nenhuma parede encontrada (design.yaml/markers, DV_MARKER, MARKER_EULER/HEATFLUX/ISOTHERMAL)")
        self.markers = wall
        self.sym_markers = names(cfg.get("MARKER_SYM", ""))
        self.monitoring = names(cfg.get("MARKER_MONITORING", "")) or wall

        obj = cfg.get("OBJECTIVE_FUNCTION", "DRAG").strip("() ").split(",")[0].strip()
        if obj not in OBJECTIVES:
            raise SystemExit(f"OBJECTIVE_FUNCTION={obj} nao suportado (use um de {list(OBJECTIVES)})")
        self.objective = obj
        self.adj_suffix, self.obj_col = OBJECTIVES[obj]
        self.solver = cfg.get("SOLVER", "EULER").upper()
        self.viscous = self.solver in VISCOUS
        self.fixed_cl = cfg.get("FIXED_CL_MODE", "NO").upper() == "YES"

        # nomes de arquivo que o SU2 vai usar (o adjunto acrescenta o sufixo do objetivo)
        self.restart_flow = cfg.get("RESTART_FILENAME", "restart_flow") + ".dat"
        self.solution_flow = cfg.get("SOLUTION_FILENAME", "solution_flow") + ".dat"
        self.restart_adj_base = cfg.get("RESTART_ADJ_FILENAME", "restart_adj")
        self.solution_adj_base = cfg.get("SOLUTION_ADJ_FILENAME", "solution_adj")
        self.history = cfg.get("CONV_FILENAME", "history") + ".csv"

    # ---------------- constraints.yaml ----------------------------------------------------------------------
    def _constraints(self, p):
        y = _load_yaml(p("constraints.yaml"), ("constraints",))
        items = y.get("constraints") or []
        for i, c in enumerate(items):
            if "type" not in c:
                raise SystemExit(f"constraints.yaml: item {i} sem 'type'")
        self.constraints = [c for c in items if c.get("enabled", True)]

    # ---------------- optimizer.yaml ------------------------------------------------------------------------
    def _optimizer(self, p):
        y = _load_yaml(p("optimizer.yaml"), ("method", "maxiter", "ftol", "fail_penalty", "acceptance", "fixed_cl",
                                             "condition"))
        self.method = y.get("method", "SLSQP")
        if self.method != "SLSQP":
            raise SystemExit("optimizer.yaml: so 'SLSQP' e suportado")
        self.maxiter = int(y.get("maxiter", 10))
        self.ftol = float(y.get("ftol", 1e-6))
        self.fail_penalty = float(y.get("fail_penalty", 1.0))   # design que falha: J = J0 * (1 + fail_penalty)
        a = _check_keys(y.get("acceptance"), ("residual_margin", "residual_other_max"), "optimizer.yaml/acceptance")
        self.residual_margin = float(a.get("residual_margin", 1.5))
        self.residual_other_max = float(a.get("residual_other_max", -4.0))
        f = _check_keys(y.get("fixed_cl"), ("dalpha",), "optimizer.yaml/fixed_cl")
        self.fixed_cl_dalpha = float(f.get("dalpha", 0.05))  # graus; derivada a C_L fixo de funcionais aero
        self._condition(y.get("condition"))

    def _condition(self, cond):
        """Condicao de voo da otimizacao: C_L fixo (alfa ajustado pelo SU2) ou alfa fixo.
        Vira chaves do SU2 aplicadas em TODAS as etapas (sobrescreve o solver.cfg). Sem o bloco: vale o solver.cfg."""
        self.condition_keys = {}
        if cond:
            cond = _check_keys(cond, ("mode", "alpha", "target_cl"), "optimizer.yaml/condition")
            mode = cond.get("mode")
            if mode == "fixed_cl":
                self.condition_keys["FIXED_CL_MODE"] = "YES"
                if "target_cl" in cond:
                    self.condition_keys["TARGET_CL"] = f"{float(cond['target_cl']):g}"
            elif mode == "fixed_alpha":
                self.condition_keys["FIXED_CL_MODE"] = "NO"
                if "alpha" in cond:
                    self.condition_keys["AOA"] = f"{float(cond['alpha']):g}"
            else:
                raise SystemExit("optimizer.yaml/condition/mode: use fixed_cl ou fixed_alpha")
            bad = {"fixed_cl": "alpha", "fixed_alpha": "target_cl"}[mode]
            if bad in cond:
                raise SystemExit(f"optimizer.yaml/condition: '{bad}' nao se aplica a mode {mode}")
        self.cfg.update(self.condition_keys)
        self.fixed_cl = self.cfg.get("FIXED_CL_MODE", "NO").upper() == "YES"
        if self.fixed_cl and "TARGET_CL" not in self.cfg:
            raise SystemExit("C_L fixo sem TARGET_CL (solver.cfg ou optimizer.yaml/condition/target_cl)")

    def stamp(self):
        """O que define os resultados do SU2 guardados em work/ (o cache usa so o vetor dv como chave)."""
        txt = {f: open(os.path.join(self.dir, f)).read() for f in sorted(os.listdir(self.dir))
               if f == "solver.cfg" or (f.startswith("solver_") and f.endswith(".cfg"))}
        return {"solver": txt, "mesh": os.path.basename(self.mesh), "condition": self.condition_keys,
                "ffd": [self.ffd_from_mesh, self.ffd_tag, list(self.ffd_degree), self.ffd_definition],
                "dv": [self.dv_directions, self.dv_fix]}

    def adj_files(self, suffix):
        """(restart_adj, solution_adj) com o sufixo do objetivo do adjunto."""
        return self.restart_adj_base + suffix + ".dat", self.solution_adj_base + suffix + ".dat"
