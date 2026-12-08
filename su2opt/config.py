"""Carrega um caso: uma pasta com um arquivo por assunto. E o unico lugar que le os arquivos do usuario.

    cases/<caso>/
        design.yaml        malha, caixa FFD, variaveis de projeto (DVs)
        solver.cfg         cfg do SU2 (fisica, numerica, objetivo) - editado como qualquer cfg do SU2
        solver_<etapa>.cfg opcional: so as chaves que mudam numa etapa (deform, primal, adjoint, dot, setup)
        constraints.yaml   restricoes (geometricas e aerodinamicas), uma por item, liga/desliga com enabled
        optimizer.yaml     otimizador e criterios de aceitacao de um design

O resto e detectado do solver.cfg: paredes, simetria, objetivo e sufixo do adjunto, nomes de arquivos, C_L fixo.
Chave desconhecida num yaml -> erro com a lista de chaves validas (erro de digitacao nao passa calado).
Valor PREENCHER em qualquer arquivo do caso -> erro listando o que falta preencher (casos-modelo).
"""
import os

import yaml

from .cluster import Cluster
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
# funcionais de forca: o SU2 so os soma na 1a ocorrencia de um marcador repetido em MARKER_MONITORING
FORCE_OBJ = ("DRAG", "LIFT", "SIDEFORCE", "EFFICIENCY", "MOMENT_X", "MOMENT_Y", "MOMENT_Z", "FORCE_X", "FORCE_Y",
             "FORCE_Z")
FILL = "PREENCHER"
UNITS = {"m": 1.0, "mm": 1e-3}   # unidades aceitas para malha e ferragem (em metros)   # marcador de campo obrigatorio nos casos-modelo


def adj_suffix(terms, n_markers):
    """Sufixo do arquivo adjunto que o SU2 vai gravar. Com 1 objetivo e n>1 marcadores monitorados o SU2 repete o
    objetivo por marcador (CConfig, 'one objective and more than one marker') -> nObj>1 -> '_combo'."""
    return OBJECTIVES[terms[0]][0] if len(terms) * n_markers == 1 else COMBO_SUFFIX


def objective_keys(terms, weights, monitoring):
    """OBJECTIVE_FUNCTION/OBJECTIVE_WEIGHT/MARKER_MONITORING de um objetivo combinado sum w_i F_i, F_i somado sobre
    todos os marcadores monitorados. Termo de FORCA PRIMEIRO: num marcador repetido o SU2 so soma as forcas na
    1a ocorrencia (FindMonitoringIndex); BUFFET entra em todas (CNSSolver::Buffet_Monitoring)."""
    n = len(monitoring)
    return {"OBJECTIVE_FUNCTION": "( " + ", ".join(t for t in terms for _ in range(n)) + " )",
            "OBJECTIVE_WEIGHT": "( " + ", ".join(f"{w:.12e}" for w in weights for _ in range(n)) + " )",
            "MARKER_MONITORING": "( " + ", ".join(list(monitoring) * len(terms)) + " )"}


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
        self._check_filled()
        self._design(p)
        self._solver(p)
        self._constraints(p)
        self._optimizer(p)

    def _check_filled(self):
        """Casos-modelo trazem PREENCHER nos campos que dependem da geometria do usuario: recusa rodar com eles."""
        miss = []
        for f in sorted(os.listdir(self.dir)):
            if f.endswith((".yaml", ".cfg")):
                for i, line in enumerate(open(os.path.join(self.dir, f)), 1):
                    code = line.split("#")[0] if f.endswith(".yaml") else line.split("%")[0]
                    if FILL in code:
                        miss.append(f"  {f}:{i}: {line.strip()}")
        if miss:
            raise SystemExit(f"{self.dir}: preencha os campos marcados {FILL}:\n" + "\n".join(miss))

    # ---------------- design.yaml ----------------------------------------------------------------------------
    def _design(self, p):
        y = _load_yaml(p("design.yaml"), ("name", "mesh", "units", "nproc", "work", "markers", "boundaries", "param", "ffd", "dv"),
                       ("mesh", "ffd"))
        self.name = y.get("name", os.path.basename(self.dir))
        # cluster.yaml (opcional): execucao em fila com pastas de rede (cluster.py). Sem ele: local, como sempre.
        self.cluster = Cluster(p("cluster.yaml"))
        k = self.cluster
        if k.queue:
            # mesh relativo a pasta topo (ex.: MESH/tdp/baseline.su2); saidas nas pastas padrao da rede
            self.mesh = y["mesh"] if os.path.isabs(y["mesh"]) else k.in_root(y["mesh"])
            self.work = p(y["work"]) if "work" in y else k.in_root("SIMULATION", self.name)
            self.sandbox = k.in_root("SANDBOX", self.name)
            self.posproc = k.in_root("POSPROC", self.name)
            self.morph_dir = os.path.dirname(self.mesh)       # malhas deformadas ao lado da baseline
        else:
            self.mesh = p(y["mesh"])
            self.work = p(y.get("work", "work"))
            self.sandbox = self.work
            self.posproc = os.path.join(self.work, "post")
            self.morph_dir = None
        self.cache_dir = os.path.join(self.dir, ".cache")    # local: cache da superficie da malha (nao vai a rede)
        self.nproc = int(os.environ.get("SU2_NP", y.get("nproc", 4)))   # SU2_NP no ambiente tem prioridade
        self.mesh_ffd = os.path.join(self.work, "setup", "mesh_ffd.su2")
        self.markers_yaml = y.get("markers")
        self.boundaries = _check_keys(y.get("boundaries"), ("deform", "walls", "farfield", "symmetry"),
                                      "design.yaml/boundaries")
        if self.boundaries:
            if self.markers_yaml:
                raise SystemExit("design.yaml: use 'markers' OU 'boundaries/deform', nao os dois")
            for k in ("deform", "walls", "farfield"):
                if not self.boundaries.get(k):
                    raise SystemExit(f"design.yaml/boundaries: '{k}' vazio")
            self.markers_yaml = list(self.boundaries["deform"])

        # param: su2 (FFD do SU2, padrao) | python (FFD em python + SURFACE_FILE no SU2; caixas quaisquer, varias,
        # protecao de juncoes). README, secao Referencia/design.yaml.
        self.param = str(y.get("param", "su2"))
        if self.param not in ("su2", "python"):
            raise SystemExit("design.yaml/param: use su2 ou python")
        f = _check_keys(y["ffd"], ("from_mesh", "tag", "degree", "definition", "boxes", "protect"), "design.yaml/ffd")
        self.ffd_from_mesh = bool(f.get("from_mesh", False))
        self.ffd_tag = f.get("tag", "BOX")
        self.ffd_degree = tuple(f.get("degree", (0, 0, 0)))
        self.ffd_definition = f.get("definition")
        self.ffd_boxes = None
        self.ffd_protect = None
        if self.param == "python":
            self.mesh_ffd = self.mesh      # sem caixa no SU2: a baseline e usada direto (nem copia, nem FFD_SETTING)
        if self.param == "su2":
            for k in ("boxes", "protect"):
                if k in f:
                    raise SystemExit(f"design.yaml/ffd/{k} so existe com param: python")
            if not self.ffd_from_mesh and (self.ffd_definition is None or len(self.ffd_definition) != 24):
                raise SystemExit("design.yaml/ffd: 'definition' precisa de 24 numeros (8 vertices x,y,z) ou from_mesh: true")
        else:
            if self.ffd_from_mesh:
                raise SystemExit("design.yaml/ffd/from_mesh nao existe com param: python (use definition ou boxes)")
            boxes = f.get("boxes")
            if boxes is None:          # forma de 1 caixa (tag/degree/definition) tambem vale
                boxes = [{"tag": self.ffd_tag, "degree": list(self.ffd_degree), "definition": self.ffd_definition}]
            elif "definition" in f or "degree" in f:
                raise SystemExit("design.yaml/ffd: use 'boxes' OU tag/degree/definition, nao os dois")
            self.ffd_boxes = []
            for n, b in enumerate(boxes):
                b = _check_keys(b, ("tag", "degree", "definition", "fix", "directions"), f"design.yaml/ffd/boxes[{n}]")
                if b.get("definition") is None or len(b["definition"]) != 24 or len(b.get("degree", ())) != 3:
                    raise SystemExit(f"design.yaml/ffd/boxes[{n}]: 'definition' (24 numeros) e 'degree' (3) obrigatorios")
                self.ffd_boxes.append({"tag": str(b.get("tag", f"BOX{n}")), "degree": [int(x) for x in b["degree"]],
                                       "definition": [float(x) for x in b["definition"]], "fix": b.get("fix"),
                                       "directions": b.get("directions")})
            tags = [b["tag"] for b in self.ffd_boxes]
            if len(set(tags)) != len(tags):
                raise SystemExit(f"design.yaml/ffd/boxes: tags repetidas {tags}")
            pr = f.get("protect")
            if pr is not None:
                pr = _check_keys(pr, ("markers", "regions", "blend"), "design.yaml/ffd/protect")
                for r in pr.get("regions", []):
                    if len(r) != 6:
                        raise SystemExit("design.yaml/ffd/protect/regions: [xmin, ymin, zmin, xmax, ymax, zmax]")
                self.ffd_protect = pr

        self.units = str(y.get("units", "m"))           # unidade da malha (converte a ferragem do clearance)
        if self.units not in UNITS:
            raise SystemExit(f"design.yaml/units: use um de {list(UNITS)}")
        d = _check_keys(y.get("dv"), ("directions", "fix", "scale", "bound", "max_displacement"), "design.yaml/dv")
        self.dv_directions = [tuple(map(float, v)) for v in d.get("directions", [[0, 0, 1]])]
        self.dv_fix = d.get("fix", "auto")
        self.dv_scale = self._auto_scale() if d.get("scale") == "auto" else float(d.get("scale", 0.01))  # x = dv/scale
        if "bound" in d and "max_displacement" in d:
            raise SystemExit("design.yaml/dv: use 'bound' OU 'max_displacement', nao os dois")
        # |x| <= bound; max_displacement = deslocamento maximo de um ponto de controle (unidade da malha)
        self.dv_bound = (float(d["max_displacement"]) / self.dv_scale if "max_displacement" in d
                         else float(d.get("bound", 1.0)))

    def _auto_scale(self):
        """scale: auto = 1% da menor aresta da caixa FFD (independe da unidade da malha)."""
        defs = [b["definition"] for b in self.ffd_boxes] if self.ffd_boxes else [self.ffd_definition]
        if defs[0] is None:
            raise SystemExit("design.yaml/dv/scale: auto precisa de ffd/definition (com from_mesh, informe um numero)")
        out = []
        for dfn in defs:      # varias caixas: a menor aresta de todas
            C = [list(map(float, dfn[3 * i:3 * i + 3])) for i in range(8)]
            edge = lambda a, b: sum((C[a][q] - C[b][q]) ** 2 for q in range(3)) ** 0.5
            out.append(min(edge(1, 0), edge(3, 0), edge(4, 0)))
        return 0.01 * min(out)

    def mesh_markers(self):
        """Marcadores (MARKER_TAG) da malha original, sem carregar a malha."""
        if not os.path.exists(self.mesh):
            raise SystemExit(f"malha {self.mesh} nao encontrada (design.yaml/mesh)")
        with open(self.mesh) as f:
            return [ln.split("=", 1)[1].strip() for ln in f if ln.lstrip().startswith("MARKER_TAG")]

    # ---------------- solver.cfg (+ solver_<etapa>.cfg) ------------------------------------------------------
    def _solver(self, p):
        self.cfg_path = p("solver.cfg")
        self.cfg = read_cfg(self.cfg_path)
        self.stage_cfg = {s: read_cfg(p(f"solver_{s}.cfg")) if os.path.exists(p(f"solver_{s}.cfg")) else {}
                          for s in STAGES}
        cfg = self.cfg
        self.boundary_keys = self._boundary_keys() if self.boundaries else {}
        cfg.update(self.boundary_keys)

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
        self.objective = obj                       # pode ser trocado por optimizer.yaml/objective (_objective)
        self.obj_terms, self.obj_weights, self.obj_normalized = [obj], [1.0], False
        self.obj_col = OBJECTIVES[obj][1]
        self.adj_suffix = adj_suffix(self.obj_terms, len(self.monitoring))
        self.solver = cfg.get("SOLVER", "EULER").upper()
        self.viscous = self.solver in VISCOUS
        self.fixed_cl = cfg.get("FIXED_CL_MODE", "NO").upper() == "YES"

        # nomes de arquivo que o SU2 vai usar (o adjunto acrescenta o sufixo do objetivo)
        self.restart_flow = cfg.get("RESTART_FILENAME", "restart_flow") + ".dat"
        self.solution_flow = cfg.get("SOLUTION_FILENAME", "solution_flow") + ".dat"
        self.restart_adj_base = cfg.get("RESTART_ADJ_FILENAME", "restart_adj")
        self.solution_adj_base = cfg.get("SOLUTION_ADJ_FILENAME", "solution_adj")
        self.history = cfg.get("CONV_FILENAME", "history") + ".csv"

    def _boundary_keys(self):
        """design.yaml/boundaries -> MARKER_* do SU2 (um so lugar para os nomes dos contornos)."""
        b = self.boundaries
        names_mesh = self.mesh_markers()
        listed = [m for k in ("deform", "walls", "farfield", "symmetry") for m in (b.get(k) or [])]
        bad = [m for m in listed if m not in names_mesh]
        if bad:
            raise SystemExit(f"design.yaml/boundaries: {bad} nao existem na malha; marcadores da malha: {names_mesh}")
        left = [m for m in names_mesh if m not in listed]
        if left:
            raise SystemExit(f"design.yaml/boundaries: marcadores da malha sem condicao de contorno: {left}")
        if not set(b["deform"]) <= set(b["walls"]):
            raise SystemExit("design.yaml/boundaries: 'deform' tem que estar contido em 'walls'")
        solver = self.cfg.get("SOLVER", "EULER").upper()
        lst = lambda v: "( " + ", ".join(v) + " )"
        k = {"MARKER_FAR": lst(b["farfield"]), "MARKER_MONITORING": lst(b["walls"]), "MARKER_PLOTTING": lst(b["walls"])}
        if b.get("symmetry"):
            k["MARKER_SYM"] = lst(b["symmetry"])
        if solver in VISCOUS:
            k["MARKER_HEATFLUX"] = lst([f"{w}, 0.0" for w in b["walls"]])
        else:
            k["MARKER_EULER"] = lst(b["walls"])
        return k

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
                                             "condition", "objective"))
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
        if y.get("objective"):
            self._objective(y["objective"])

    def _objective(self, obj):
        """optimizer.yaml/objective {FUNCIONAL: peso}: J = sum peso_i F_i / |F_i(baseline)| (um adjunto so)."""
        if not isinstance(obj, dict):
            raise SystemExit("optimizer.yaml/objective: use {FUNCIONAL: peso, ...}, ex.: {DRAG: 1.0, BUFFET: 1.0}")
        terms = [str(t).upper() for t in obj]
        bad = [t for t in terms if t not in OBJECTIVES]
        if bad:
            raise SystemExit(f"optimizer.yaml/objective: {bad} desconhecido(s); validos: {list(OBJECTIVES)}")
        forces = [t for t in terms if t in FORCE_OBJ]
        if len(forces) > 1:
            raise SystemExit(f"optimizer.yaml/objective: no maximo um termo de forca ({forces}): o SU2 zera as forcas "
                             "na 2a ocorrencia de um marcador em MARKER_MONITORING")
        if "BUFFET" in terms and not self.viscous:
            raise SystemExit("optimizer.yaml/objective: BUFFET (descolamento) exige solver viscoso (NAVIER_STOKES/RANS)")
        if self.fixed_cl and len(terms) > 1:
            raise SystemExit("optimizer.yaml/objective combinado so a alfa fixo (condition/mode: fixed_alpha): "
                             "a C_L fixo o SU2 nao corrige os termos que nao sao CD/momento")
        order = forces + [t for t in terms if t not in FORCE_OBJ]          # forca primeiro
        w = {str(t).upper(): float(v) for t, v in obj.items()}
        self.obj_terms, self.obj_weights, self.obj_normalized = order, [w[t] for t in order], True
        self.objective = "+".join(order)
        self.obj_col = None                     # J calculado das colunas do history (pipeline.objective_value)
        self.adj_suffix = adj_suffix(order, len(self.monitoring))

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
        # chaves efetivas (comentarios e formatacao nao invalidam o cache)
        txt = {f: read_cfg(os.path.join(self.dir, f)) for f in sorted(os.listdir(self.dir))
               if f == "solver.cfg" or (f.startswith("solver_") and f.endswith(".cfg"))}
        st = {"solver": txt, "mesh": os.path.basename(self.mesh), "condition": self.condition_keys,
              "ffd": [self.ffd_from_mesh, self.ffd_tag, list(self.ffd_degree), self.ffd_definition],
              "dv": [self.dv_directions, self.dv_fix]}
        if self.param == "python":  # so quando existe (caches antigos do modo su2 continuam validos)
            st["param"] = ["python", self.ffd_boxes, self.ffd_protect]
        if self.obj_normalized:     # so quando existe (caches antigos continuam validos)
            st["objective"] = [self.obj_terms, self.obj_weights]
        if self.boundaries:
            st["boundaries"] = self.boundaries
        return st

    def adj_files(self, suffix):
        """(restart_adj, solution_adj) com o sufixo do objetivo do adjunto."""
        return self.restart_adj_base + suffix + ".dat", self.solution_adj_base + suffix + ".dat"
