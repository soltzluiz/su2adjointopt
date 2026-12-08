"""Cadeia de chamadas do SU2 (uma por etapa) e cache por design. Nao sabe nada de otimizador nem de restricoes.

    1  SU2_DEF FFD_SETTING   caixa FFD na malha baseline            (uma vez: work/setup/mesh_ffd.su2)
                             param: python -> so copia a malha sem bloco FFD (a FFD e feita em param.py)
    2  SU2_DEF               deforma a malha para o vetor dv TOTAL  (sempre a partir do baseline, nunca acumulado)
    3  SU2_CFD               primal na malha deformada
    4  SU2_CFD_AD            adjunto discreto do objetivo
    5  SU2_DOT_AD            projecao do adjunto nos DVs (inclui o adjunto da deformacao de malha)
    +  funcionais extras (restricoes aerodinamicas): 4 e 5 de novo com outro OBJECTIVE_FUNCTION

Cada design vive em work/dsn_<hash(dv)>/ com result.json; pedir o mesmo dv de novo nao roda nada.
Configuracao de cada etapa = solver.cfg + FORCED + condicao de voo (optimizer.yaml) + solver_<etapa>.cfg + chaves
da etapa (nesta ordem). work/stamp.json guarda o que gerou o cache; mudou -> erro pedindo 'clean'.
"""
import hashlib
import json
import os
import re
import shutil

import numpy as np

from . import cluster, ffd, su2
from .param import Box, Param
from .config import COMBO_SUFFIX, OBJECTIVES, adj_suffix, objective_keys

# Chaves que o framework impoe, com o motivo (README, achados 1 e 6):
#   FFD_CONTINUITY: 2ND_DERIVATIVE congela as 3 primeiras camadas sem aviso -> DVs mortos
#   SENS_REMOVE_SHARP: no adjunto discreto usa eps = coef * 1 m e zera a sensibilidade da asa
FORCED = {"FFD_CONTINUITY": "NO_DERIVATIVE", "SENS_REMOVE_SHARP": "NO"}
# chaves do cfg com caminho: um caminho absoluto local vira o caminho do servidor (cluster.yaml, modo fila)
PATH_KEYS = ("MESH_FILENAME", "MESH_OUT_FILENAME", "DV_FILENAME", "SOLUTION_FILENAME", "SOLUTION_ADJ_FILENAME")


class Pipeline:
    def __init__(self, case):
        self.c = case
        self._mesh = None
        self._stamped = False
        self.runner = cluster.make_runner(case.cluster, case.name)
        self._last_log = None

    def check_stamp(self):
        """Recusa misturar no cache resultados de configuracoes diferentes (ex.: C_L fixo x alfa fixo)."""
        if getattr(self, "_stamped", False):
            return
        path, now = os.path.join(self.c.work, "stamp.json"), json.loads(json.dumps(self.c.stamp()))
        if os.path.exists(path):
            old = json.load(open(path))
            diff = [k for k in now if old.get(k) != now[k]]
            if diff:
                raise SystemExit(f"{self.c.work} foi gerado com outra configuracao ({', '.join(diff)} mudou). "
                                 f"Rode 'clean' (ou aponte 'work:' do design.yaml para outra pasta).")
        else:
            os.makedirs(self.c.work, exist_ok=True)
            json.dump(now, open(path, "w"), indent=1)
        self._stamped = True

    # ---------------- malha com FFD e lista de DVs ---------------------------------------------------------------
    @property
    def mesh(self):
        """Malha com a caixa FFD (saida da etapa 1); define camadas fixas e a lista de DVs."""
        if self._mesh is None:
            if not os.path.exists(self.c.mesh_ffd):
                raise SystemExit(f"{self.c.mesh_ffd} nao existe: rode 'setup' primeiro")
            # cache da superficie numa pasta LOCAL do caso (a malha pode estar na rede: le uma vez so)
            m = ffd.read_su2(self.c.mesh_ffd, cache=self.c.cache_dir, with_ffd=self.c.param == "su2")
            c = self.c
            if c.param == "python":
                self.boxes = [Box(b["tag"], b["definition"], b["degree"], b["fix"] or c.dv_fix,
                                  b["directions"] or c.dv_directions) for b in c.ffd_boxes]
                self._param = Param.from_boxes(m, self.boxes, c.markers, c.ffd_protect)
                self.fix = self._param.fix
                self.tag = ", ".join(b.tag for b in self.boxes)
                self.dvs = self._param.labels
            else:
                self.fix = ffd.auto_fixed_layers(m) if c.dv_fix == "auto" else \
                    {k: list(c.dv_fix.get(k, [])) for k in "ijk"}
                self.dvs = ffd.dv_list(m["ffd_degree"], c.dv_directions, self.fix)
                self.tag = m.get("ffd_tag", c.ffd_tag)
                self._param = Param.from_su2(m, self.dvs, self.tag)
            self._mesh = m
        return self._mesh

    @property
    def param(self):
        """param.Param: X = X0 + B (dv * D) na superficie deformavel (modo su2 ou python)."""
        self.mesh
        return self._param

    @property
    def ndv(self):
        self.mesh
        return self.param.ndv

    def dv_cfg(self, dv):
        """DV_KIND/DV_PARAM/DV_VALUE. SU2_DEF e SU2_DOT leem estas (DEFINITION_DV e so do python do SU2)."""
        self.mesh
        if self.c.param == "python":   # posicoes dos nos no arquivo DV_FILENAME (step2_deform)
            return {"DV_KIND": "SURFACE_FILE", "DV_PARAM": "( 1.0 )", "DV_VALUE": "0.0",
                    "DV_FILENAME": "surface_positions.dat"}
        return {"DV_KIND": ", ".join(["FFD_CONTROL_POINT"] * len(self.dvs)),
                "DV_PARAM": "; ".join(f"( {self.tag}, {i}, {j}, {k}, {d[0]:g}, {d[1]:g}, {d[2]:g} )"
                                      for i, j, k, d in self.dvs),
                "DV_VALUE": ", ".join(f"{v:.12e}" for v in dv)}

    # ---------------- infraestrutura -----------------------------------------------------------------------------
    def _cfg(self, stage, keys):
        c = self.c
        ov = {"DV_MARKER": f"( {', '.join(c.markers)} )", **c.boundary_keys, **FORCED, **c.condition_keys,
              **c.stage_cfg[stage], **keys}
        if c.param == "su2" and not c.ffd_from_mesh:
            ov["FFD_DEFINITION"] = "(" + ", ".join([c.ffd_tag] + [f"{x:g}" for x in c.ffd_definition]) + ")"
            ov["FFD_DEGREE"] = "(" + ", ".join(map(str, c.ffd_degree)) + ")"
        for k in PATH_KEYS:
            if k in ov:
                ov[k] = c.cluster.to_unix(ov[k])
        return ov

    def _step(self, stage, d, exe, keys, expect, nproc=None):
        """Escreve <d>/<etapa>.cfg e roda o executavel em d. Devolve a configuracao efetiva (dict)."""
        os.makedirs(d, exist_ok=True)
        ov = self._cfg(stage, keys)
        cfg = os.path.join(d, stage + ".cfg")
        su2.write_cfg(self.c.cfg_path, ov, cfg)
        self._last_log = self.runner.run(exe, cfg, d, nproc or self.c.nproc, expect, stage)
        return {**self.c.cfg, **ov}

    def _converged(self, d, eff):
        return su2.check_converged(os.path.join(d, self.c.history), int(eff.get("ITER", 999999)),
                                   float(eff.get("CONV_RESIDUAL_MINVAL", -8)), self.c.residual_margin,
                                   self.c.residual_other_max)

    @staticmethod
    def _rel(path, d):
        """Caminho relativo de d ate path, com '/' (vai no cfg; o SU2 roda em d). Sem symlink: funciona em pasta
        de rede no Windows e no servidor."""
        return os.path.relpath(path, d).replace("\\", "/")

    def _link_primal(self, primal_dir, d, copy=False):
        """Chaves para ler a solucao do primal em outra rodada: SOLUTION_FILENAME relativo (o SU2 tira e repoe o
        .dat, CConfig::GetFilename). flow.meta tem nome fixo no SU2 (CEulerSolver: "flow" + ".meta" na pasta da
        rodada) e leva o AoA do C_L fixo e dCD/dCL: sem ele o adjunto usa o AoA do cfg (README, achado 7) -> copia.
        copy: mantido por compatibilidade (a solucao nunca e escrita por cima: RESTART_FILENAME e local a d)."""
        os.makedirs(d, exist_ok=True)
        meta = os.path.join(primal_dir, "flow.meta")
        if os.path.exists(meta):
            shutil.copyfile(meta, os.path.join(d, "flow.meta"))
        return {"SOLUTION_FILENAME": self._rel(os.path.join(primal_dir, self.c.restart_flow), d)}

    # ---------------- etapas -------------------------------------------------------------------------------------
    def step1_ffd_box(self):
        self.check_stamp()
        d = os.path.dirname(self.c.mesh_ffd)
        os.makedirs(d, exist_ok=True)
        if self.c.param == "python":
            if not os.path.exists(self.c.mesh):
                raise SystemExit(f"malha {self.c.mesh} nao encontrada")
            self._mesh = None
            self.mesh                 # baseline usada direto; so monta o cache local da superficie
            return
        elif self.c.ffd_from_mesh:
            shutil.copy(self.c.mesh, self.c.mesh_ffd)
        else:
            base = os.path.join(d, "mesh_base.su2")
            ffd.strip_ffd(self.c.mesh, base)   # malha pode trazer bloco FFD antigo/parcial (README, achado 10)
            self._step("setup", d, "SU2_DEF",
                       {"MESH_FILENAME": base, "MESH_OUT_FILENAME": "mesh_ffd.su2", "DV_KIND": "FFD_SETTING",
                        "DV_PARAM": "( 1.0 )", "DV_VALUE": "0.0"}, ["mesh_ffd.su2"], nproc=1)
        self._mesh = None

    def write_positions(self, path, dv):
        """SURFACE_FILE: 'indice_global x y z' de TODOS os nos dos marcadores deformaveis. O SU2_DEF faz
        VarCoord = (posicao do arquivo) - (posicao atual) em todo vertice do DV_MARKER, e a posicao de um no ausente
        do arquivo vale 0 -> ele iria para a origem (CSurfaceMovement::SetExternal_Deformation; README, achado 43).
        Custo da leitura no SU2 ~ n_linhas x n_vertices (busca linear)."""
        P = self.param
        np.savetxt(path, np.c_[P.nodes, P.X0 + P.displacement(dv)], fmt=["%d", "%.15e", "%.15e", "%.15e"])

    def step2_deform(self, d, dv, out=None):
        """Malha deformada em out (padrao: <d>/mesh_def.su2). Modo fila: out = MESH/<caso>/<baseline>_<design>.su2.
        Sem OUTPUT_FILES em solver_deform.cfg: so a superficie (surface_deformed.csv), nada de volume em .vtu."""
        if self.c.param == "python":
            os.makedirs(d, exist_ok=True)
            self.write_positions(os.path.join(d, "surface_positions.dat"), dv)
        out = out or "mesh_def.su2"
        keys = {"MESH_FILENAME": self.c.mesh_ffd, "MESH_OUT_FILENAME": out, "DEFORM_CONSOLE_OUTPUT": "YES",
                **self.dv_cfg(dv)}
        if "OUTPUT_FILES" not in self.c.stage_cfg["deform"]:
            keys["OUTPUT_FILES"] = "( SURFACE_CSV )"
        self._step("deform", d, "SU2_DEF", keys, [out, "surface_deformed.csv"])
        su2.check_deform(self._last_log)

    def step3_primal(self, d, mesh, keys=None):
        eff = self._step("primal", d, "SU2_CFD", {"MATH_PROBLEM": "DIRECT", "MESH_FILENAME": mesh,
                                                  "RESTART_SOL": "NO", **(keys or {})},
                         [self.c.restart_flow, self.c.history])
        return self._converged(d, eff)

    def step4_adjoint(self, d, mesh, primal_dir, suffix, keys=None):
        sol = self._link_primal(primal_dir, d)
        eff = self._step("adjoint", d, "SU2_CFD_AD", {"MATH_PROBLEM": "DISCRETE_ADJOINT", "MESH_FILENAME": mesh,
                                                      "RESTART_SOL": "NO", **sol, **(keys or {})},
                         [self.c.adj_files(suffix)[0]])
        return self._converged(d, eff)

    def step5_dot(self, d, mesh, adjoint_dir, suffix, keys=None):
        os.makedirs(d, exist_ok=True)
        # SOLUTION_ADJ_FILENAME relativo: o SU2 acrescenta o sufixo do objetivo e .dat (restart_adj -> _combo.dat)
        sol = {"SOLUTION_ADJ_FILENAME": self._rel(os.path.join(adjoint_dir, self.c.restart_adj_base), d)}
        keys = {**sol, **(keys or {})}
        if self.c.param == "python":
            # dJ/dX por no (inclui o adjunto da deformacao de malha) -> projecao aqui (param.Param.project)
            self._step("dot", d, "SU2_DOT_AD", {"MATH_PROBLEM": "DISCRETE_ADJOINT", "MESH_FILENAME": mesh,
                                                "OUTPUT_FILES": "( SURFACE_CSV )", "SURFACE_SENS_FILENAME": "surface_sens",
                                                **self.dv_cfg(None), **(keys or {})}, ["surface_sens.csv"])
            g = self.param.project(self.read_sens(os.path.join(d, "surface_sens.csv")))
        else:
            self._step("dot", d, "SU2_DOT_AD", {"MATH_PROBLEM": "DISCRETE_ADJOINT", "MESH_FILENAME": mesh,
                                                "GRAD_OBJFUNC_FILENAME": "of_grad.dat",
                                                **self.dv_cfg(np.zeros(self.ndv)), **(keys or {})}, ["of_grad.dat"])
            g = np.array(su2.read_grad(os.path.join(d, "of_grad.dat")))
        if len(g) != self.ndv:
            raise RuntimeError(f"of_grad.dat com {len(g)} valores, esperado {self.ndv}")
        return g

    def read_sens(self, path):
        """surface_sens.csv (PointID, x, y, z, Sensitivity_x/y/z, ...) -> dJ/dX nos nos da parametrizacao."""
        head = [h.strip().strip('"') for h in open(path).readline().split(",")]
        cols = [head.index(k) for k in ("PointID", "Sensitivity_x", "Sensitivity_y", "Sensitivity_z")]
        a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=cols, ndmin=2)
        S = np.zeros((len(self.mesh["xyz"]), 3))
        S[a[:, 0].astype(int)] = a[:, 1:]
        miss = np.setdiff1d(self.param.nodes[np.any(self.param.B != 0, axis=1)], a[:, 0].astype(int))
        if len(miss):
            raise RuntimeError(f"{path}: {len(miss)} nos moveis sem sensibilidade")
        return S[self.param.nodes]

    # ---------------- objetivo ------------------------------------------------------------------------------------
    # Sem optimizer.yaml/objective: J = coluna do OBJECTIVE_FUNCTION do solver.cfg (como antes).
    # Com ele: J = sum w_i F_i / |F_i0|, F_i0 = valor no baseline (work/objective_norm.json, gravado pelo primal do
    # baseline). O adjunto roda o mesmo combinado com pesos w_i/|F_i0| -> gradiente de J direto, um adjunto so.
    def _norm_path(self):
        return os.path.join(self.c.work, "objective_norm.json")

    def obj_norm(self):
        p = self._norm_path()
        return json.load(open(p)) if os.path.exists(p) else None

    def objective_value(self, h):
        c = self.c
        if not c.obj_normalized:
            return h[c.obj_col]
        F0 = self.obj_norm()
        return sum(w * h[OBJECTIVES[t][1]] / abs(F0[t]) for t, w in zip(c.obj_terms, c.obj_weights))

    def _obj_weights(self):
        """Pesos de J (w_i/|F_i0|) e o fator s = max|peso|. O SU2 recebe pesos/s (max 1): o residuo do adjunto escala
        com os pesos (1/B0 ~ 1e3 somaria 3 ordens e o criterio absoluto de convergencia rejeitaria um adjunto
        convergido, README, achado 37). O gradiente do SU2 volta multiplicado por s."""
        F0 = self.obj_norm()
        w = [wi / abs(F0[t]) for t, wi in zip(self.c.obj_terms, self.c.obj_weights)]
        return w, max(abs(x) for x in w)

    def objective_run_keys(self):
        c = self.c
        if not c.obj_normalized:
            return {}
        w, sc = self._obj_weights()
        return objective_keys(c.obj_terms, [x / sc for x in w], c.monitoring)

    def objective_grad_scale(self):
        return self._obj_weights()[1] if self.c.obj_normalized else 1.0

    def _save_norm(self, h):
        F0 = {t: h[OBJECTIVES[t][1]] for t in self.c.obj_terms}
        zero = [t for t, v in F0.items() if v == 0]
        if zero:
            raise SystemExit(f"objetivo combinado: {zero} = 0 no baseline, nao da para normalizar")
        json.dump(F0, open(self._norm_path(), "w"), indent=1)

    # ---------------- funcional extra (restricao aerodinamica) ---------------------------------------------------
    def functional(self, d, mesh, name):
        """Valor e gradiente de um funcional F do SU2 (ex.: BUFFET) no design ja resolvido em d/direct.

        C_L fixo: o otimizador ve F a C_L constante, dF/dx|CL = dF/dx|a - (dF/dCL) dCL/dx|a. O SU2 so aplica essa
        correcao ao CD e aos momentos (CEulerSolver::Evaluate_ObjFunc). Aqui:
          a) dF/dCL por diferenca central em alfa: 2 primais curtos a alfa fixo = alfa* +- dalpha (restart);
          b) adjunto do objetivo combinado F - (dF/dCL) CL  (OBJECTIVE_FUNCTION=(LIFT.., F..), sufixo _combo).
        Verificacao gratis: o Sens_AoA desse adjunto deve ser ~0 (dF/da - dF/dCL dCL/da = 0); fica em 'sens_aoa_ratio'.
        """
        c = self.c
        col = OBJECTIVES[name][1]
        h = su2.read_history(os.path.join(d, "direct", c.history))
        out = {"value": h[col]}
        n = len(c.monitoring)
        keys = {"HISTORY_OUTPUT": "( ITER, RMS_RES, SENSITIVITY )"}
        if c.fixed_cl:
            a0, da, r = h["AoA"], c.fixed_cl_dalpha, {}
            for s, tag in ((+1, "p"), (-1, "m")):
                dd = os.path.join(d, f"direct_{name.lower()}_a{tag}")
                done = os.path.join(dd, c.history)
                if os.path.exists(done) and os.path.exists(os.path.join(dd, c.restart_flow)):
                    r[s] = su2.read_history(done)       # ja rodado (ex.: so o adjunto precisou refazer)
                    continue
                sol = self._link_primal(os.path.join(d, "direct"), dd, copy=True)
                # DISCARD_INFILES: senao o SU2 troca o AOA pelo do flow.meta (CSolver::Read_SU2_Restart_Metadata)
                r[s] = self.step3_primal(dd, mesh, {**sol, "RESTART_SOL": "YES", "FIXED_CL_MODE": "NO",
                                                    "DISCARD_INFILES": "YES", "AOA": f"{a0 + s * da:.10f}"})
            dF, dCL = r[1][col] - r[-1][col], r[1]["CL"] - r[-1]["CL"]
            k = dF / dCL
            out.update(dF_dCL=k, dF_dalpha=dF / (2 * da), dCL_dalpha=dCL / (2 * da))
            # LIFT PRIMEIRO: com o marcador repetido em MARKER_MONITORING, o SU2 soma as forcas so na 1a ocorrencia
            # (FindMonitoringIndex); o CL na 2a fica 0 e o termo de correcao sumiria. Funcionais como o BUFFET sao
            # atribuidos a todas as ocorrencias (CNSSolver::Buffet_Monitoring). Verificado pelo Sens_AoA ~ 0.
            keys.update({"OBJECTIVE_FUNCTION": "( " + ", ".join(["LIFT"] * n + [name] * n) + " )",
                         "OBJECTIVE_WEIGHT": "( " + ", ".join([f"{-k:.12e}"] * n + ["1.0"] * n) + " )",
                         "MARKER_MONITORING": "( " + ", ".join(c.monitoring * 2) + " )"})
            suffix = COMBO_SUFFIX
        else:
            keys.update({"OBJECTIVE_FUNCTION": name, "OBJECTIVE_WEIGHT": "1.0",
                         "MARKER_MONITORING": "( " + ", ".join(c.monitoring) + " )"})
            suffix = adj_suffix([name], n)   # n>1 marcadores: o SU2 repete o objetivo -> _combo
        ha = self.step4_adjoint(os.path.join(d, f"adjoint_{name.lower()}"), mesh, os.path.join(d, "direct"),
                                suffix, keys)
        g = self.step5_dot(os.path.join(d, f"dot_{name.lower()}"), mesh, os.path.join(d, f"adjoint_{name.lower()}"),
                           suffix, {k: v for k, v in keys.items() if k != "HISTORY_OUTPUT"})
        out["grad"] = g.tolist()
        if c.fixed_cl and "Sens_AoA" in ha and out["dF_dalpha"] != 0:
            out["sens_aoa_ratio"] = ha["Sens_AoA"] / out["dF_dalpha"]
            if abs(out["sens_aoa_ratio"]) > 0.1:
                print(f"  aviso: {name} a C_L fixo: Sens_AoA do adjunto combinado = {out['sens_aoa_ratio']:.2f} x dF/da "
                      f"(ideal 0): correcao de C_L incompleta, gradiente suspeito", flush=True)
        return out

    # ---------------- avaliacao com cache ------------------------------------------------------------------------
    def design_dir(self, dv):
        key = hashlib.sha1(np.round(np.asarray(dv, float), 12).tobytes()).hexdigest()[:10]
        return key, os.path.join(self.c.work, f"dsn_{key}")

    def design_mesh(self, key, d):
        """Malha deformada do design: modo fila -> ao lado da baseline (MESH/<caso>/<baseline>_<design>.su2);
        local -> <design>/deform/mesh_def.su2."""
        if self.c.morph_dir:
            stem = os.path.splitext(os.path.basename(self.c.mesh))[0]
            return os.path.join(self.c.morph_dir, f"{stem}_{key}.su2")
        return os.path.join(d, "deform", "mesh_def.su2")

    def evaluate(self, dv, functionals=()):
        """Objetivo (+ gradiente) e os funcionais pedidos no design dv. Cache em work/dsn_<hash>/result.json:
        um design ja avaliado so roda o que falta (ex.: um funcional novo).

        Falha do SU2 (su2.SolverFailure) -> design rejeitado: J = J0 * (1 + fail_penalty), sem gradiente.
        O line search do SLSQP recua em vez de abortar a otimizacao. O baseline tem que funcionar."""
        self.check_stamp()
        dv = np.asarray(dv, float)
        key, d = self.design_dir(dv)
        res = os.path.join(d, "result.json")
        out = json.load(open(res)) if os.path.exists(res) else None
        new = out is None
        if out is not None and ("failed" in out or all(f in out.get("functionals", {}) for f in functionals)):
            return out
        rms = lambda hh: {k[4:-1]: v for k, v in hh.items() if k.startswith("rms[")}
        mesh = self.design_mesh(key, d) if np.any(dv) else self.c.mesh_ffd
        if new and self.c.obj_normalized and np.any(dv) and self.obj_norm() is None:
            self.evaluate(np.zeros_like(dv))     # normalizacao do objetivo vem do baseline
        try:
            if new:
                os.makedirs(d, exist_ok=True)
                np.savetxt(os.path.join(d, "dv.dat"), dv)
                if np.any(dv):
                    self.step2_deform(os.path.join(d, "deform"), dv, mesh if self.c.morph_dir else None)
                    if self.c.morph_dir:     # vetor de DVs ao lado da malha exportada
                        np.savetxt(os.path.splitext(mesh)[0] + ".dv", dv)
                h = self.step3_primal(os.path.join(d, "direct"), mesh)
                if self.c.obj_normalized and not np.any(dv):
                    self._save_norm(h)
                keys = self.objective_run_keys()
                ha = self.step4_adjoint(os.path.join(d, "adjoint"), mesh, os.path.join(d, "direct"), self.c.adj_suffix,
                                        {**keys, "HISTORY_OUTPUT": "( ITER, RMS_RES, SENSITIVITY )"} if keys else None)
                g = self.step5_dot(os.path.join(d, "dot"), mesh, os.path.join(d, "adjoint"), self.c.adj_suffix,
                                   keys or None)
                out = {"J": self.objective_value(h), "CD": h.get("CD"), "CL": h.get("CL"),
                       "AoA": h.get("AoA", h.get("AOA")), "rms_primal": rms(h), "rms_adjoint": rms(ha),
                       "grad": (g * self.objective_grad_scale()).tolist()}
                if self.c.obj_normalized:
                    out["terms"] = {t: h[OBJECTIVES[t][1]] for t in self.c.obj_terms}
            out.setdefault("functionals", {})
            for f in functionals:
                if f not in out["functionals"]:
                    out["functionals"][f] = self.functional(d, mesh, f)
            status = "ok"
        except su2.SolverFailure as e:
            if not np.any(dv):
                raise  # baseline tem que funcionar
            J0 = self.evaluate(np.zeros_like(dv))["J"]
            out = {"J": J0 * (1 + self.c.fail_penalty), "CD": None, "CL": None, "AoA": None,
                   "grad": None, "failed": str(e)}
            stage = re.search(r"[\\/](deform|direct\w*|adjoint\w*|dot\w*)([\\/]|$)", str(e))
            status = "FALHOU:" + (stage.group(1) if stage else "?")
            print(f"design {key} rejeitado ({status}): {e}", flush=True)
            new = True
        json.dump(out, open(res, "w"))
        if new:
            self._log(key, dv, out, status)
        return out

    def _log(self, key, dv, out, status):
        """Uma linha por design novo em work/opt_hist.csv (funcionais como NOME=valor na ultima coluna)."""
        hist = os.path.join(self.c.work, "opt_hist.csv")
        first = not os.path.exists(hist)
        fun = " ".join(f"{k}={v['value']:.6e}" for k, v in out.get("functionals", {}).items())
        with open(hist, "a") as f:
            if first:
                f.write("design,J,CD,CL,AoA,dv_max,status,funcionais\n")
            f.write(f"{key},{out['J']:.8f},{out['CD']},{out['CL']},{out['AoA']},{np.abs(dv).max():.3e},{status},{fun}\n")
        if self.c.morph_dir and np.any(dv):   # indice das malhas exportadas, ao lado delas
            idx = os.path.join(self.c.morph_dir, os.path.splitext(os.path.basename(self.c.mesh))[0] + "_designs.csv")
            first = not os.path.exists(idx)
            mesh = self.design_mesh(key, None)
            with open(idx, "a") as f:
                if first:
                    f.write("design,J,CD,CL,dv_max,status,malha\n")
                f.write(f"{key},{out['J']:.8f},{out['CD']},{out['CL']},{np.abs(dv).max():.3e},{status},"
                        f"{os.path.basename(mesh) if os.path.exists(mesh) else ''}\n")
