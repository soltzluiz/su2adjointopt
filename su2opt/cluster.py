"""Execucao do SU2: local (mpirun, como sempre) ou em fila (job .yaml numa pasta de rede, Python no PC).

cluster.yaml (opcional, na pasta do caso) liga o modo fila:

    runner: queue                 # queue | local
    root_windows: "Z:/PROJ"       # pasta topo como o PC ve (o Python le/escreve por aqui)
    root_unix: "/dados/proj"      # a mesma pasta como o servidor ve (vai nos .cfg e job.yaml)
    version: "8.3.0"
    place: "free"
    ncpus: 80                     # numero ou por etapa {deform: 80, primal: 80, ...}
    walltime: {deform: 2h, primal: 1d, adjoint: 1d, dot: 4h}
    submit_cmd: ""                # vazio: o Python mostra o job e espera; ou ex.: plink -batch -load SRV "subjob {job}"
    poll_seconds: 120
    log_glob: ["*.log", "*.out", "*.o[0-9]*"]   # onde o stdout do SU2 aparece na pasta da etapa

Pastas (na raiz): MESH/<caso>/ (baseline e malhas deformadas), SIMULATION/<caso>/ (designs), POSPROC/<caso>/,
SANDBOX/<caso>/ (check, teste de gradiente, smoke).

Cada execucao vira <pasta da etapa>/job.yaml no formato do cluster (mesmas chaves e ordem do modelo) e
job_state.json (submetido/concluido/falhou). Concluido = saidas esperadas presentes + 'Exit Success' no log.
Falha = 'Error Exit'/MPI abort/sinal no log, ou walltime estourado depois que o log apareceu. O Python reiniciado
retoma a espera de um job ja submetido, em vez de submeter de novo.
"""
import glob
import hashlib
import json
import os
import re
import subprocess
import time

import yaml

from . import su2

STAGE_DEFAULTS = {"ncpus": 1, "walltime": "1h"}

# modelo do cluster (formato do usuario, seguido a risca: chaves, ordem e espacos)
JOB_TEMPLATE = '''application_type: "installed"
applicationid : "su2"
execution_mode: "mpi"
job_name : "{job_name}"
walltime : {walltime}
ncpus : {ncpus}
version : "{version}"
workdir : "{workdir}"
arguments: "{arguments}"
application: "{application}"
place: "{place}"
'''

KEYS = ("runner", "root_windows", "root_unix", "version", "place", "ncpus", "walltime", "submit_cmd", "poll_seconds",
        "log_glob", "job_template")
# volume negativo nao entra aqui: o SU2_DEF termina com Exit Success e o pipeline le o log (su2.check_deform)
FAIL = re.compile(r"Error Exit|MPI_ABORT|Segmentation fault|exited on signal|Bus error|\bKilled\b")
FOLDERS = ("MESH", "SIMULATION", "POSPROC", "SANDBOX")


def _norm(p):
    """Caminho com '/' e sem '/' final (comparacao de prefixo independente do SO)."""
    return str(p).replace("\\", "/").rstrip("/")


def parse_walltime(w):
    """'1d', '12h', '30m', '45s', 'HH:MM:SS' ou numero (s) -> segundos."""
    s = str(w).strip()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([dhms]?)", s)
    if m:
        return float(m.group(1)) * {"d": 86400, "h": 3600, "m": 60, "s": 1, "": 1}[m.group(2)]
    p = s.split(":")
    if len(p) == 3 and all(x.isdigit() for x in p):
        return int(p[0]) * 3600 + int(p[1]) * 60 + int(p[2])
    raise SystemExit(f"cluster.yaml: walltime '{w}' invalido (ex.: 1d, 12h, 30m, 01:30:00)")


class Cluster:
    """Configuracao de cluster.yaml + traducao de caminhos Windows (Python) <-> Unix (servidor)."""

    def __init__(self, path=None):
        y = {}
        if path and os.path.exists(path):
            y = yaml.safe_load(open(path)) or {}
            bad = set(y) - set(KEYS)
            if bad:
                raise SystemExit(f"{path}: chave(s) desconhecida(s) {sorted(bad)}; validas: {list(KEYS)}")
        self.queue = str(y.get("runner", "local")) == "queue"
        if str(y.get("runner", "local")) not in ("local", "queue"):
            raise SystemExit(f"{path}: runner deve ser local ou queue")
        self.root_win = _norm(y["root_windows"]) if y.get("root_windows") else None
        self.root_unix = _norm(y["root_unix"]) if y.get("root_unix") else None
        if self.queue and not (self.root_win and self.root_unix):
            raise SystemExit(f"{path}: runner: queue exige root_windows e root_unix")
        self.version = str(y.get("version", ""))
        self.place = str(y.get("place", "free"))
        self.ncpus = y.get("ncpus", 1)
        self.walltime = y.get("walltime", "1h")
        self.submit_cmd = str(y.get("submit_cmd") or "")
        self.poll = float(y.get("poll_seconds", 120))
        self.log_glob = list(y.get("log_glob", ["*.log", "*.out", "*.o[0-9]*"]))
        self.template = JOB_TEMPLATE
        if y.get("job_template"):
            tp = y["job_template"]
            tp = tp if os.path.isabs(tp) else os.path.join(os.path.dirname(path), tp)
            self.template = open(tp).read()
        if self.queue:
            for st in ("deform", "primal", "adjoint", "dot"):
                parse_walltime(self.stage("walltime", st))

    def stage(self, key, stage):
        v = getattr(self, key)
        if isinstance(v, dict):
            return v.get(stage, STAGE_DEFAULTS[key])
        return v

    # ---------------- caminhos ----------------------------------------------------------------------------------
    def to_unix(self, path):
        """Caminho local (Windows) -> servidor. Fora do modo fila: inalterado. Relativo: inalterado."""
        if not self.queue:
            return path
        p = _norm(path)
        root = self.root_win
        if p.lower() == root.lower() or p.lower().startswith(root.lower() + "/"):
            return self.root_unix + p[len(root):]
        if os.path.isabs(path) or re.match(r"^[A-Za-z]:[\\/]", str(path)) or str(path).startswith("\\\\"):
            raise SystemExit(f"{path} esta fora de root_windows ({self.root_win}): o servidor nao o enxerga")
        return path

    def in_root(self, *parts):
        """Caminho local de <raiz>/<parts...>."""
        return os.path.join(self.root_win, *parts)


# --------------------------------------------------------------------------------------------------------------
# executores
# --------------------------------------------------------------------------------------------------------------
class LocalRunner:
    """mpirun na maquina local (comportamento original)."""

    def run(self, exe, cfg, cwd, nproc, expect, stage="", ncpus=None):
        su2.run(exe, cfg, cwd, ncpus or nproc, expect)
        return os.path.join(cwd, exe + ".log")


class QueueRunner:
    """Job .yaml por etapa, submissao pelo usuario (ou submit_cmd) e espera pelas saidas."""

    def __init__(self, cluster, case_name, sleep=time.sleep, clock=time.time, echo=print):
        self.k, self.case = cluster, case_name
        self.sleep, self.clock, self.echo = sleep, clock, echo

    def job_name(self, cwd):
        parts = _norm(cwd).split("/")[-2:]
        return re.sub(r"[^A-Za-z0-9_.-]", "_", "_".join([self.case] + parts))

    def render(self, exe, cfg, cwd, stage, ncpus=None):
        return self.k.template.format(job_name=self.job_name(cwd), walltime=self.k.stage("walltime", stage),
                                      ncpus=ncpus or self.k.stage("ncpus", stage), version=self.k.version,
                                      workdir=self.k.to_unix(cwd), arguments=os.path.basename(cfg),
                                      application=exe, place=self.k.place)

    def logs(self, cwd):
        out = []
        for g in self.k.log_glob:
            out += [p for p in glob.glob(os.path.join(cwd, g)) if os.path.isfile(p)]
        return sorted(set(out))

    @staticmethod
    def _read(p):
        try:
            with open(p, errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def status(self, cwd, expect, started, walltime):
        """('queued'|'running'|'done'|'failed', log, motivo)."""
        logs = self.logs(cwd)
        txt = {p: self._read(p) for p in logs}
        for p, t in txt.items():
            m = FAIL.search(t)
            if m:
                return "failed", p, m.group(0)
        ok = [p for p, t in txt.items() if "Exit Success" in t]
        missing = [e for e in expect if not os.path.exists(os.path.join(cwd, e))]
        if ok and not missing:
            return "done", ok[0], ""
        if ok and missing:
            return "failed", ok[0], f"Exit Success mas faltam {missing}"
        if logs:
            if started is not None and self.clock() - started > 1.1 * walltime:
                return "failed", logs[0], "walltime estourado (log parou sem Exit Success)"
            return "running", logs[0], ""
        return "queued", None, ""

    def run(self, exe, cfg, cwd, nproc, expect, stage="", ncpus=None):
        state_p = os.path.join(cwd, "job_state.json")
        h = hashlib.sha1(open(cfg, "rb").read()).hexdigest()[:12]
        wall = parse_walltime(self.k.stage("walltime", stage))
        st = None
        if os.path.exists(state_p):
            try:
                st = json.load(open(state_p))
            except (OSError, ValueError):
                st = None
        if st and st.get("cfg") == h and st.get("status") == "done" and \
                all(os.path.exists(os.path.join(cwd, e)) for e in expect):
            return st.get("log")                       # ja rodou com esta mesma configuracao
        if not (st and st.get("cfg") == h and st.get("status") in ("submitted", "running")):
            st = self._submit(exe, cfg, cwd, stage, expect, h, state_p, ncpus)
        else:
            self.echo(f"  retomando a espera de {st['job']} (submetido antes)")
        last = st["status"]
        while True:
            try:
                s, log, why = self.status(cwd, expect, st.get("started"), wall)
            except OSError as e:          # rede caiu: tenta de novo no proximo ciclo
                self.echo(f"  aviso: falha ao ler {cwd} ({e}); tentando de novo")
                self.sleep(self.k.poll)
                continue
            if s == "running" and st.get("started") is None:
                st["started"] = self.clock()
            if s != last:
                self.echo(f"  {st['job']}: {s}" + (f" ({why})" if why else ""))
                last = s
            if s in ("done", "failed"):
                st.update(status=s, log=log, reason=why, finished=self.clock())
                self._save(state_p, st)
                if s == "failed":
                    raise su2.SolverFailure(f"{exe} falhou ({why}); ver {log} em {cwd}")
                return log
            st["status"] = s if s != "queued" else st["status"]
            self._save(state_p, st)
            self.sleep(self.k.poll)

    def _submit(self, exe, cfg, cwd, stage, expect, h, state_p, ncpus=None):
        for e in expect:                          # saidas e logs velhos confundiriam a deteccao de fim
            p = os.path.join(cwd, e)
            if os.path.exists(p):
                os.remove(p)
        for p in self.logs(cwd):
            os.remove(p)
        job = os.path.join(cwd, "job.yaml")
        with open(job, "w", newline="\n") as f:
            f.write(self.render(exe, cfg, cwd, stage, ncpus))
        st = {"status": "submitted", "job": self.job_name(cwd), "cfg": h, "submitted": self.clock(), "started": None}
        self._save(state_p, st)
        ju = self.k.to_unix(job)
        if self.k.submit_cmd:
            cmd = self.k.submit_cmd.format(job=ju, job_local=job, job_name=st["job"], workdir=self.k.to_unix(cwd))
            for i in range(3):
                r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
                if r.returncode == 0:
                    self.echo(f"  submetido {st['job']}: {r.stdout.strip()[:200]}")
                    break
                self.echo(f"  aviso: submit_cmd rc={r.returncode}: {(r.stderr or r.stdout).strip()[:300]}")
                self.sleep(min(60, 10 * (i + 1)))
            else:
                raise SystemExit(f"submit_cmd falhou 3 vezes para {ju}")
        else:
            self.echo(f"SUBMETA: {ju}")
        return st

    @staticmethod
    def _save(p, st):
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(st, f)
        os.replace(tmp, p)


def make_runner(cluster, case_name):
    return QueueRunner(cluster, case_name) if cluster.queue else LocalRunner()


def job_table(root):
    """Estados de todos os job_state.json sob root: [(pasta, status, job, horas desde a submissao, motivo)]."""
    out = []
    for p in sorted(glob.glob(os.path.join(root, "**", "job_state.json"), recursive=True)):
        try:
            st = json.load(open(p))
        except (OSError, ValueError):
            continue
        age = (time.time() - st.get("submitted", time.time())) / 3600
        out.append((os.path.dirname(p), st.get("status"), st.get("job"), age, st.get("reason", "")))
    return out
