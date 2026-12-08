"""Modo fila (cluster.py): traducao de caminhos, job.yaml no formato do cluster, deteccao de fim/falha, retomada."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from su2opt import su2
from su2opt.cluster import JOB_TEMPLATE, Cluster, QueueRunner, parse_walltime

MODEL = '''application_type: "installed"
applicationid : "su2"
execution_mode: "mpi"
job_name : "ID_0001"
walltime : 1d
ncpus : 80
version : "8.3.0"
workdir : ""
arguments: "file.cfg"
application: "SU2_CFD"
place: "free"
'''


def cl(tmp_path, **kw):
    y = {"runner": "queue", "root_windows": "Z:\\PROJ", "root_unix": "/dados/proj", "version": "8.3.0",
         "ncpus": 80, "walltime": {"deform": "2h", "primal": "1d", "adjoint": "1d", "dot": "4h"}, "poll_seconds": 1}
    y.update(kw)
    p = tmp_path / "cluster.yaml"
    import yaml
    p.write_text(yaml.safe_dump(y))
    return Cluster(str(p))


def test_paths_windows_to_unix(tmp_path):
    k = cl(tmp_path)
    assert k.to_unix("Z:\\PROJ\\SIMULATION\\tdp\\dsn_1\\direct") == "/dados/proj/SIMULATION/tdp/dsn_1/direct"
    assert k.to_unix("z:/proj/MESH/tdp/base.su2") == "/dados/proj/MESH/tdp/base.su2"   # Windows nao diferencia
    assert k.to_unix("../direct/restart_flow.dat") == "../direct/restart_flow.dat"       # relativo: inalterado
    with pytest.raises(SystemExit, match="fora de root_windows"):
        k.to_unix("C:\\Users\\x\\malha.su2")


def test_job_yaml_follows_model(tmp_path):
    """Mesmas chaves, ordem e espacos do modelo do cluster; so os valores mudam."""
    k = cl(tmp_path)
    r = QueueRunner(k, "tdp")
    txt = r.render("SU2_CFD", "Z:/PROJ/SIMULATION/tdp/dsn_ab/direct/primal.cfg", "Z:/PROJ/SIMULATION/tdp/dsn_ab/direct",
                   "primal")
    key = lambda t: [ln.split(":")[0] for ln in t.splitlines()]
    assert key(txt) == key(MODEL) and key(JOB_TEMPLATE) == key(MODEL)
    assert 'workdir : "/dados/proj/SIMULATION/tdp/dsn_ab/direct"' in txt
    assert 'job_name : "tdp_dsn_ab_direct"' in txt and "walltime : 1d" in txt and "ncpus : 80" in txt
    assert 'arguments: "primal.cfg"' in txt and 'application: "SU2_CFD"' in txt and 'version : "8.3.0"' in txt


def test_walltime():
    assert parse_walltime("1d") == 86400 and parse_walltime("2h") == 7200 and parse_walltime("01:30:00") == 5400
    with pytest.raises(SystemExit):
        parse_walltime("um dia")


class Fake:
    """Relogio e 'sistema de filas' falsos: a cada sleep, executa a proxima acao (escreve log/saidas)."""

    def __init__(self, actions):
        self.t, self.actions, self.msgs = 0.0, list(actions), []

    def sleep(self, s):
        self.t += s
        if self.actions:
            self.actions.pop(0)()

    def clock(self):
        return self.t

    def echo(self, m):
        self.msgs.append(m)


def runner(tmp_path, fake, **kw):
    k = cl(tmp_path, root_windows=str(tmp_path), **kw)
    return QueueRunner(k, "c", sleep=fake.sleep, clock=fake.clock, echo=fake.echo)


def write(p, txt):
    with open(p, "w") as f:
        f.write(txt)


def test_queue_done_failed_and_resume(tmp_path):
    d = tmp_path / "SIMULATION" / "c" / "dsn_1" / "direct"
    d.mkdir(parents=True)
    cfg = d / "primal.cfg"
    cfg.write_text("SOLVER= RANS\n")
    out = d / "restart_flow.dat"
    # fila -> comeca (log aparece) -> termina com Exit Success e a saida
    fake = Fake([lambda: None, lambda: write(d / "c.out", "iter 1\n"),
                 lambda: (write(out, "x"), write(d / "c.out", "iter 1\nExit Success (SU2_CFD)\n"))])
    r = runner(tmp_path, fake)
    log = r.run("SU2_CFD", str(cfg), str(d), 4, ["restart_flow.dat"], "primal")
    assert log.endswith("c.out") and (d / "job.yaml").exists()
    st = json.load(open(d / "job_state.json"))
    assert st["status"] == "done" and any(m.startswith("SUBMETA: /dados/proj/SIMULATION") for m in fake.msgs)
    # mesma configuracao e saidas presentes: nao submete de novo
    fake2 = Fake([])
    assert runner(tmp_path, fake2).run("SU2_CFD", str(cfg), str(d), 4, ["restart_flow.dat"], "primal") == log
    assert not any("SUBMETA" in m for m in fake2.msgs)
    # cfg mudou -> resubmete, apaga saida/log velhos; erro do SU2 -> SolverFailure
    cfg.write_text("SOLVER= RANS\nCFL_NUMBER= 5\n")
    fake3 = Fake([lambda: write(d / "c.out", "Error in \"x\"\n------ Error Exit ------\n")])
    with pytest.raises(su2.SolverFailure, match="Error Exit"):
        runner(tmp_path, fake3).run("SU2_CFD", str(cfg), str(d), 4, ["restart_flow.dat"], "primal")
    assert not out.exists() and json.load(open(d / "job_state.json"))["status"] == "failed"


def test_queue_resume_waiting_job(tmp_path):
    """Python reiniciado com job ja submetido: volta a esperar, sem submeter de novo."""
    d = tmp_path / "SIMULATION" / "c" / "dsn_2" / "adjoint"
    d.mkdir(parents=True)
    cfg = d / "adjoint.cfg"
    cfg.write_text("A= 1\n")
    fake = Fake([lambda: None])
    r = runner(tmp_path, fake)
    with pytest.raises(IndexError):           # interrompe a espera (simula o Python caindo)
        fake.actions = [lambda: None, lambda: (_ for _ in ()).throw(IndexError())]
        r.run("SU2_CFD_AD", str(cfg), str(d), 4, ["restart_adj_cd.dat"], "adjoint")
    assert json.load(open(d / "job_state.json"))["status"] == "submitted"
    fake2 = Fake([lambda: (write(d / "restart_adj_cd.dat", "x"), write(d / "j.log", "Exit Success\n"))])
    runner(tmp_path, fake2).run("SU2_CFD_AD", str(cfg), str(d), 4, ["restart_adj_cd.dat"], "adjoint")
    assert not any("SUBMETA" in m for m in fake2.msgs) and any("retomando" in m for m in fake2.msgs)


def test_queue_walltime_and_missing_output(tmp_path):
    d = tmp_path / "SIMULATION" / "c" / "dsn_3" / "dot"
    d.mkdir(parents=True)
    cfg = d / "dot.cfg"
    cfg.write_text("A= 1\n")
    fake = Fake([lambda: write(d / "x.out", "rodando\n")] + [lambda: None] * 100)
    with pytest.raises(su2.SolverFailure, match="walltime"):
        runner(tmp_path, fake, walltime="1m").run("SU2_DOT_AD", str(cfg), str(d), 4, ["surface_sens.csv"], "dot")
    cfg.write_text("A= 2\n")
    fake = Fake([lambda: write(d / "x.out", "Exit Success\n")])
    with pytest.raises(su2.SolverFailure, match="faltam"):
        runner(tmp_path, fake).run("SU2_DOT_AD", str(cfg), str(d), 4, ["surface_sens.csv"], "dot")


def test_submit_cmd(tmp_path):
    d = tmp_path / "SIMULATION" / "c" / "dsn_4" / "direct"
    d.mkdir(parents=True)
    cfg = d / "primal.cfg"
    cfg.write_text("A= 1\n")
    rec = tmp_path / "submetidos.txt"
    fake = Fake([lambda: (write(d / "o.out", "Exit Success\n"), write(d / "r.dat", "x"))])
    r = runner(tmp_path, fake, submit_cmd=f'echo {{job}} >> "{rec}"')
    r.run("SU2_CFD", str(cfg), str(d), 4, ["r.dat"], "primal")
    assert rec.read_text().strip() == "/dados/proj/SIMULATION/c/dsn_4/direct/job.yaml"


def test_cfg_unix_newlines(tmp_path):
    base = tmp_path / "b.cfg"
    base.write_text("A= 1\n")
    su2.write_cfg(str(base), {"B": "2"}, str(tmp_path / "o.cfg"))
    assert b"\r" not in (tmp_path / "o.cfg").read_bytes()
