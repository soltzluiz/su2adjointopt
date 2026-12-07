# su2opt — otimização de forma FFD + adjunto discreto do SU2

Uma chamada de executável do SU2 por etapa: caixa FFD → deformação → primal → adjunto → projeção nos DVs.
Restrições geométricas em Python (com derivadas exatas por modo reverso). Restrições aerodinâmicas, como o descolamento, por adjunto.

## Requisitos
- SU2 v8.6 compilado com AD e MPI: `./meson.py build -Denable-autodiff=true -Dwith-mpi=enabled` (gera `SU2_DEF`, `SU2_CFD`, `SU2_CFD_AD`, `SU2_DOT_AD`).
- `env.sh`: ajuste `SU2_RUN` para a pasta `bin` da sua instalação.
- Python 3 com numpy, scipy, pyyaml, matplotlib (só o `cp` usa) e pytest.

```bash
source env.sh                                    # SU2 no PATH + correção do OpenMPI do container
python run.py cases/<caso> setup                 # 1x: cria a caixa FFD na malha
python run.py cases/<caso> check                 # pré-voo (obrigatório num caso novo)
python run.py cases/<caso> grad 2 1e-3           # adjunto x diferenças finitas (obrigatório num caso novo)
python run.py cases/<caso> grad 2 1e-3 BUFFET    #   ...o mesmo para uma restrição aerodinâmica
python run.py cases/<caso> eval                  # baseline: objetivo, gradiente, funcionais
python run.py cases/<caso> opt 10                # SLSQP; interrompido, retoma pelo cache
python run.py cases/<caso> cp                    # Cp em seções: baseline x melhor design (work/post/)
python run.py cases/<caso> clean                 # apaga work/
pytest -q tests                                  # testes da parte Python (sem SU2)
```

## Estrutura de um caso: o que editar para…

```
cases/<caso>/
  design.yaml         malha, caixa FFD, variáveis de projeto
  solver.cfg          cfg do SU2 (física, numérica, objetivo)
  solver_<etapa>.cfg  opcional: chaves que mudam só numa etapa (deform, primal, adjoint, dot, setup)
  constraints.yaml    restrições
  optimizer.yaml      otimizador e critérios de aceitação de um design
```

| Quero mudar… | Onde | Depois |
|---|---|---|
| física, numérica ou convergência do escoamento | `solver.cfg` (cfg normal do SU2) | `clean` |
| algo só no adjunto, por exemplo CFL ou multigrid | `solver_adjoint.cfg` (só as chaves que diferem) | `clean` |
| o objetivo (DRAG, LIFT, …) | `OBJECTIVE_FUNCTION` no `solver.cfg`, ou `optimizer.yaml` / `objective` (combinado, normalizado) | `clean` |
| nomes dos contornos da malha | `design.yaml` / `boundaries` (gera os `MARKER_*` do SU2) | `clean`, `setup` |
| C_L fixo ↔ alfa fixo, C_L alvo, alfa | `optimizer.yaml` / `condition` (`mode: fixed_cl` ou `fixed_alpha`) | `clean` |
| a malha ou a caixa FFD | `design.yaml` (`mesh`, `ffd`) | `clean`, `setup`, `check` |
| as variáveis de projeto (direções, camadas fixas, passo) | `design.yaml` (`dv`) | `clean` |
| criar, retirar ou ligar/desligar restrições | `constraints.yaml` (um item por restrição; `enabled: false`) | nada |
| sensibilidade do sensor de descolamento | `BUFFET_K` / `BUFFET_LAMBDA` no `solver.cfg` | `clean` |
| iterações, tolerância, penalidade de design que falha | `optimizer.yaml` | nada |
| quando uma rodada do SU2 é aceita | `optimizer.yaml` / `acceptance` | nada |

`clean` é necessário porque o cache (`work/dsn_<hash>/`) usa como chave só o vetor de DVs. O `work/stamp.json` guarda os `solver*.cfg`, a malha, a caixa, os DVs e a condição de voo que geraram o cache. Se algo disso mudou, o framework para e pede `clean`, ou que `work:` no `design.yaml` aponte para outra pasta (assim dá para manter, por exemplo, uma pasta para C_L fixo e outra para alfa fixo).

### Objetivo combinado (`optimizer.yaml` / `objective`)
```yaml
objective: {DRAG: 1.0, BUFFET: 1.0}     # J = sum peso_i F_i / |F_i(baseline)|
```
- Um adjunto só por design (`OBJECTIVE_FUNCTION=(DRAG×n, BUFFET×n)`, sufixo `_combo`). Os valores do baseline ficam em `work/objective_norm.json`.
- No máximo um termo de força (DRAG, LIFT, MOMENT_…): o SU2 só soma forças na 1ª ocorrência de um marcador repetido em `MARKER_MONITORING`.
- Só a alfa fixo (a C_L fixo o SU2 não corrige o BUFFET). BUFFET só com solver viscoso.
- Sem o bloco: vale `OBJECTIVE_FUNCTION` do `solver.cfg`, com J = coluna do history (como nos casos M6).

### Contornos (`design.yaml` / `boundaries`, opcional)
```yaml
boundaries:
  deform:   [CARENAGEM]          # superfície que o FFD move (DV_MARKER)
  walls:    [CARENAGEM, PERNA]   # todas as paredes: Euler -> MARKER_EULER, viscoso -> MARKER_HEATFLUX 0.0; monitoradas
  farfield: [FARFIELD]
  symmetry: []
```
Todo marcador da malha tem que estar em um grupo; nome errado → erro com a lista de marcadores da malha. Os casos M6 continuam com os marcadores no `solver.cfg`.

### Condição de voo (`optimizer.yaml` / `condition`)
- `mode: fixed_cl` (+ `target_cl`): o SU2 ajusta alfa para manter o C_L. O objetivo e as restrições aerodinâmicas são derivados a C_L constante.
- `mode: fixed_alpha` (+ `alpha`): alfa constante. Nesse modo o C_L fica livre, e minimizar CD tende a derrubar a sustentação. Por isso, ligue a restrição `aero` / `LIFT` / `min_rel: 1.0`, que já vem no `constraints.yaml` desligada.
- Sem o bloco `condition`, vale o que estiver no `solver.cfg`.

### Restrições disponíveis (`constraints.yaml`)

| `type` | O que é | Parâmetros | Custo |
|---|---|---|---|
| `thickness` | espessura local ≥ `min_frac` × baseline | `stations`, `xc`, `min_frac` | ~0 (Python) |
| `le_radius` | raio do bordo de ataque ≥ `min_frac` × baseline | `stations`, `min_frac`, `k_le` | ~0 |
| `volume` | volume interno ≥ `min_frac` × baseline | `min_frac` | ~0 |
| `buffet` | descolamento: sensor de Kenway–Martins do SU2 | `max` ou `max_rel` | +2 primais curtos, +1 adjunto, +1 DOT por design |
| `clearance` | ferragem interna: distância com sinal pele–pontos XYZ ≥ `clearance` | `points` (arquivos x y z), `clearance`, `rho` | ~0 (Python) |
| `aero` | qualquer funcional do SU2 (`functional: LIFT`, `MOMENT_Y`…) | `max`, `min`, `max_rel` ou `min_rel` | +1 adjunto, +1 DOT (+2 primais curtos com C_L fixo) |

- `stations` e `xc` são frações **paramétricas** da caixa: ≈ y/b e x/c numa caixa alinhada à asa.
- `max_rel: 1.0` significa "não piorar em relação ao baseline".
- `clearance`: uma restrição por ponto da ferragem que a pele consegue alcançar (pontos mais longe que o deslocamento máximo do FFD são descartados — exato, pela partição da unidade de Bernstein). Distância = mínimo suave (KS, `rho`) das distâncias exatas aos triângulos; gradiente exato. A restrição só vale **nos pontos**: amostre a ferragem com espaçamento fino ou use folga > 0. Todos os pontos têm que estar do mesmo lado da pele no baseline.
- O sensor `buffet` mede a fração da área de referência em que o atrito aponta contra o escoamento livre (Heaviside suave, `BUFFET_K`, `BUFFET_LAMBDA`). Só funciona com solver viscoso.
- **C_L fixo:** o SU2 só corrige para C_L constante o gradiente do CD e dos momentos. Para qualquer outro funcional F, o framework faz a correção:
  - calcula dF/dCL por diferença central em α (`optimizer.yaml` / `fixed_cl.dalpha`);
  - roda o adjunto de `F − (dF/dCL)·CL`.
  - O `grad` mostra o `Sens_AoA` desse adjunto, que deve ser ≈ 0.

## Carenagem de trem de pouso (`cases/carenagem_euler`, `cases/carenagem_rans`)
M0.2, alfa 0. Euler: objetivo DRAG; RANS: `objective {DRAG: 1, BUFFET: 1}` (arrasto + área descolada). Ambos com a restrição `clearance` da ferragem.

O que preencher (o framework lista o que falta enquanto houver `PREENCHER`):
1. a malha em `malha.su2` (ou troque `mesh` no `design.yaml`);
2. `design.yaml` / `boundaries`: nomes dos marcadores da malha;
3. `design.yaml` / `ffd/definition`: os 8 vértices da caixa (ordem explicada no arquivo);
4. `ferragem.xyz`: pontos da ferragem, x y z por linha, mesma unidade da malha;
5. RANS: `REYNOLDS_NUMBER` e `REYNOLDS_LENGTH` no `solver.cfg`.

Depois: `setup` → `check` → `grad` → `opt`.
- **Euler é só teste da cadeia.** Em escoamento invíscido subsônico o arrasto de pressão de um corpo fechado é ≈ 0 (d'Alembert). O CD do Euler é dissipação numérica.
- `dv.scale: auto` = 1% da menor aresta da caixa (independe de a malha estar em m ou mm). `bound: 2` → cada ponto de controle anda até 2% dessa aresta.
- Junção com perna/fuselagem: `fix: auto` fixa a camada da face da caixa que toca a superfície (C0). Para C1, fixe 2 camadas. Outra parede que atravesse a caixa não se move.
- RANS: esteira descolada atrás de corpo rombudo pode não ser estacionária; se o baseline não convergir, o adjunto não vale.
- O sensor BUFFET conta ~0.5 onde o atrito é perpendicular ao escoamento (laterais); `BUFFET_LAMBDA` ~0.1 e `BUFFET_K` maior o restringem a escoamento reverso.
- O `cp` (seções de asa) não se aplica; a superfície do SU2 sai em `work/dsn_*/direct/surface_flow.*`.

## Código (`su2opt/`, um papel por módulo)

| Módulo | Papel |
|---|---|
| `config.py` | lê os arquivos do caso, detecta paredes/simetria/objetivo/nomes de arquivo, recusa chave desconhecida |
| `su2.py` | cfg, execução, history, gradiente, critérios de convergência (`SolverFailure`) |
| `ffd.py` | malha `.su2`, FFD de Bernstein em Python (o mesmo deslocamento do SU2_DEF na superfície) |
| `pipeline.py` | etapas 1–5, funcionais extras, cache por design, rejeição de design que falha |
| `constraints/geometric.py` | espessura, raio do bordo de ataque, volume e modo reverso |
| `constraints/clearance.py` | ferragem interna: distância com sinal pele–pontos, KS, poda exata |
| `constraints/aero.py` | limites em funcionais do SU2 |
| `constraints/__init__.py` | lê `constraints.yaml` → g(dv) ≥ 0 e Jacobiana |
| `optimizer.py` | SLSQP (x = dv/scale, J/J0) |
| `checks.py` | pré-voo e teste de gradiente (frente/trás/central) |
| `post.py` | Cp em seções |
| `run.py` | linha de comando |
| `tools/migrate_case.py` | converte um caso do formato antigo (`case.yaml` + `base.cfg`) |

## Etapas por design (`work/dsn_<hash>/`)

| Etapa | Executável | Saída |
|---|---|---|
| 1 (uma vez) | `SU2_DEF` FFD_SETTING | `work/setup/mesh_ffd.su2` |
| 2 | `SU2_DEF` (dv total, sempre a partir do baseline) | `deform/mesh_def.su2`; volume negativo → design rejeitado |
| 3 | `SU2_CFD` | `direct/`; não convergiu → design rejeitado |
| 4 | `SU2_CFD_AD` | `adjoint/` |
| 5 | `SU2_DOT_AD` | `dot/of_grad.dat` |
| + por funcional | `SU2_CFD` ×2 (α ± dα), `SU2_CFD_AD`, `SU2_DOT_AD` | `direct_<f>_a{p,m}/`, `adjoint_<f>/`, `dot_<f>/` |

Um design rejeitado recebe J = J0·(1 + `fail_penalty`), e o SLSQP recua o passo. Erros de programa continuam abortando.
`work/opt_hist.csv` tem uma linha por design.

## Premissas (verificadas pelo `check`)
- 1 caixa FFD, 1 nível, BEZIER; **i = corda, j = envergadura, k = espessura**.
- Toda a superfície das paredes fica dentro da caixa. Camadas cuja face toca a superfície ficam fixas (`fix: auto`).
- O framework impõe `FFD_CONTINUITY=NO_DERIVATIVE` e `SENS_REMOVE_SHARP=NO` (motivos em `pipeline.FORCED`).

## Casos
- `cases/oneram6_euler`: Euler, malha tetra de 108k nós, 176 DVs. Validado: gradiente 0.4% vs DF; −23.7% de CD.
- `cases/oneram6_rans`: RANS SA (JST), malha hexa de 46k nós, 80 DVs, C_L fixo. Validado: gradiente do CD 0.03% vs DF; do sensor de descolamento 0.3–0.4%; −12.2% de CD (sem restrição de descolamento), −3.1% em 2 iterações com ela.
- `cases/oneram6_rans_alpha`: o mesmo problema a alfa fixo (3.1518°) com restrição de C_L ≥ baseline. Validado: gradiente do C_L 0.4%, do CD 0.4% (lado suave).

O CD da malha RANS grossa tem um degrau de ~3.5e-5 (cerca de 0.2%) em torno de dv = 0. Por isso o `grad` mostra frente e trás separados: o adjunto bate com o lado suave.
