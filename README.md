# su2opt — otimização de forma FFD + adjunto discreto do SU2

Otimização aerodinâmica de forma com o SU2: deformação por caixa FFD (Bernstein), gradiente pelo adjunto discreto, SLSQP.
Cada etapa é uma chamada de executável do SU2: caixa FFD → deformação → primal → adjunto → projeção nos DVs.
Restrições geométricas são calculadas em Python, com derivadas exatas; as aerodinâmicas (ex.: descolamento), por adjunto.
O framework não conhece o caso: tudo o que é específico fica numa pasta `cases/<caso>/`.

## 1. Instalação (uma vez por máquina)
> No modo fila (Python no PC Windows e SU2 no cluster), o PC não precisa de SU2 nem de MPI: siga só o item 3 e depois o roteiro "Migração para o cluster". O `env` serve apenas para o modo local.

1. **SU2 v8.6 com AD e MPI**:
   ```bash
   ./meson.py build -Denable-autodiff=true -Dwith-mpi=enabled --prefix=$HOME/su2
   ./ninja -C build install
   ```
   Isso gera `SU2_DEF`, `SU2_CFD`, `SU2_CFD_AD` e `SU2_DOT_AD`.
2. **Onde estão os executáveis**: `export SU2_RUN=$HOME/su2/bin` no `~/.bashrc`, ou ponha essa pasta no `PATH`. O framework procura em `SU2_RUN` e, se ela não existir, no `PATH`.
3. **Python 3**: `pip install numpy scipy pyyaml matplotlib pytest`. O matplotlib só é usado pelo `cp`.
4. **Diagnóstico**: `python run.py env` encontra os executáveis, identifica o MPI e roda um Euler 2D mínimo com 1 e 2 processos. Tem que terminar em `ok`.
5. **MPI**:
   - Padrão: `mpirun -np N`. No Open MPI o framework acrescenta `--oversubscribe`, e `--allow-run-as-root` só quando roda como root.
   - Para outro lançador, use `export SU2_MPIRUN="mpiexec -n"` ou `"srun -n"`. O número de processos vai logo depois.
   - Número de processos: `nproc` no `design.yaml` ou `SU2_NP` no ambiente.
6. `pytest -q tests` testa a parte Python, sem o SU2.

## 2. Passo a passo de um caso novo
1. **Copie o modelo mais próximo** para `cases/<meu_caso>/`:
   - `carenagem_rans` ou `carenagem_euler`: corpo genérico, alfa fixo, contornos no `design.yaml`;
   - `oneram6_rans`: asa a C_L fixo;
   - `oneram6_rans_alpha`: asa a alfa fixo.
2. **Preencha os 4 arquivos** (seção 3). Os modelos marcam com `PREENCHER` o que depende da sua geometria, e o framework lista o que falta.
   - `design.yaml`: malha, contornos, caixa FFD (8 vértices), variáveis de projeto.
   - `solver.cfg`: física e numérica (é um cfg normal do SU2). `solver_adjoint.cfg` é opcional e traz só o que muda no adjunto.
   - `constraints.yaml`: restrições, uma por item.
   - `optimizer.yaml`: objetivo, condição de voo (C_L fixo ou alfa fixo), iterações, critérios de aceitação.
3. `python run.py cases/<caso> setup`: cria a caixa FFD na malha (SU2_DEF). Rode uma vez, e de novo se mudar a malha ou a caixa.
4. `python run.py cases/<caso> check`: pré-voo. Confere:
   - marcadores e superfície dentro da caixa;
   - camadas fixas e número de DVs;
   - montagem das restrições (ex.: quantos pontos da ferragem a pele alcança);
   - FFD em Python = SU2_DEF.
5. `python run.py cases/<caso> eval`: baseline (primal, adjunto, gradiente). O primal tem que convergir; o resíduo está em `work/dsn_*/direct/history.csv`.
6. `python run.py cases/<caso> grad 2 1e-3`: adjunto x diferenças finitas nos 2 DVs de maior gradiente.
   - O adjunto deve bater com pelo menos um lado (frente ou trás) com erro < ~1%.
   - Se os lados discordam, o `grad` avisa: há degrau no solver (seção 7).
   - Para uma restrição aerodinâmica: `grad 2 1e-3 BUFFET`.
7. `python run.py cases/<caso> opt 10`: SLSQP com até 10 iterações.
   - Se for interrompido, rode de novo: retoma pelo cache.
   - Cada design fica em `work/dsn_<hash>/`, com uma linha por design em `work/opt_hist.csv`. O resumo final mostra a variação do objetivo e as restrições ativas.
8. Mudou `solver*.cfg`, malha, caixa, DVs, condição ou objetivo? Rode `clean`, ou aponte `work:` para outra pasta. O `work/stamp.json` impede misturar resultados de configurações diferentes.

```bash
python run.py env                                # diagnóstico da instalação
python run.py cases/<caso> setup                 # 1x: cria a caixa FFD na malha
python run.py cases/<caso> check                 # pré-voo
python run.py cases/<caso> eval                  # baseline: objetivo, gradiente, funcionais
python run.py cases/<caso> grad 2 1e-3 [FUNC]    # adjunto x diferenças finitas
python run.py cases/<caso> opt 10                # SLSQP; interrompido, retoma pelo cache
python run.py cases/<caso> cp                    # (asas) Cp em seções: baseline x melhor design
python run.py cases/<caso> yplus                 # y+ por parede no baseline
python run.py cases/<caso> smoke                 # 4 jobs mínimos: o SU2 (do cluster) tem o que o framework usa?
python run.py cases/<caso> jobs                  # modo fila: estado dos jobs
python run.py cases/<caso> clean                 # apaga work/ (no modo fila, as malhas em MESH/ ficam)
```

## Cluster com fila (`cluster.yaml`, Python no PC)
O Python roda no seu PC e lê e escreve na pasta de rede. Cada execução do SU2 vira um `job.yaml` na pasta da etapa, no formato do cluster. Você submete o job (pelo PuTTY, ou automático com `submit_cmd`), e o Python espera o resultado e segue.

**Pastas na raiz da rede:**
```
MESH/<caso>/<baseline>.su2               voce coloca (design.yaml: mesh: MESH/<caso>/<baseline>.su2)
MESH/<caso>/<baseline>_<design>.su2      malha deformada de cada design (gravada direto pelo SU2_DEF)
MESH/<caso>/<baseline>_<design>.dv       vetor de DVs do design
MESH/<caso>/<baseline>_designs.csv       indice: design, J, CD, CL, dv_max, status, malha
SIMULATION/<caso>/dsn_<design>/{deform,direct,adjoint,dot}/   cfg, job.yaml, job_state.json, saidas
SIMULATION/<caso>/opt_hist.csv, stamp.json, objective_norm.json
POSPROC/<caso>/                          x_opt.dat, opt_hist.csv, cp
SANDBOX/<caso>/                          check_ffd, fd (teste de gradiente), smoke
```

**`cluster.yaml`** na pasta do caso (modelo em `cases/tdp_rans/cluster.yaml`):
- `runner: queue`;
- `root_windows`: a raiz como o PC vê, ex.: `Z:/PROJ`;
- `root_unix`: a raiz como o servidor vê, ex.: `/dados/proj`;
- `version`, `place`, `ncpus` (um número ou um por etapa), `walltime` (por etapa);
- `submit_cmd`, `poll_seconds` e `log_glob`.

**Caminhos:**
- O Python usa a raiz Windows. Todo caminho absoluto em `.cfg` e `job.yaml` (`MESH_FILENAME`, `MESH_OUT_FILENAME`, `workdir`…) é convertido para a raiz Unix, com `/`.
- A solução do primal (no adjunto) e a do adjunto (no dot) são lidas por caminho relativo (`../direct/restart_flow`), sem symlink. Funciona numa pasta de rede vista pelo Windows.
- Arquivos são gravados com fim de linha Unix.

**`job.yaml`:** mesmas chaves, ordem e espaços do modelo do cluster. Só os valores mudam: `job_name` = `<caso>_<pasta>_<etapa>`, `walltime`, `ncpus`, `version`, `workdir`, `arguments` (o cfg da etapa), `application` (SU2_DEF, SU2_CFD, SU2_CFD_AD ou SU2_DOT_AD) e `place`. Outro formato: `job_template:` aponta para um arquivo com os mesmos campos `{job_name}`, `{workdir}`… entre chaves.

**Como o Python espera cada etapa:**
- **Submissão:**
  - `submit_cmd` vazio: imprime `SUBMETA: <job.yaml no servidor>` e espera você submeter;
  - preenchido (ex.: `plink -batch -load SERVIDOR "comando {job}"`): submete sozinho.
- **Checagem:** a cada `poll_seconds`, olha a pasta da etapa.
  - **Concluído:** saídas esperadas presentes e `Exit Success` no log (`log_glob`: o arquivo onde o sistema de filas grava a saída do SU2).
  - **Falha:** `Error Exit`, MPI abort ou sinal no log; ou o log parou de crescer além do walltime (+10%); ou `Exit Success` sem as saídas esperadas.
  - Uma falha rejeita o design, como antes.
- **`job_state.json`** guarda o estado de cada etapa:
  - se o Python (ou o PC) cair, rodar o mesmo comando de novo retoma a espera dos jobs já submetidos, sem submeter outra vez;
  - etapa já concluída com o mesmo cfg não é refeita.
- **Rede:** falha ao ler a pasta não aborta: tenta de novo no ciclo seguinte.

**Rede e arquivos grandes:**
- A malha baseline é lida uma vez; a superfície fica em cache local, em `cases/<caso>/.cache/`.
- O `check` compara pela superfície que o SU2_DEF grava (`surface_deformed.csv`), sem ler a malha de volume.
- O SU2_DEF só grava a superfície, sem `.vtu` de volume, a menos que `solver_deform.cfg` defina `OUTPUT_FILES`.

**Primeiro uso:**
1. Preencha o `cluster.yaml`.
2. Rode `smoke`, que submete 4 jobs pequenos (2 processos) em `SANDBOX/<caso>/smoke` e confere, na versão do cluster:
   - restart não compacto com campos PRIMITIVE;
   - adjunto lendo o primal por caminho relativo;
   - SU2_DOT_AD com `SURFACE_FILE` gravando `surface_sens.csv`;
   - SU2_DEF com `SURFACE_FILE` pondo os nós onde o arquivo manda.
3. Siga com `setup`, `check`, `eval`, `grad` e `opt`, como no passo a passo.

**Tempo de fila:** cada design são 4 jobs em sequência (deform, primal, adjunto, dot) mais os funcionais extras. A espera na fila entra 4 vezes por design.

### Migração para o cluster (roteiro, em ordem)
O monitor da fila é o próprio `run.py`. Enquanto `eval`, `grad` ou `opt` rodam, ele:
- submete cada etapa via `submit_cmd` (plink);
- olha a pasta da etapa a cada `poll_seconds`;
- segue para a etapa seguinte quando a atual termina.

Não existe processo separado para manter rodando. Para acompanhar de outra janela, use `python run.py <caso> jobs`.

**1. PC Windows (uma vez)**
- Instale o Python 3 e rode `pip install numpy scipy pyyaml matplotlib pytest`.
- Clone este repositório no disco local, **não** na rede. O cache da superfície (`cases/<caso>/.cache/`) e os cfgs-modelo ficam no PC; só os dados vão para a rede.
- Mapeie a pasta topo da rede, por exemplo como `Z:`, e crie nela `MESH`, `SIMULATION`, `POSPROC` e `SANDBOX`.
- Coloque a malha baseline em `MESH/<caso>/` e, no `design.yaml`, use `mesh: MESH/<caso>/<baseline>.su2`. O caminho é relativo à raiz.
- `pytest -q tests` tem que passar no PC: confere a parte Python sem o SU2.

**2. plink (uma vez)**

O plink é o PuTTY em linha de comando e vem junto no instalador do PuTTY.
1. No PuTTYgen, gere uma chave e salve a privada (`.ppk`). Ponha a pública no servidor, em `~/.ssh/authorized_keys`.
2. No PuTTY, crie uma sessão salva (exemplo de nome: `SRV`) com host e usuário, e a chave em Connection → SSH → Auth. Uma alternativa à chave na sessão é deixá-la carregada no Pageant.
3. Aceite a chave do host uma vez, sem `-batch`: `plink -load SRV "echo ok"`.
4. Teste: `plink -batch -load SRV "echo ok"` tem que imprimir `ok` sem perguntar nada. Se pedir senha ou confirmação, o `opt` vai travar ou falhar.
5. Teste o comando de submissão do cluster na mão, com um `job.yaml` qualquer:
   `plink -batch -load SRV "<SEU_COMANDO_DE_SUBMISSAO> /dados/proj/SANDBOX/teste/job.yaml"`.
   Se o comando exigir `module load` ou outra preparação do ambiente, encadeie com `&&` dentro das aspas.

**3. `cluster.yaml` (copie de `cases/tdp_rans/cluster.yaml` para a pasta do caso)**
```yaml
runner: queue
root_windows: "Z:/PROJ"                 # raiz como o PC vê (ou "//servidor/proj")
root_unix: "/dados/proj"                # a MESMA pasta como o servidor vê
version: "8.3.0"
place: "free"
ncpus: 80                               # ou por etapa: {deform: 40, primal: 80, adjoint: 80, dot: 40}
walltime: {deform: 2h, primal: 1d, adjoint: 1d, dot: 4h}
submit_cmd: 'plink -batch -load SRV "<SEU_COMANDO_DE_SUBMISSAO> {job}"'   # {job}: job.yaml em caminho Unix
poll_seconds: 120
log_glob: ["<arquivo de saída que a fila grava na pasta do job>"]        # ex.: "*.out", "*.o[0-9]*"
```
- **Aspas:** aspas simples por fora (YAML) e duplas no comando remoto (plink). `{job}`, `{job_name}` e `{workdir}` são trocados pelo Python. Os caminhos não têm espaços: evite espaços nos nomes das pastas e do caso.
- **`log_glob`:** é o arquivo que a fila grava com o stdout do SU2. É por ele que o Python sabe que a etapa terminou (`Exit Success`) ou falhou. Se estiver errado, a etapa fica `queued` para sempre.
- **Formato do job diferente do modelo:** use `job_template: meu_job.yaml`, com os campos `{job_name}`, `{walltime}`, `{ncpus}`, `{version}`, `{workdir}`, `{arguments}`, `{application}` e `{place}`.

**4. Validação, em ordem (cada passo só depois do anterior ok)**

| Comando | O que confere | Esperado |
|---|---|---|
| `smoke` | O SU2 do cluster tem o que o framework usa: SU2_CFD_AD, SU2_DOT_AD, `SURFACE_FILE`, restart não compacto, caminho relativo | `smoke ok` e 4 jobs `done` em `SANDBOX/<caso>/smoke`. Se falhar, a mensagem diz qual dos 4 itens. [Suposição] Na 8.3.0 pode faltar o build com AD. |
| `setup` | Cache da superfície (`param: python`) ou caixa FFD (`param: su2`) | sem erro |
| `check` | Pré-voo; um job SU2_DEF em `SANDBOX/<caso>/check_ffd` | `SU2_DEF x param.py: erro max ~1e-15` |
| `eval` | Baseline completo (4 jobs) | primal convergido; malha e `.dv` não aparecem para o baseline |
| `grad 2 1e-3` | Adjunto x diferenças finitas (vários jobs em `SANDBOX`) | erro < ~1% em um dos lados |
| `opt N` | Otimização | malhas `MESH/<caso>/<baseline>_<design>.su2` e linhas novas em `<baseline>_designs.csv` |

**5. Durante a otimização**
- **PC ligado:** o PC precisa ficar ligado e sem suspender (Energia → "nunca"), com a unidade de rede mapeada. Atualização do Windows reinicia o PC: pause-a.
- **Retomada:** se o PC ou o Python cair, rode o **mesmo comando** de novo. Ele retoma a espera dos jobs já submetidos (`job_state.json`) sem submeter outra vez, e não refaz o que já terminou.
- **Acompanhar:** `python run.py <caso> jobs` lista submetido/rodando/concluído/falhou, com as horas desde a submissão e o motivo.
- **Resubmeter uma etapa:** apague o `job_state.json` da pasta dela e rode o comando de novo.
- **Cancelar:** cancele o job no cluster **e** interrompa o Python (Ctrl+C). Ver limitação abaixo.

**6. Falhas comuns**

| Sintoma | Causa provável | O que fazer |
|---|---|---|
| `submit_cmd falhou 3 vezes` | plink pedindo senha ou chave de host, sessão `SRV` errada, VPN fora | refaça o item 2 até `plink -batch` responder sozinho |
| `Unable to open mesh file` no log | `root_unix` não aponta para a mesma pasta que `root_windows` | confira com `plink -batch -load SRV "ls /dados/proj/MESH"` |
| Etapa `queued` para sempre | `log_glob` não casa com o arquivo da fila, ou o job foi rejeitado ou cancelado | veja o nome do arquivo na pasta da etapa e ajuste o `log_glob`; ou ver limitação abaixo |
| `walltime estourado` | o log parou de crescer sem `Exit Success` além de 1.1× o walltime | aumente o `walltime` da etapa ou o `ncpus` |
| `Exit Success mas faltam [...]` | `OUTPUT_FILES` ou nome de arquivo mudou na versão do cluster | compare com o `smoke` |

**Limitações conhecidas (pontos para estender, se precisar)**
- **Job sem log nunca é detectado:** o Python só olha a pasta. Um job rejeitado ou cancelado na fila que nunca grava log deixa a etapa esperando para sempre. Extensão prevista em `QueueRunner.run` (`su2opt/cluster.py`):
  - extrair o ID do job da saída do `submit_cmd` (regex) e guardá-lo em `job_state.json`;
  - criar `status_cmd: plink -batch -load SRV "<comando de status> {job_id}"`;
  - dar a etapa como falha quando o job sumir da fila sem `Exit Success`;
  - criar um `queue_timeout` para o tempo máximo em fila sem log.
- **Raízes não são testadas:** nada confere se `root_windows` e `root_unix` são a mesma pasta antes do primeiro job. Hoje o `smoke` revela isso (falha ao abrir a malha).
- **Um job por vez:** as etapas e os designs são sequenciais, como no modo local. Diferenças finitas e funcionais extras multiplicam a espera na fila.

## Referência: o que editar para…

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
| FFD do SU2 ou em Python, várias caixas, proteção | `design.yaml` (`param`, `ffd/boxes`, `ffd/protect`) | `clean`, `setup`, `check` |
| as variáveis de projeto (direções, camadas fixas, passo) | `design.yaml` (`dv`; `bound` ou `max_displacement` na unidade da malha) | `clean` |
| unidade da malha / da ferragem | `design.yaml` / `units` (m, mm); `clearance` / `units` | nada |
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

### Parametrização (`design.yaml` / `param`)
- `param: su2` (padrão): FFD do próprio SU2. Exige caixa paralelepípeda: caixa torcida faz o SU2_DEF deixar nós sem mapear, sem erro (achado 42). O `check` para nesse caso.
- `param: python`: a FFD é feita em `su2opt/param.py`.
  - **Como funciona:**
    - o SU2_DEF recebe as posições novas dos nós da superfície (`DV_KIND= SURFACE_FILE`) e só deforma a malha de volume;
    - o SU2_DOT_AD grava dJ/dX por nó (`surface_sens.csv`, já com o adjunto da deformação de malha), e o gradiente sai de dJ/ddv = Σ dJ/dX · B · D.
  - **O que permite:**
    - caixas hexaédricas quaisquer (inversão trilinear por Newton);
    - várias caixas;
    - nós fora de todas as caixas ficam parados;
    - proteção de junções e regiões.
```yaml
param: python
ffd:
  boxes:                               # 1 ou mais; cada uma com seus graus, camadas fixas e direcoes
    - tag: PERNA
      degree: [3, 2, 2]
      definition: [24 numeros]         # 8 vertices na ordem do SU2; nao precisa ser paralelepipedo
      fix: auto                        # opcional (padrao dv/fix). auto: camada fixa em toda face que a superficie
                                       #   toca ou atravessa -> deslocamento continuo (C0) na borda da caixa
      directions: [[0, 1, 0]]          # opcional (padrao dv/directions)
    - tag: RODA
      degree: [5, 3, 3]
      definition: [...]
  protect:                             # opcional
    markers: [FUSELAGEM, PNEU]         # nos da superficie deformavel compartilhados com estes marcadores ficam
                                       #   parados ('auto' = todos os nao deformaveis)
    regions: [[xmin, ymin, zmin, xmax, ymax, zmax]]   # nos dentro ficam parados
    blend: 0.03                        # transicao suave (3t^2-2t^3) ate esta distancia (unidade da malha)
```
- A forma de uma caixa (`tag`/`degree`/`definition`) também vale com `param: python`.
- Caixas sobrepostas somam os deslocamentos.
- `scale: auto` = 1% da menor aresta entre todas as caixas.
- **Limitações:**
  - `thickness`/`le_radius` exigem uma caixa só;
  - `blend` usa distância euclidiana, não geodésica, e pode atravessar a peça se ela for fina;
  - a leitura das posições no SU2_DEF faz busca linear, ~ n_nós² / n_proc.
- **O `check` mostra:**
  - por caixa: graus, camadas fixas, número de DVs, nós movidos e det(J) mín/centro (≤ 0.05 → erro);
  - nós parados;
  - pesos de proteção;
  - saltos possíveis na borda das caixas e nas junções;
  - SU2_DEF × `param.py` na superfície.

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
| `clearance` | ferragem interna: distância com sinal pele–pontos XYZ ≥ `clearance` | `points` (arquivos x y z), `clearance`, `rho`, `units` (m/mm dos pontos e da folga) | ~0 (Python) |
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
| `ffd.py` | malha `.su2` (leitura em fluxo + cache da superfície em `work/setup/*.surf.npz`), FFD de Bernstein em Python |
| `param.py` | parametrização X = X0 + B(dv·D) nos dois modos; `param: python`: caixas hexaédricas quaisquer, várias caixas, proteção |
| `pipeline.py` | etapas 1–5, funcionais extras, cache por design, rejeição de design que falha |
| `constraints/geometric.py` | espessura, raio do bordo de ataque, volume e modo reverso |
| `constraints/clearance.py` | ferragem interna: distância com sinal pele–pontos, KS, poda exata |
| `constraints/aero.py` | limites em funcionais do SU2 |
| `constraints/__init__.py` | lê `constraints.yaml` → g(dv) ≥ 0 e Jacobiana |
| `optimizer.py` | SLSQP (x = dv/scale, J/J0) |
| `checks.py` | pré-voo (inclui juntas da superfície deformável com famílias fixas) e teste de gradiente (frente/trás/central) |
| `env_check.py` | `python run.py env`: diagnóstico da instalação (SU2, MPI, Python) |
| `cluster.py` | `cluster.yaml`: execução local (mpirun) ou em fila (`job.yaml`, espera, retomada), conversão de caminhos Windows→Unix |
| `smoke.py` | `python run.py <caso> smoke`: 4 jobs mínimos conferindo no SU2 do cluster o que o framework usa |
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
- 1 caixa FFD, 1 nível, BEZIER. Com `thickness`/`le_radius`: **i = corda, j = envergadura, k = espessura**.
- Toda a superfície das paredes fica dentro da caixa. Camadas cuja face toca a superfície ficam fixas (`fix: auto`).
- O framework impõe `FFD_CONTINUITY=NO_DERIVATIVE` e `SENS_REMOVE_SHARP=NO` (motivos em `pipeline.FORCED`).

## Casos
- `cases/oneram6_euler`: Euler, malha tetra de 108k nós, 176 DVs. Validado: gradiente 0.4% vs DF; −23.7% de CD.
- `cases/oneram6_rans`: RANS SA (JST), malha hexa de 46k nós, 80 DVs, C_L fixo. Validado: gradiente do CD 0.03% vs DF; do sensor de descolamento 0.3–0.4%; −12.2% de CD (sem restrição de descolamento), −3.1% em 2 iterações com ela.
- `cases/tdp_rans`: carenagem do trem de pouso (projeto real). Configurado: famílias, caixa `SECTIONS_BOX`, condição de voo (M0.2, Re 4.38e6 em 1.322 m), objetivo CD + 2·área separada, deslocamento até 5 cm, ferragem em mm. Faltam a malha (`malha.su2`) e os pontos (`ferragem.xyz`).
- `cases/oneram6_rans_alpha`: o mesmo problema a alfa fixo (3.1518°) com restrição de C_L ≥ baseline. Validado: gradiente do C_L 0.4%, do CD 0.4% (lado suave).

O CD da malha RANS grossa tem um degrau de ~3.5e-5 (cerca de 0.2%) em torno de dv = 0. Por isso o `grad` mostra frente e trás separados: o adjunto bate com o lado suave.

## Solução de problemas
| Sintoma | Causa provável | O que fazer |
|---|---|---|
| `SU2_xxx nao encontrado` | `SU2_RUN`/`PATH` | `export SU2_RUN=<bin do SU2>`; `python run.py env` |
| `MPI_Win_create` no log, mesmo com 1 processo | Open MPI 4.x em container/VM (achado 2) | `export OMPI_MCA_osc=pt2pt` (não existe no Open MPI 5) |
| mpirun recusa `--oversubscribe` | MPI que não é o Open MPI, detectado errado | `export SU2_MPIRUN="mpiexec -n"` |
| baseline não converge | numérica do `solver.cfg` (RANS: NK com CFL alto, achados 12, 21–22) | reduzir o CFL máximo, ver o `history.csv` |
| adjunto rejeitado (`nao convergiu`) | o adjunto discreto itera o ponto fixo, não o NK (achados 12–13) | `solver_adjoint.cfg`: CFL menor e fixo, mais `ITER` |
| designs rejeitados em sequência no `opt` | primal instável longe do baseline (achados 17, 21) | `dv.bound` menor; olhar `work/opt_hist.csv` (coluna status) |
| `grad`: frente e trás discordam | degrau do solver em dv = 0 (achado 15) | comparar o adjunto com o lado suave; `h` menor |
| `stamp.json`: "gerado com outra configuração" | cfg/malha/caixa/DVs/condição/objetivo mudou | `clean` ou outro `work:` |
| `yplus`: "sem Y_Plus" | restart compacto (achado 45) | `solver_primal.cfg` com `VOLUME_OUTPUT= (COORDINATES, SOLUTION, PRIMITIVE)` e `WRT_RESTART_COMPACT= NO`; `clean` + `eval` |
| SU2 morto (`rc=137`, "Killed", sinal 9) | falta de RAM; o adjunto discreto RANS usa ~45 kB por nó (achado 44) | malha menor ou máquina com mais memória; nunca dois casos ao mesmo tempo |

### Dimensionamento (RANS SA, medido na M6 hexa 46k, achado 44)
- **Memória:**
  - adjunto ≈ 45 kB por nó (≈ 6.6× o primal, que usa ≈ 7 kB por nó). Malha híbrida (tetra/prisma) deve gastar mais por nó [Provável];
  - RAM total ≈ nós × 45 kB + ~150 MB por processo MPI + sistema e Python;
  - 32 GB → adjunto até ~0.5–0.6M nós; primal até ~3.5–4M.
- **Tempo** (por iteração, por nó e por núcleo): primal ≈ 12.5 µs, adjunto ≈ 6.4 µs.
  - Horas×núcleo por design ≈ nós × (12.5 µs × iterações do primal + 6.4 µs × iterações do adjunto) / 3600.
  - CPU deste container; a sua pode ser mais rápida.
- **Processos:** `nproc` ≈ nós / (20k a 50k); abaixo de ~20k nós por processo a comunicação domina.

## Histórico técnico (achados)
Registro das decisões, das armadilhas do SU2 v8.6 encontradas e dos números de validação; os comentários do código citam
estes números ("achado N"). Itens antigos citam nomes de arquivos de versões anteriores (case.py, run_opt.py, base.cfg…).

### SU2
- v8.6.0, AD+MPI, fonte `/home/user/SU2_src`, instalado com AD+MPI (secao 1)

### Decisoes
- DVs: FFD_CONTROL_POINT em z, j>=1 (176), x = dv/0.01, |x|<=1
- Restricoes (normalizadas pelo baseline): t(eta,x/c)>=0.95, rLE>=0.90, V>=1.0; eta=0.1..0.9, x/c=0.05,0.25,0.5,0.75
- rLE por Menger com o 2o vizinho (k_le=2) — dependente da malha, so vale normalizado pelo baseline

### Validado
- FFD Python reproduz superficie: 3e-15; RAD vs DF: 1e-9; pytest 6/6

### Achados (SU2 v8.6, validados aqui)
1. `FFD_CONTINUITY= 2ND_DERIVATIVE` congela j=0,1,2 sem aviso (44 DVs mortos no tutorial) -> `NO_DERIVATIVE`.
   Com isso SU2_DEF x ffd.py: 9e-15.
2. OpenMPI 4.1.6 no container de desenvolvimento: MPI_Win_create falha -> `OMPI_MCA_osc=pt2pt` (era o env.sh;
   agora e diagnosticado pelo `python run.py env`).
3. `OUTPUT_WRT_FREQ=1` (tutorial) grava a cada iteracao: 4 s/it -> 0.3 s/it com gravacao so no fim.
4. Solver primal do tutorial (CFL adapt, W-cycle) estagna em ~1e-5; parametros da regressao
   (CFL 1000, V-cycle 2/2/1, implicit lines) -> rms -9 em ~90 it.
5. MG do primal estoura 15 GB no tape AD -> adjunto com MG leve (ADJ_MG em run_opt.py).
6. `SENS_REMOVE_SHARP=YES` no adjunto DISCRETO usa eps = 3.0*RefElemLength = 3 m -> zera a sensibilidade da asa
   (gradiente 3e-8 vs DF -2.5e-3). -> NO.
7. Adjunto le `flow.meta` do proprio diretorio (AoA do C_L fixo e dCD/dCL); sem link usa AoA do cfg e dCD/dCL=0.
8. SU2_DOT le DV_KIND/DV_PARAM (DEFINITION_DV e so do python do SU2) e zera DV_VALUE internamente.

### Referencia DF (baseline, C_L fixo 0.286): DV 2 = (1,1,0), h=1e-3 -> dCD/ddv = -2.54554e-3

### Otimizacao (SLSQP, 5 it, 60 min, 4 cores)
CD 0.012064 -> 0.009210 (-23.7%) @ CL=0.286; AoA 3.07 -> 1.62 deg. Ativas: volume (V/V0=1); 1 de 176 DVs no bound |dv|=1 cm.
Nao convergido (limite de iteracoes). Proximo: relaxar DV_SCALE/bounds, mais iteracoes, checar qualidade da malha.

### v2 — framework agnostico (case.yaml)
- Estrutura: case.py (yaml + auto-deteccao), run_opt.py <case.yaml> {setup,check,eval,grad,opt}, geom_rad.py em (u,v,w).
- Casos: cases/oneram6_euler (regressao), cases/oneram6_rans (SA, hexa 46k nos, marcador unico WING, caixa 7x5x1).
- Regressao Euler via yaml: J0 e gradientes identicos a v1 (0.39%/0.41% vs DF); check SU2_DEF x ffd.py 7e-11.
- RANS: pre-voo ok (auto: WING/SYMMETRY/_cd/j=0 fixo, 80 DVs, SU2_DEF x ffd.py 6.8e-11).

### Achados v2
9. Malhas de terceiros: linhas de elemento de marcador podem ter indice no fim -> n. de nos pelo tipo VTK.
10. Malha RANS do TestCases traz bloco FFD parcial (so vertices): etapa 1 remove bloco FFD antes do FFD_SETTING.
11. FFD_SETTING com 18k nos leva minutos em 1 core (Newton cartesiano->parametrico), nao e travamento.
12. RANS M6 (malha hexa grossa): iteracao de ponto fixo (Venkat 1.0 ou Van Albada, CFL 4..1000) estagna em
    rms ~-4.5 (SA ~-4.8); Newton-Krylov (receita turb_ONERAM6_nk) converge -9 em ~650 it.
    Adjunto discreto diverge com CFL>=10 (mesmo com turbulencia/limitador congelados); CFL 3 estavel mas lento.
    -> o adjunto discreto herda a contratividade da iteracao de ponto fixo, nao a do NK.
13. Adjunto RANS so converge com JST (MUSCL_FLOW=NO) + ponto fixo CFL 10: A_Rho -7.95 em 6000 it (A_nu so -5.3).
    Tentativas que falharam: quasi-Newton (estavel, lentissimo); multizone Krylov (exige nomes *_0: restart_flow_0.dat,
    flow_0.meta; history com nome da cfg) diverge CFL 2500, estagna CFL 100/10.
14. RANS baseline JST: CD0=0.016357058, AoA 3.1517, dCD/dCL 0.0855, |grad|max 4.38e-2.
15. Estudo de passo DV 49 (0,4,1): CD tem DEGRAU deterministico +3.49e-5 para qualquer dv<0 (mesmo em h=-1e-6,
    mesmo partindo do restart do baseline -> nao e multiplicidade); lado + suave: h=+1e-6 -> 4.385e-2 vs adjunto
    4.38353e-2 (0.03%). DV 65 idem. Central h=1e-3 acusava 66%/84% de erro falso. Malhas deformadas +-1e-6
    simetricas, sem volume negativo. [Suposicao] desempate discreto no solver (ex.: distancia a parede em hexa).
    -> `grad` agora imprime frente/tras/central e avisa quando frente e tras diferem >20%.
Pendente: SLSQP 2-3 it no RANS (pode enxergar o degrau); checar todas as colunas rms do adjunto (hoje so a 1a).
16. Convergencia agora checa todas as colunas rms (residual_other_max=-4, sem crescer >1 ordem); testes em tests/test_su2.py.
17. SLSQP RANS (scale 0.01, bound 1): dsn 00b207aa53 CD 0.0162718 (-0.5%), 14facf2c20 0.0157490 (-3.7%),
    035166da5a (|dv|max 0.69 escala) primal NK chegou a -8.3 ate it ~2500 e saltou para -6.3 (A_nu -2.8), CD estavel
    0.014462+-1e-6 (-11.6%) -> abortado pelo check. Volume ativo em todos. dv49/dv65 < 0 desde o 1o passo (degrau
    atravessado sem travar o SLSQP).
18. Design que falha (su2.SolverFailure: rc!=0, nao convergiu, volume negativo) -> result.json com failed, J=J0*(1+fail_penalty),
    SLSQP recua; bugs continuam abortando. opt_hist.csv ganhou coluna status. Teste com stubs em tests/test_su2.py (17 testes).
19. SLSQP RANS, bound 0.5, 3 it (limite): CD 0.0163571 -> 0.0146464 (-10.5%), CL 0.26, AoA 3.15->2.72.
    Sem rejeicoes; volume ativo; 2/80 DVs no bound; primal -10, adjunto A_Rho -7.9 / A_nu -5.0. Nao convergido (maxiter).
    Bound 1.0 tinha levado a design com primal NK instavel (035166da5a, achado 17).
20. post_cp.py: corte plano y=eta*b nas arestas da malha de superficie, Cp das conservativas (FREESTREAM_VEL_EQ_MACH,
    checa Cp de estagnacao). Baseline x 86611a3027: pico de succao no LE cai ~0.1 em todas as secoes (AoA menor);
    recompressao do choque externo em 0.1c cai 0.64->0.23 (eta 0.90) e 0.64->0.36 (eta 0.95) e move de x/c 0.26->0.35;
    choque interno (eta 0.44-0.65) igual em forca, ~0.05c mais a ré. -> ganho = arrasto de onda na ponta.
    Malha grossa (1454 nos na parede) espalha choque em ~0.1c: metrica e recompressao, nao salto RH.
21. SLSQP opt 10 (retomado): rejeicoes 634461ec18, c15a683652, 43dc8ae8b7, 861eb10da3 (todas primal). Padrao comum:
    rms[Rho] chega a -7.9 em ~540 it (NK, CFL subindo ate 400) e depois degrada para ~-5 com CD oscilando 1e-4 pp;
    CD medio desses designs (0.01403-0.01444) < aceitos (0.01451) -> o otimizador e atraido para la.
    [Provavel] instabilidade do NK com CFL alto (ou inicio de nao-estacionariedade). Testar CFL_ADAPT max menor
    ou parar em -8 antes de afrouxar qualquer criterio.
22. Causa das rejeicoes: CFL adaptativo ate 400 no NK do primal. Design 861eb10da3 com max 100: rms -10 em 2233 it,
    CD 0.0144816 (melhor que o aceito 0.0145090). base.cfg RANS -> CFL_ADAPT_PARAM (1,1.05,10,100).
    result.json dos 7 rejeitados movidos p/ work/failed_cfl400/ (serao reavaliados). SLSQP opt 10 interrompido apos
    3 rejeicoes seguidas; melhor aceito c279f92ce8 CD 0.0145090 (-11.3%).
23. VALIDACAO RANS ENCERRADA. SLSQP (CFL 100) interrompido por estagnacao (+0.01%/passo, rejeicoes seguidas).
    Melhor: dsn_cdac93be32 CD 0.0143624 (-12.2%), CL 0.26, AoA 3.15->2.58, volume ativo, adjunto A_Rho -7.9/A_nu -5.0.
    dv em work/x_best.dat. Rejeicoes com CFL 100: 5 (primal diverge com CD ~0.018 oscilando -> instabilidade fisica provavel).
    Cp: pico de succao -0.12..-0.16 em todas as secoes; recompressao do choque externo 0.64->0.23 (eta .90) e 0.64->0.18 (eta .95).

### v3 — reestruturacao + restricao de descolamento (BUFFET)
24. Geometria refatorada (Surface + Thickness/LERadius/Volume + GeometricSet): g e Jacobiana identicas bit a bit a v2
    (Euler e RANS); cache work/ dos dois casos reaproveitado (mesmo hash).
25. BUFFET (Kenway-Martins, CNSSolver::Buffet_Monitoring): baseline RANS 1.246e-3, melhor design v2 1.393e-3 (+12%).
    C_L fixo: SU2 so corrige CD/momentos -> framework faz dF/dCL por diferenca central em alfa (2 primais restart,
    FIXED_CL_MODE=NO, DISCARD_INFILES=YES, restart/meta COPIADOS: por link o primal sobrescreveria os originais)
    e adjunto de F - k*CL (sufixo _combo). Baseline: dB/dCL 4.32e-3, dCL/da 0.0829/grau.
26. ARMADILHA SU2: marcador repetido em MARKER_MONITORING -> forcas so na 1a ocorrencia (FindMonitoringIndex),
    buffet em todas. Ordem (BUFFET, LIFT) zerava o termo de CL: Sens_AoA/(dF/da)=1.00 e grad 28-62% errado.
    -> ordem (LIFT.., F..). Sens_AoA do adjunto combinado e checado automaticamente (aviso se > 0.1).
27. BUFFET adjunto corrigido (ordem LIFT,BUFFET) x DF central h=1e-3 a C_L fixo: DV79 0.37%, DV78 0.31%;
    Sens_AoA/(dF/da) = 1.2e-3. Validado.
28. SLSQP 2 it com volume + BUFFET (max_rel 1): CD -3.13% (0.0163571 -> 0.0158444, d3f4b62717), BUFFET 1.2458e-3 ->
    1.2461e-3 (ativa, +0.02%), volume ativo. Sem BUFFET os mesmos 2 passos davam -3.7%.
29. Condicao de voo em optimizer.yaml/condition (fixed_cl | fixed_alpha) -> FIXED_CL_MODE/TARGET_CL/AOA em todas as
    etapas. work/stamp.json (solver*.cfg, malha, caixa, DVs, condicao) impede misturar caches. Restricao aero LIFT
    (min_rel) para alfa fixo; com C_L fixo e recusada. Caso exemplo: cases/oneram6_rans_alpha (alfa 3.1518).
30. Alfa fixo validado (oneram6_rans_alpha, alfa 3.1518): baseline CD 0.0163579, CL 0.26001 (coerente com C_L fixo).
    grad CL x DF h=1e-3 (DV15): central 0.41%, frente 0.66%, tras 0.15%. grad CD: tras 0.41%, frente 83%:
    degrau de +3.4e-5 no CD no lado + (mesma ordem do achado 15) -> adjunto ok, CD nao suave nesta malha.

### Carenagem de trem de pouso (casos-modelo carenagem_euler / carenagem_rans)
31. BUG corrigido (latente): 1 objetivo com n>1 marcadores em MARKER_MONITORING -> o SU2 repete o objetivo por marcador
    (CConfig.cpp ~4057), nObj>1 e o adjunto sai com sufixo _combo, nao _cd. config.adj_suffix trata (objetivo e
    Pipeline.functional sem C_L fixo). Os casos M6 tinham 1 marcador monitorado (Euler: 3 -> usava DRAG de 1 entrada).
32. optimizer.yaml/objective {F: peso}: J = sum w F/|F0| (F0 do baseline em work/objective_norm.json), um adjunto com
    OBJECTIVE_FUNCTION=(forca x n, outros x n) e pesos w/|F0|. Forca primeiro (achado 26); max 1 termo de forca;
    so alfa fixo; BUFFET so viscoso. stamp inclui o bloco quando existe (caches antigos seguem validos).
33. design.yaml/boundaries {deform, walls, farfield, symmetry} -> MARKER_* (EULER ou HEATFLUX 0.0), MONITORING, PLOTTING,
    DV_MARKER. Valida contra os MARKER_TAG da malha (nome errado / marcador sem grupo = erro).
34. Valor PREENCHER em yaml/cfg do caso -> erro listando arquivo:linha. dv.scale: auto = 1% da menor aresta da caixa.
35. Restricao clearance (constraints/clearance.py): s_k = sinal * KS_min_t |P_k - c_t| (ponto mais proximo exato,
    Ericson), grad pelo teorema do envelope dd/dA_i = -lambda_i (P-c)/d. Sinal por pseudonormal (face/aresta/vertice);
    orientacao consistente por BFS; lado "dentro" fixado no baseline (pontos dos dois lados -> erro). Poda exata por
    R = bound*scale*sum|dir| (particao da unidade): pontos com s0 > folga + R descartados, candidatos d_t0 <= d_k0 + 2R.
    GeometricSet ganhou modo absoluto g = (q - bound)/scale com Jacobiana esparsa (jac_X). Testes: cubo (face, aresta,
    vertice x DF), poda, orientacao, ponto fora. M6 real (76 pontos, 75 ao alcance): Jacobiana x DF 1e-8, 0.03 s.
36. check: convencao i/j/k de asa so exigida com thickness/le_radius ligadas.
37. Adjunto do objetivo combinado com pesos w/|F0| (1/B0 ~ 800) parou em rms[A_Rho] -6.17 e foi REJEITADO: o residuo do
    adjunto escala com os pesos (+2.9 ordens), o criterio de convergencia e absoluto. Correcao: SU2 recebe pesos/max|peso|
    (max 1) e o gradiente volta x max|peso| (Pipeline._obj_weights). Depois: convergiu a -9.0 em 5746 it.
38. Validacao (casos _val_*, fora do git):
    - carenagem_euler preenchido com a malha M6 Euler (3 paredes -> sufixo _combo, objetivo DRAG normalizado, M0.2 a0):
      setup/check ok, SU2_DEF x ffd.py 7e-11; grad x DF central DV75 0.06%, DV72 0.12%. CD0 = 2.3e-4 (d'Alembert:
      o CD Euler a M0.2 e dissipacao numerica).
    - oneram6_rans_alpha + objective {DRAG:1, BUFFET:1}: DV63 frente 0.86% (tras 17%), DV47 tras 0.98% (frente 28%).
      O lado ruim e sempre o degrau de ~3.4e-5 no CD (achados 15/30); o Buffet concorda nos dois lados (2.6%).
39. env.sh removido: o caminho do SU2 era o do container e `OMPI_MCA_osc=pt2pt` quebra no Open MPI 5. Executaveis via
    SU2_RUN ou PATH (erro claro se faltar); lancador detecta o MPI (opcoes so do Open MPI eram passadas a qualquer
    mpirun: MPICH recusaria) e aceita SU2_MPIRUN; `python run.py env` diagnostica. HANDOFF.md fundido neste README.
40. Fisica do caso tdp_rans (M0.2, Re 4.38e6/1.322 m, p 72028.8, T 288.15) testada na malha RANS do M6 (fora do git):
    - REF_DIMENSIONALIZATION= DIMENSIONAL: residuos dimensionais (rms[RhoU] ~ V, rms[RhoE] ~ p) tornam sem sentido os
      criterios absolutos (CONV_RESIDUAL_MINVAL, acceptance); CD identico ao adimensional no transiente.
      -> FREESTREAM_VEL_EQ_MACH (mesma fisica e coeficientes).
    - CFL adaptativo ate 100: o SA diverge por volta de 600 it (rms[nu] -11 -> +6), com e sem Newton-Krylov.
      CFL max 30: rms[Rho] -9 em ~1400 it, rms[nu] -10.8, CD 7.6853e-4. -> CFL_ADAPT_PARAM (1, 1.05, 10, 30) em
      tdp_rans e carenagem_rans.
    - eval completo (objetivo CD + 2*BUFFET): primal aceito em 1313 it, adjunto A_Rho -8.0 / A_nu -4.3 (limite -4).
      A M0.2 o residuo inicial ja e ~-5.8: -9 e so ~3 ordens de reducao.
41. design.yaml/units e clearance/units (m|mm: pontos e folga convertidos para a unidade da malha);
    dv/max_displacement (unidade da malha) como alternativa a bound; check avisa nos da superficie deformavel
    compartilhados com outra familia que o FFD pode mover (degrau na juncao).
42. Caixa FFD que nao e paralelepipedo (tdp_rans: vertices 7 e 8 nao fecham; jacobiano trilinear positivo, min 26% do
    da base): testada no SU2_DEF com malha sintetica que a preenche (u,v,w em [0.05, 0.95], fora do git):
    SU2 mapeia so 359 de 465 nos ("Inside FFD, Mapped" no SU2_DEF.log), SEM erro, e os nao mapeados ficam parados;
    os mapeados deslocam ~10x menos e em outra direcao do que o FFD de Bernstein preve (erro = 100% do deslocamento).
    Mesma malha com 7 e 8 fechando o paralelepipedo: 465/465 e SU2_DEF x ffd.py 2.5e-14.
    -> check agora PARA se algum no da superficie deformavel nao foi mapeado (antes so com restricao geometrica).
    Volume negativo: SU2_DEF imprime "There are N elements with negative volume" (CVolumetricMovement); o pipeline
    (DEFORM_CONSOLE_OUTPUT=YES forcado) rejeita o design: motivo em result.json, status FALHOU:deform no opt_hist.csv.
    Teste em tests/test_su2.py. No 'grad' (diferencas finitas) a falha aborta o comando.
43. param: python (FFD em python + SURFACE_FILE), para caixas torcidas/varias caixas/protecao sem regularizar a caixa.
    Verificado no fonte do SU2 v8.6 e no M6 (fora do git):
    - DV_KIND=SURFACE_FILE: SU2_DEF le 'indice_global x y z' (DV_FILENAME) e faz VarCoord = arquivo - atual em TODO
      vertice do DV_MARKER; no ausente do arquivo vai para a ORIGEM (visto: erro 0.8 m) -> gravar todos os nos.
      Mesma malha de volume que a rota FFD do SU2 (dif. 7e-11, 4 MPI); check SU2_DEF x param.py 5.6e-16.
    - SU2_DOT_AD com SURFACE_FILE pula a projecao (of_grad.dat nao serve) mas grava surface_sens.csv (PointID,
      Sensitivity_x/y/z = dJ/dX depois do adjunto da malha), identico ao da rota FFD (dif. 0).
      sum dJ/dX . B . D reproduz o of_grad.dat do SU2 (5e-7 rel., precisao do arquivo).
    - Caixa unitaria: B e ordem de DVs identicas ao modo su2 (tests/test_param.py); caixa torcida do tdp_rans:
      inversao Newton 1e-10, Bernstein reproduz o mapa trilinear 1e-12.
    - fix auto no modo python fixa tambem faces ATRAVESSADAS pela superficie (no modo su2 so as tocadas; ali a
      superficie inteira esta dentro): deslocamento 0 na face -> sem degrau na borda da caixa.
    - M6 Euler, mesma caixa do _val_euler em param: python: mesmo CD, mesma ordem de DVs, gradiente 1.7e-5 rel. do
      modo su2 (arredondamento do of_grad.dat). Caixa torcida cobrindo so y<0.8, protecao por regiao (blend 0.05):
      check 8e-17; gradiente x diferenca central 0.02% / 0.64% (DVs 57 e 56).
44. Malhas grandes (6.2M nos, 32 GB):
    - Memoria do SU2 medida (1 processo, M6 RANS hexa 46k, 20 iteracoes): SU2_CFD 325 MB, SU2_CFD_AD 2148 MB
      -> ~7 e ~45 kB/no. 6.2M: primal ~40 GB, adjunto ~270 GB [Provavel, linear]. Nao cabe em 32 GB.
      Tempo (4 nucleos): primal 0.145 s/it, adjunto 0.074 s/it -> 12.5 e 6.4 us por no.iteracao.nucleo.
    - Visto aqui: dois casos ao mesmo tempo -> adjunto morto por falta de RAM (rc=137).
    - ffd.read_su2 lia o arquivo inteiro (readlines). Agora le em fluxo: pula o bloco de elementos de volume e le
      os pontos em blocos de 500k. A superficie vai para work/setup/mesh_ffd.su2.surf.npz (pontos, marcadores,
      FFD), refeito sozinho se o .su2 mudar (tamanho/data).
      Malha sintetica de 2.05M nos (291 MB): leitura antiga com pico de 626 MB; em fluxo 213 MB, 1.4 s;
      cache 0.1 s. Ganho principal: memoria do processo Python, que fica residente enquanto o SU2 roda.
    - Marcador com triangulos e quads misturados (malha hibrida) quebrava np.ravel no numpy 2 (lista irregular):
      trocado por ffd.flat. Testes em tests/test_mesh_cache.py.
45. y+: o SU2 v8 so grava Y_Plus (grupo PRIMITIVE do VOLUME_OUTPUT) no surface_flow.csv com WRT_RESTART_COMPACT=NO
    (COutput::WriteToFile: restart compacto -> CSV de superficie so com os campos do restart; o flow.vtu tinha
    Y_Plus e o CSV nao). As duas chaves vao em solver_primal.cfg (tdp_rans, carenagem_rans), so no primal.
    O restart fica 2.6x maior (M6 46k: 3.3 -> 8.5 MB); o adjunto lido dele da historico identico ao do compacto.
    Comando 'python run.py <caso> yplus [design]': media/p95/max/%>1 por parede.
    pipeline.read_sens le o surface_sens.csv pelo nome das colunas (nao pela posicao).
46. Execucao em fila com Python no PC (cluster.yaml, cluster.py):
    - job.yaml no formato do cluster do usuario (chaves/ordem/espacos do modelo), um por etapa;
      submit_cmd opcional; espera por log ('Exit Success' + saidas) com job_state.json (retomada sem resubmissao).
    - Caminhos: root_windows (Python) -> root_unix (cfg e job.yaml).
    - Sem symlinks: SOLUTION_FILENAME/SOLUTION_ADJ_FILENAME relativos.
      [Seguro] O SU2 8.6 le ../primal/restart_flow: com caminho inexistente aborta com "Unable to open SU2 restart
      file". O dot le ../adjoint/restart_adj + sufixo do objetivo. flow.meta (nome fixo, CEulerSolver) e copiado.
    - param: python usa a baseline direto (sem copia nem FFD_SETTING); cache local da superficie (.cache/).
      check pelo surface_deformed.csv.
    - smoke local (8.6): as 4 verificacoes ok.
    - Fila simulada (raizes diferentes + submit_cmd falso) x local: CD identico, gradiente rel. 0.0;
      malha deformada, .dv e designs.csv em MESH/<caso>/.
47. Migracao: README "Migracao para o cluster" (PC Windows, plink, cluster.yaml, validacao, falhas, limitacoes).
    Monitor = o proprio run.py (sem processo separado). Pendente, se necessario: status_cmd/job_id/queue_timeout.
