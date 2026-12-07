# su2opt — estado

## Arquivos (v3, reestruturado — ver README)
- `run.py <caso> {setup,check,eval,grad,opt,cp,clean}`; pacote `su2opt/` (config, su2, ffd, pipeline, constraints/,
  optimizer, checks, post); caso = design.yaml + solver.cfg (+ solver_<etapa>.cfg) + constraints.yaml + optimizer.yaml
- `tools/migrate_case.py` converte case.yaml antigo. Logs antigos em cases/<caso>/logs/. Itens abaixo citam nomes da v1/v2.

## SU2
- v8.6.0, AD+MPI, fonte `/home/user/SU2_src`, instalacao `/home/user/su2_install` (`source env.sh`)

## Decisoes
- DVs: FFD_CONTROL_POINT em z, j>=1 (176), x = dv/0.01, |x|<=1
- Restricoes (normalizadas pelo baseline): t(eta,x/c)>=0.95, rLE>=0.90, V>=1.0; eta=0.1..0.9, x/c=0.05,0.25,0.5,0.75
- rLE por Menger com o 2o vizinho (k_le=2) — dependente da malha, so vale normalizado pelo baseline

## Validado
- FFD Python reproduz superficie: 3e-15; RAD vs DF: 1e-9; pytest 6/6

## Achados (SU2 v8.6, validados aqui)
1. `FFD_CONTINUITY= 2ND_DERIVATIVE` congela j=0,1,2 sem aviso (44 DVs mortos no tutorial) -> `NO_DERIVATIVE`.
   Com isso SU2_DEF x ffd.py: 9e-15.
2. OpenMPI 4.1.6 no container: `OMPI_MCA_osc=pt2pt` (MPI_Win_create falha) -> env.sh.
3. `OUTPUT_WRT_FREQ=1` (tutorial) grava a cada iteracao: 4 s/it -> 0.3 s/it com gravacao so no fim.
4. Solver primal do tutorial (CFL adapt, W-cycle) estagna em ~1e-5; parametros da regressao
   (CFL 1000, V-cycle 2/2/1, implicit lines) -> rms -9 em ~90 it.
5. MG do primal estoura 15 GB no tape AD -> adjunto com MG leve (ADJ_MG em run_opt.py).
6. `SENS_REMOVE_SHARP=YES` no adjunto DISCRETO usa eps = 3.0*RefElemLength = 3 m -> zera a sensibilidade da asa
   (gradiente 3e-8 vs DF -2.5e-3). -> NO.
7. Adjunto le `flow.meta` do proprio diretorio (AoA do C_L fixo e dCD/dCL); sem link usa AoA do cfg e dCD/dCL=0.
8. SU2_DOT le DV_KIND/DV_PARAM (DEFINITION_DV e so do python do SU2) e zera DV_VALUE internamente.

## Referencia DF (baseline, C_L fixo 0.286): DV 2 = (1,1,0), h=1e-3 -> dCD/ddv = -2.54554e-3

## Otimizacao (SLSQP, 5 it, 60 min, 4 cores)
CD 0.012064 -> 0.009210 (-23.7%) @ CL=0.286; AoA 3.07 -> 1.62 deg. Ativas: volume (V/V0=1); 1 de 176 DVs no bound |dv|=1 cm.
Nao convergido (limite de iteracoes). Proximo: relaxar DV_SCALE/bounds, mais iteracoes, checar qualidade da malha.

## v2 — framework agnostico (case.yaml)
- Estrutura: case.py (yaml + auto-deteccao), run_opt.py <case.yaml> {setup,check,eval,grad,opt}, geom_rad.py em (u,v,w).
- Casos: cases/oneram6_euler (regressao), cases/oneram6_rans (SA, hexa 46k nos, marcador unico WING, caixa 7x5x1).
- Regressao Euler via yaml: J0 e gradientes identicos a v1 (0.39%/0.41% vs DF); check SU2_DEF x ffd.py 7e-11.
- RANS: pre-voo ok (auto: WING/SYMMETRY/_cd/j=0 fixo, 80 DVs, SU2_DEF x ffd.py 6.8e-11).

## Achados v2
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
Proximo: reestruturacao (plano em /root/.claude/plans/me-ajude-a-montar-buzzing-token.md) + restricao BUFFET.

## v3 — reestruturacao + restricao de descolamento (BUFFET)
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

## Carenagem de trem de pouso (casos-modelo carenagem_euler / carenagem_rans)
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
