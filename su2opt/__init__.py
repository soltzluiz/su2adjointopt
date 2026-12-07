"""su2opt: otimizacao de forma FFD + adjunto discreto do SU2, uma chamada de executavel por etapa.

Um modulo por papel:
    config.py       le o caso (design.yaml, solver.cfg, constraints.yaml, optimizer.yaml) e detecta o resto
    su2.py          arquivos e processos do SU2 (cfg, rodar, history, gradiente, convergencia)
    ffd.py          malha .su2 e FFD de Bernstein em Python
    pipeline.py     etapas 1-5 (+ funcionais extras) e cache por design
    constraints/    restricoes geometricas (Python + modo reverso) e aerodinamicas (adjunto)
    optimizer.py    SLSQP
    checks.py       pre-voo e teste de gradiente
    post.py         Cp em secoes
"""
