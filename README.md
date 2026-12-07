# Trabalho 2 — Planeamento de Trajetos (IA 90498)

Elicarlos Dias Ferreira (114723) e Pedro Henrique Tavares Almeida (114915).

Planeador em grelha 2D com Dijkstra e A*, em 4 e 8 direções.

O fio condutor é uma corrida: alguém conduz um percurso, numa grelha (`corrida.py`) ou num circuito
real (`pilotar.py`), e o planeador calcula o melhor, melhora a corrida por etapas e mostra onde se perdeu.

Requer Python 3.10 ou superior com `numpy`, `pandas` e `matplotlib`, e Jupyter para o notebook.

```
python test_planeador.py     # valida os cenários do Anexo A e os casos de teste
python test_f1.py            # valida o modelo do F1 e o traçado com A*
python visualizacao.py B     # gera figuras/B.png (Dijkstra vs. A*); aceita A, B ou C
python corrida.py            # conduz na pista; também aceita: python corrida.py monza
python pilotar.py            # conduz um F1 em Spielberg; a AI melhora a volta com A*
python gerar_cenarios.py     # regenera labirinto, aberto e terrenos (semente 2026)
jupyter nbconvert --to notebook --execute --inplace experiencias.ipynb   # repete as experiências
python -m http.server        # e abrir http://localhost:8000/demo/ para a apresentação
```

Em `corrida.py` conduz-se com as setas e `r` recomeça. Ao chegar a G, a corrida fica guardada em
`corridas/` e a AI melhora-a por etapas: em cada uma substitui os troços com até `janela` movimentos
que se podem fazer mais barato pelo caminho ótimo do A*, e a janela duplica de etapa para etapa.
O ecrã mostra cada etapa (o que corrigiu e o custo) e no fim o carro da AI faz a volta melhorada.

Em `pilotar.py` conduz-se um F1 visto de cima com as setas (↑ acelerar, ↓ travar, ← → virar, `r` recomeça).
A relva limita logo a velocidade a 43 km/h (cortar uma curva não compensa) e as barreiras por fora das curvas não se atravessam. Cortar caminho pela relva conta: a penalização é só a velocidade. A volta fica
guardada em `corridas/` e a AI melhora-a por etapas: primeiro os pedais no traçado do condutor, depois o
traçado com o A* (`f1.tracar`, o mesmo `planeador.pesquisar` da grelha) num corredor cada vez mais estreito
à volta da linha anterior. Depois uma AI 2 (`f1.competir`) tenta bater o tempo da AI 3, sem ver a rota dela: em cada ronda tenta
quatro estratégias a partir da sua melhor volta (aprender com as travagens da volta anterior com duas folgas,
ou depois de um A* em toda a largura da pista com duas rigidezes) e fica com a mais rápida, até bater a AI 3
ou deixar de melhorar. Com as voltas gravadas bate a AI 3 em duas de cinco (23,60 e 23,87 s contra 24,02). A AI 3 (`f1.explorar`) não conhece a pista nem a tua volta:
na primeira volta descobre a pista só com o que vê à frente (A* nos 150 m seguintes, a replanear a cada
30 m) e depois aprende com as travagens das suas próprias voltas (31,7 s → 24,0 s na pista do jogo). Corre
contigo, a verde-azulado, como fantasma; o painel mostra quanto estás atrás dela. O teu recorde em
`corridas/` também corre contigo, transparente, e no fim de cada um dos 3 setores aparece o tempo contra
o recorde e contra a AI 3 (a verde se bateste o recorde nesse setor). No fim mostra onde
se perdeu tempo contra a AI mais rápida, curva a curva, e repete as quatro voltas. No fim, a primeira rota planeada por cada AI fica a tracejado e o resumo
mostra quanto cada uma melhorou; todas as etapas (tempos e rotas) ficam em `corridas/ai/`.
A AI 4 (`f1.melhorar(..., relva=True)`) é igual à AI, mas pode passar pela relva, até 1 m da barreira, a
43 km/h como tu; parte da mesma rota que a AI e cada etapa só fica se a volta melhorar, por isso só vai
à relva onde compensa.
No fim, espaço salta as etapas para a repetição e as teclas 1 a 6 mostram ou escondem cada rota (tu, AI,
AI 2, AI 3, AI 4, primeiras rotas). As quatro estratégias da AI 2 e a AI 4 correm em paralelo, noutros
processos (`concurrent.futures`), por isso a análise leva cerca de 18 s.
Opções: `python pilotar.py [circuito] [escala_de_tempo] [tamanho] [largura]` (por omissão `Spielberg 0.8 0.3 2.5`).

Uso como módulo:

```python
from planeador import carregar_cenario, astar, dijkstra, euclidiana

cenario = carregar_cenario("cenarios/B.txt")
r = astar(cenario, direcoes=8, h=euclidiana)  # w=2 para uma heurística não admissível
print(r.custo, r.expandidos, r.tempo, r.caminho)
```

## Ficheiros

- `planeador.py`: leitura dos cenários, movimentos, heurísticas, Dijkstra e A*.
- `visualizacao.py`: mapa, nós explorados e caminho.
- `corrida.py`: carrinho conduzido pelo utilizador e melhoria da corrida por etapas.
- `f1.py`: circuito real, modelo simplificado do carro, traçado com A* e análise da volta.
- `pilotar.py`: F1 conduzido pelo utilizador, etapas de melhoria e repetição das duas voltas.
- `importar_pista.py`: converte um circuito público num cenário.
- `gerar_cenarios.py`: gerador dos cenários do grupo.
- `experiencias.ipynb`: experiências, tabelas e gráficos; os valores ficam em `resultados/` e as figuras em `figuras/`.
- `demo/index.html`: página da apresentação: a pesquisa passo a passo, a repetição da corrida com as AIs, as etapas de cada AI, onde se perde tempo, o código real e as figuras. `python demo/exportar.py [volta ...]` prepara os dados da corrida (`demo/f1.json`).
- `test_planeador.py`, `test_f1.py`: validação.
- `cenarios/`: cenários em texto (A, B e C são os do Anexo A; os restantes são do grupo).
- `corridas/`: corridas e voltas conduzidas (`.txt` na grelha, `.csv` no F1).
- `circuitos/`: circuitos usados pelo F1, guardados localmente.

## Dados

`cenarios/pista.txt` (13×30, a pista da corrida em grelha) foi desenhado à mão.
`cenarios/monza.txt` deriva da linha central da [TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database)
(LGPL-3.0), com células de 25 m e a largura da pista aumentada para ser conduzível: é um esquema, não uma medição.
Os circuitos em `circuitos/` (linha central e larguras) vêm da mesma base, exceto `Ilustrada.csv`, traçado a
partir de uma ilustração do Freepik (freepik.com), a 0,6 m por píxel, para testar as AIs numa pista que nenhuma conhecia. No F1, Spielberg é encolhido para
30% e alargado 2,5 vezes, e as curvas mais apertadas são suavizadas para a pista não se dobrar sobre si própria.
O modelo do carro (aderência, aceleração e travagem constantes, sem aerodinâmica) é uma aproximação do grupo.
