"""Planeador de trajetos em grelha 2D com Dijkstra e A* (Trabalho 2, IA 90498)."""
import heapq
import math
import time
from itertools import accumulate, count, pairwise
from typing import NamedTuple

SQRT2 = math.sqrt(2)
ORTOGONAIS = ((-1, 0), (1, 0), (0, -1), (0, 1))
DIAGONAIS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


class Cenario(NamedTuple):
    custos: list  # custos[linha][coluna] = custo de entrada; None = obstáculo
    inicio: tuple
    objetivo: tuple


class Resultado(NamedTuple):
    caminho: list  # lista de células de S a G; None se não existir caminho
    custo: float  # math.inf se não existir caminho
    expandidos: int  # expansões feitas (uma célula reaberta conta de novo)
    tempo: float  # segundos
    explorados: set  # células expandidas, para a visualização


def carregar_cenario(ficheiro):
    """Lê um cenário no formato da secção 3.2 do enunciado."""
    with open(ficheiro, encoding="utf-8") as f:
        linhas = [linha.strip() for linha in f if linha.strip()]
    if not linhas or any(len(linha) != len(linhas[0]) for linha in linhas):
        raise ValueError(f"{ficheiro}: a grelha tem de ser retangular e não vazia")

    custos, marcas = [], {}
    for l, linha in enumerate(linhas):
        custos.append([])
        for c, simbolo in enumerate(linha):
            if simbolo == "#":
                custos[l].append(None)
            elif simbolo in ".SG":
                custos[l].append(1)
                if simbolo != ".":
                    if simbolo in marcas:
                        raise ValueError(f"{ficheiro}: mais do que um {simbolo}")
                    marcas[simbolo] = (l, c)
            elif simbolo in "23456789":
                custos[l].append(int(simbolo))
            else:
                raise ValueError(f"{ficheiro}: símbolo inválido {simbolo!r}")
    if len(marcas) != 2:
        raise ValueError(f"{ficheiro}: falta S ou G")
    return Cenario(custos, marcas["S"], marcas["G"])


def vizinhos(custos, celula, direcoes):
    """Devolve (vizinho, custo do movimento) para 4 ou 8 direções."""
    def livre(l, c):
        return 0 <= l < len(custos) and 0 <= c < len(custos[0]) and custos[l][c] is not None

    l, c = celula
    for dl, dc in ORTOGONAIS:
        if livre(l + dl, c + dc):
            yield (l + dl, c + dc), custos[l + dl][c + dc]
    if direcoes == 8:
        for dl, dc in DIAGONAIS:
            # Só em diagonal se as duas ortogonais estiverem livres (não corta esquinas).
            if livre(l + dl, c + dc) and livre(l + dl, c) and livre(l, c + dc):
                yield (l + dl, c + dc), custos[l + dl][c + dc] * SQRT2


# Heurísticas. O custo mínimo de uma célula é 1, por isso a distância geométrica
# nunca sobrestima o custo restante quando o modelo de movimento a respeita.
def zero(a, b):
    return 0


def manhattan(a, b):
    """Admissível e consistente em 4 direções; em 8 sobrestima as diagonais."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidiana(a, b):
    """Admissível e consistente em 4 e 8 direções."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def chebyshev(a, b):
    """Admissível e consistente em 4 e 8 direções (cada passo reduz no máximo 1)."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def astar(cenario, direcoes=4, h=zero, w=1, maior_g=True):
    """A* com f = g + w*h. Com w > 1 a heurística deixa de ser admissível.

    Em f iguais sai primeiro o nó com maior g, o mais próximo do objetivo; com
    maior_g=False sai o que entrou primeiro. O caminho continua ótimo nos dois
    casos, mas em mapas uniformes há muitos empates e a diferença em nós é grande.
    """
    custos, inicio, objetivo = cenario
    return pesquisar(inicio, lambda no: no == objetivo, lambda no: vizinhos(custos, no, direcoes),
                     lambda no: h(no, objetivo), w, maior_g)


def pesquisar(inicio, e_objetivo, sucessores, h, w=1, maior_g=True):
    """O A* num grafo qualquer: `sucessores(no)` dá pares (vizinho, custo) e `h(no)` estima o custo até ao fim.

    A grelha usa-o através de `astar`; o traçado do F1 (f1.py) usa-o com outro grafo.
    """
    inicio_relogio = time.perf_counter()
    g = {inicio: 0}
    pai = {inicio: None}
    ordem = count()
    fronteira = [(w * h(inicio), 0, next(ordem), 0, inicio)]
    expandidos = 0
    explorados = set()

    while fronteira:
        _, _, _, g_atual, atual = heapq.heappop(fronteira)
        if g_atual > g[atual]:
            continue  # entrada obsoleta: já se encontrou um caminho melhor
        expandidos += 1
        explorados.add(atual)
        # O teste é feito ao retirar da fronteira, não ao gerar: só aqui g é ótimo.
        if e_objetivo(atual):
            custo, caminho = g[atual], []
            while atual is not None:
                caminho.append(atual)
                atual = pai[atual]
            tempo = time.perf_counter() - inicio_relogio
            return Resultado(caminho[::-1], custo, expandidos, tempo, explorados)
        for vizinho, custo in sucessores(atual):
            novo_g = g_atual + custo
            if novo_g < g.get(vizinho, math.inf):
                g[vizinho] = novo_g
                pai[vizinho] = atual
                f = novo_g + w * h(vizinho)
                heapq.heappush(fronteira, (f, -novo_g if maior_g else 0, next(ordem), novo_g, vizinho))

    tempo = time.perf_counter() - inicio_relogio
    return Resultado(None, math.inf, expandidos, tempo, explorados)


def dijkstra(cenario, direcoes=4):
    """Pesquisa de custo uniforme: é o A* com h = 0."""
    return astar(cenario, direcoes, zero)


def carregar_percurso(ficheiro):
    """Lê uma corrida: uma célula por linha, no formato 'linha coluna'."""
    with open(ficheiro, encoding="utf-8") as f:
        return [tuple(map(int, linha.split())) for linha in f if linha.strip()]


def custo_percurso(cenario, percurso, direcoes=4):
    """Custo de uma corrida; recusa movimentos que o modelo não permite."""
    if percurso[0] != cenario.inicio or percurso[-1] != cenario.objetivo:
        raise ValueError("a corrida tem de ir de S a G")
    total = 0
    for a, b in pairwise(percurso):
        movimentos = dict(vizinhos(cenario.custos, a, direcoes))
        if b not in movimentos:
            raise ValueError(f"movimento ilegal de {a} para {b}")
        total += movimentos[b]
    return total


class Etapa(NamedTuple):
    caminho: list  # corrida completa depois desta etapa
    custo: float
    trocos: list  # troços novos desta etapa, cada um uma lista de células
    janela: int  # tamanho máximo, em movimentos, dos troços substituídos
    motivo: str


def descrever(trocos, voltas, caras, passos):
    """Resumo de uma etapa, por exemplo '2 correções, evita 3 células de terreno caro'."""
    def n(quantidade, singular, plural):
        return f"{quantidade} {singular if quantidade == 1 else plural}"

    partes = [n(len(trocos), "correção", "correções")]
    if voltas:
        partes.append(f"elimina {n(voltas, 'volta', 'voltas')} para trás")
    if caras > 0:
        partes.append(f"evita {n(caras, 'célula', 'células')} de terreno caro")
    if passos > 0:
        partes.append(f"{n(passos, 'passo', 'passos')} a menos")
    return ", ".join(partes)


def etapas_de_melhoria(cenario, percurso, direcoes=4):
    """Melhora uma corrida por etapas, por pesquisa local com o A*.

    Uma etapa trabalha com troços de `janela` movimentos: avalia todos, substitui
    pelo caminho ótimo do A* os que poupam (os que mais poupam primeiro, sem
    sobreposições) e repete até nenhum desse tamanho melhorar. A etapa seguinte
    duplica a janela. Começa por correções locais e acaba no troço de S a G, por
    isso termina no ótimo global.
    """
    atual = list(percurso)
    custo = custo_percurso(cenario, atual, direcoes)
    etapas, janela = [], 4
    while True:
        trocos, voltas, caras, passos = [], 0, 0, 0
        while True:
            movimentos = [dict(vizinhos(cenario.custos, a, direcoes))[b] for a, b in pairwise(atual)]
            acumulado = [0, *accumulate(movimentos)]
            candidatos = []
            for i in range(max(1, len(atual) - janela)):
                j = min(i + janela, len(atual) - 1)
                troco = astar(Cenario(cenario.custos, atual[i], atual[j]), direcoes, euclidiana)
                poupanca = acumulado[j] - acumulado[i] - troco.custo
                if poupanca > 1e-9:
                    candidatos.append((poupanca, i, j, troco.caminho))
            if not candidatos:
                break
            escolhidos = []
            for candidato in sorted(candidatos, key=lambda x: -x[0]):
                if all(candidato[2] <= i or candidato[1] >= j for _, i, j, _ in escolhidos):
                    escolhidos.append(candidato)
            # Da direita para a esquerda, para os índices dos troços seguintes continuarem válidos.
            for poupanca, i, j, novo in sorted(escolhidos, key=lambda x: -x[1]):
                antigo = atual[i:j + 1]
                voltas += len(set(antigo)) < len(antigo)
                caras += (sum(cenario.custos[l][c] > 1 for l, c in antigo[1:])
                          - sum(cenario.custos[l][c] > 1 for l, c in novo[1:]))
                passos += len(antigo) - len(novo)
                trocos.append(novo)
                atual = atual[:i] + novo + atual[j + 1:]
                custo -= poupanca
        if trocos:
            # Só se destacam os troços que ficaram; outra correção da mesma etapa pode ter substituído parte de um.
            ficaram = [t for t in trocos if set(t) <= set(atual)]
            etapas.append(Etapa(atual, custo, ficaram, janela, descrever(trocos, voltas, caras, passos)))
        if janela >= len(atual) - 1:
            return etapas
        janela *= 2
