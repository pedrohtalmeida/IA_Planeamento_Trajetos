"""Modelo simplificado de um F1 num circuito real, e a AI que melhora uma volta conduzida.

Circuitos: https://github.com/TUMFTM/racetrack-database (LGPL-3.0), linha central e larguras reais.
O modelo do carro é uma aproximação: aderência lateral constante, aceleração que cai com a velocidade,
travagem constante. Não tem aerodinâmica detalhada, transferência de carga, pneus nem caixa de velocidades.
"""
import math
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from typing import NamedTuple

import numpy as np

from planeador import pesquisar

URL = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/{}.csv"
PASTA = Path(__file__).parent / "circuitos"
DS = 5.0  # metros entre estações da pista
RIGIDEZ = 80.0  # peso da curvatura ao quadrado no custo do A* (s·m)
FOLGA = 1.1  # em `aprender`, quanto o A* pode passar a velocidade da volta anterior (1,05 dava 25,7 s contra 24,0)

# Carro: valores aproximados de um F1, não medidos.
V_MAX = 95.0  # m/s (342 km/h)
A_LAT = 40.0  # m/s² de aderência lateral (cerca de 4 g)
A_TRAVAGEM = 45.0  # m/s² (cerca de 4,5 g)
A_ACEL = 14.0  # m/s² parado; cai até 0 em V_MAX
MARGEM = 1.0  # metros entre o centro do carro e o limite da pista
V_FORA = 12.0  # m/s máximos fora de pista (relva), impostos logo: cortar uma curva pela relva não compensa
AFASTAMENTO = 5.0  # metros entre o limite da pista e a barreira
PERDA_BATIDA = 0.7  # fração da velocidade perdida ao bater na barreira
ESPERA = 1.0  # segundos longe da relva (ou da barreira) para o toque seguinte contar como novo
R_MIN = 8.0  # raio mínimo de viragem a baixa velocidade, em metros


class Pista(NamedTuple):
    nome: str
    centro: np.ndarray  # (n, 2) metros, uma estação a cada DS
    normal: np.ndarray  # (n, 2) vetor unitário para a esquerda
    esquerda: np.ndarray  # (n,) largura para a esquerda
    direita: np.ndarray  # (n,) largura para a direita
    barreira: np.ndarray = None  # (n,) desvio da barreira em cada estação (NaN = sem barreira)


class Etapa(NamedTuple):
    alfa: np.ndarray  # desvio da linha central em cada estação (positivo = esquerda)
    tempo: float
    velocidade: np.ndarray
    descricao: str
    banda: float = None  # corredor do A* nesta etapa (None na etapa dos pedais)


def carregar_pista(nome, tamanho=1.0, largura=1.0):
    """Lê o circuito da pasta local; na primeira vez descarrega-o.

    `tamanho` encolhe o desenho do circuito (0.4 = 40% do comprimento); `largura` multiplica a largura da pista.
    """
    ficheiro = PASTA / f"{nome}.csv"
    if not ficheiro.exists():
        PASTA.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL.format(nome), timeout=30) as resposta:
            ficheiro.write_bytes(resposta.read())
    dados = np.loadtxt(ficheiro, delimiter=",", comments="#")
    dados[:, :2] *= tamanho
    dados[:, 2:] *= largura

    def reamostrar(d):  # uma estação a cada DS metros
        fechada = np.vstack([d, d[:1]])
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(fechada[:, :2], axis=0).T))]
        return np.column_stack([np.interp(np.arange(0, s[-1], DS), s, fechada[:, k]) for k in range(4)])

    d = reamostrar(dados)
    # Encolher aperta as curvas: onde o raio fica menor do que a meia largura do lado de dentro, essa margem
    # dobra sobre si própria e o desvio lateral deixa de dizer onde o carro está. Suaviza-se a linha central
    # só nessas curvas, até o raio passar a meia largura.
    for _ in range(2000):
        kappa = curvatura(d[:, :2])
        dentro = np.where(kappa > 0, d[:, 3], d[:, 2])  # curva à esquerda: o lado de dentro é a esquerda
        excesso = np.abs(kappa) * dentro > 0.8
        if not excesso.any():
            break
        zona = np.convolve(np.r_[excesso[-5:], excesso, excesso[:5]], np.ones(11), "same")[5:-5] > 0
        media = (np.roll(d[:, :2], 1, axis=0) + 2 * d[:, :2] + np.roll(d[:, :2], -1, axis=0)) / 4
        d[zona, :2] = media[zona]
    d = reamostrar(d)
    centro, direita, esquerda = d[:, :2], d[:, 2], d[:, 3]
    tangente = np.roll(centro, -1, axis=0) - np.roll(centro, 1, axis=0)
    tangente /= np.linalg.norm(tangente, axis=1, keepdims=True)
    normal = np.column_stack([-tangente[:, 1], tangente[:, 0]])
    return Pista(nome, centro, normal, esquerda, direita)


def limites(pista, relva=False):
    """Desvio mínimo e máximo permitido em cada estação; com `relva`, até 1 m de onde fica a barreira."""
    extra = AFASTAMENTO if relva else 0.0
    return -(pista.direita + extra - MARGEM), pista.esquerda + extra - MARGEM


def na_relva(pista, alfa):
    """Estações onde a rota `alfa` passa fora da pista (na relva)."""
    return (alfa < -pista.direita) | (alfa > pista.esquerda)


def perfil_da_rota(pista, alfa, relva=False):
    """`perfil` da rota `alfa`; com `relva`, onde ela passa na relva a velocidade fica limitada a V_FORA."""
    return perfil(pontos(pista, alfa), np.where(na_relva(pista, alfa), V_FORA, V_MAX) if relva else None)


def pontos(pista, alfa):
    return pista.centro + alfa[:, None] * pista.normal


def curvatura(p):
    """Curvatura com sinal em cada ponto de uma linha fechada (círculo pelos três pontos)."""
    a, c = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
    u, v = p - a, c - p
    cruz = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    return 2 * cruz / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) * np.linalg.norm(c - a, axis=1))


def perfil(p, teto=None):
    """Velocidade em cada ponto de uma volta lançada e tempo de volta; `teto` limita a velocidade de cada ponto.

    O limite de cada ponto vem da aderência em curva; a passagem para a frente
    impõe a aceleração e a passagem para trás obriga a travar com antecedência.
    Começa no ponto mais lento, cuja velocidade já é a do limite.
    """
    ds = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    limite = np.minimum(V_MAX, np.sqrt(A_LAT / np.maximum(np.abs(curvatura(p)), 1e-9)))
    if teto is not None:
        limite = np.minimum(limite, teto)
    n, inicio = len(p), int(np.argmin(limite))
    ordem = [(inicio + i) % n for i in range(n)]
    lim, d = limite[ordem].tolist(), ds[ordem].tolist()
    v = lim[:]
    for i in range(n - 1):
        v[i + 1] = min(lim[i + 1], math.sqrt(v[i] ** 2 + 2 * A_ACEL * (1 - v[i] / V_MAX) * d[i]))
    for i in range(n - 1, 0, -1):
        seguinte = v[(i + 1) % n]
        v[i] = min(v[i], math.sqrt(seguinte ** 2 + 2 * A_TRAVAGEM * d[i]))
    velocidade = np.empty(n)
    velocidade[ordem] = v
    tempo = float(np.sum(2 * ds / (velocidade + np.roll(velocidade, -1))))
    return velocidade, tempo


def projetar(pista, xy, inicio=None, janela=3):
    """Estação mais próxima de um ponto e desvio lateral; procura perto de `inicio` se for dado.

    A janela pequena obriga a seguir a pista estação a estação, sem saltar para outra parte da pista que
    esteja perto (ver `Carro.passo` para quando o carro sai da pista).
    """
    n = len(pista.centro)
    indices = np.arange(n) if inicio is None else (inicio + np.arange(-janela, janela + 1)) % n
    i = int(indices[np.argmin(np.linalg.norm(pista.centro[indices] - xy, axis=1))])
    return i, float(np.dot(xy - pista.centro[i], pista.normal[i]))


class Carro:
    """Carro conduzido em tempo real, com os mesmos limites que `perfil` usa.

    Começa parado `antes` estações antes da linha de partida (volta lançada); a
    volta é cronometrada da primeira passagem pela linha até à seguinte.
    """

    def __init__(self, pista, antes=60):
        n = len(pista.centro)
        self.pista, self.estacao = pista, (n - antes) % n
        self.x, self.y = pista.centro[self.estacao]
        frente = pista.centro[(self.estacao + 1) % n] - pista.centro[self.estacao]
        self.rumo, self.v, self.volante = math.atan2(frente[1], frente[0]), 0.0, 0.0
        self.progresso = -antes  # estações desde a linha de partida
        self.t = None  # tempo de volta; None antes de cruzar a linha
        self.acabou = False  # cruzou a linha de chegada (em pista)
        self.volta = []  # amostras (x, y, v, t) da volta cronometrada
        self.fora, self.saidas, self.batidas, self.encostado = False, 0, 0, False
        self.ultima = (self.estacao, self.progresso)  # última estação em pista e o progresso lá
        self.na_pista = self.longe_da_barreira = math.inf  # segundos desde o último toque

    @property
    def terminou(self):
        return self.acabou

    def passo(self, dt, acelerar, travar, virar):
        """Avança `dt` segundos. `virar`: 1 para a esquerda, -1 para a direita, 0 a direito."""
        self.volante += float(np.clip(virar - self.volante, -(3 if virar else 5) * dt, (3 if virar else 5) * dt))
        if acelerar:
            self.v += A_ACEL * (1 - self.v / V_MAX) * dt
        if travar:
            self.v -= A_TRAVAGEM * dt
        if not acelerar and not travar:
            self.v -= 1.5 * dt  # rolar sem pedais
        if self.fora:
            self.v = min(self.v, V_FORA)
        self.v = min(max(self.v, 0.0), V_MAX)
        # O volante pede curvatura, mas nunca mais do que a aderência dá a esta velocidade.
        self.rumo += self.v * self.volante * min(1 / R_MIN, A_LAT / max(self.v, 1.0) ** 2) * dt
        self.x += self.v * math.cos(self.rumo) * dt
        self.y += self.v * math.sin(self.rumo) * dt

        n = len(self.pista.centro)
        xy = np.array([self.x, self.y])
        dentro = lambda i, d: -self.pista.direita[i] <= d <= self.pista.esquerda[i]
        estacao, desvio = projetar(self.pista, xy, self.estacao)
        if not dentro(estacao, desvio):
            # Fora das 3 estações vizinhas: o carro pode ter voltado à pista noutro sítio, por isso procura-se em toda a
            # pista (as partes mais próximas estão a 33 m, com relva no meio, não há ambiguidade). Se continua na
            # relva, segue-se a estação mais próxima até 20 à volta, só para a barreira e para uma estimativa da volta.
            estacao, desvio = projetar(self.pista, xy)
            if not dentro(estacao, desvio):
                estacao, desvio = projetar(self.pista, xy, self.estacao, janela=20)
        # O progresso conta-se sempre a partir da última estação em pista, por isso perder o carro na relva não estraga
        # a volta: ao voltar à pista acerta-se. Cortar caminho pela relva conta; a penalização é só a de V_FORA.
        i, progresso = self.ultima
        salto = (estacao - i + n // 2) % n - n // 2
        self.progresso = progresso + salto
        self.estacao = estacao
        b = np.nan if self.pista.barreira is None else self.pista.barreira[estacao]
        # Passou a barreira (False quando b é NaN). Mais de 10 m para lá não é uma batida: o carro cortou pela
        # relva e está noutra parte do mapa; puxá-lo para esta barreira seria teletransportá-lo.
        encostado = 0 < desvio * np.sign(b) - abs(b) < 10
        if encostado:
            # Intransponível: o carro volta para a barreira, fica alinhado com ela e perde velocidade.
            self.x, self.y = self.pista.centro[estacao] + (b - np.sign(b) * 0.1) * self.pista.normal[estacao]
            frente = self.pista.centro[(estacao + 1) % n] - self.pista.centro[estacao]
            self.rumo = math.atan2(frente[1], frente[0])
            # Raspar ao longo da barreira é uma só batida: só conta (e trava) depois de ESPERA s longe dela.
            if self.longe_da_barreira >= ESPERA:
                self.v *= 1 - PERDA_BATIDA
                self.batidas += 1
            self.longe_da_barreira = 0.0
        else:
            self.longe_da_barreira += dt
        self.encostado = encostado
        fora = not (-self.pista.direita[estacao] <= desvio <= self.pista.esquerda[estacao])
        if fora:
            if self.na_pista >= ESPERA:  # andar no limite, a entrar e sair, é uma só saída
                self.saidas += 1
            self.na_pista = 0.0
        else:
            self.na_pista += dt
            self.ultima = (estacao, self.progresso)
        self.fora = fora
        # Cronómetro na linha desenhada (a secção da estação 0): `alem` são os metros já percorridos para lá dela.
        # Desconta-se o que o carro andou depois de a cruzar dentro do último passo, por isso o tempo não depende de
        # `dt`. Só acaba em pista: na relva o progresso é uma estimativa, que se acerta ao voltar à pista.
        frente = self.pista.centro[1] - self.pista.centro[-1]
        alem = float(np.dot(np.array([self.x, self.y]) - self.pista.centro[0], frente / np.linalg.norm(frente)))
        depois = min(max(alem, 0.0), self.v * dt) / max(self.v, 1e-9)  # segundos desde que cruzou, neste passo
        if self.t is None and self.progresso >= 0 and alem >= 0:
            self.t = depois
        elif self.t is not None and not self.acabou:
            self.t += dt
            if self.progresso >= n and alem >= 0 and not fora:
                self.t -= depois
                self.acabou = True
        if self.t is not None:
            self.volta.append((self.x, self.y, self.v, self.t))


def linha_da_volta(pista, amostras):
    """Converte uma volta gravada (x, y, v, t) em desvio, velocidade e tempo por estação.

    Cada estação fica com o ponto onde o percurso cruza a sua secção (a reta pela estação, perpendicular à pista),
    interpolado entre as duas amostras de cada lado. Usar a primeira amostra que cai perto da estação punha-a até
    meia estação ao lado, e nas curvas apertadas, onde as estações de dentro ficam a 1 ou 2 m umas das outras,
    esse erro inventava curvas que o carro não fez.
    """
    n = len(pista.centro)
    frente = np.roll(pista.centro, -1, axis=0) - np.roll(pista.centro, 1, axis=0)
    frente /= np.linalg.norm(frente, axis=1)[:, None]
    alfa, velocidade, tempo = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    a = np.asarray(amostras, dtype=float)
    j, _ = projetar(pista, a[0, :2])
    feitas = 0
    for p0, p1 in zip(a, a[1:]):
        k, _ = projetar(pista, p1[:2], j, 40)
        if 4 <= (k - j) % n < 40:  # já está várias estações à frente sem lhes cruzar a secção: cortou pela relva
            j, feitas = k, feitas + (k - j) % n  # as saltadas ficam por preencher (interpoladas; tempo NaN)
        while feitas < n:
            d0, d1 = (float(np.dot(q[:2] - pista.centro[j], frente[j])) for q in (p0, p1))
            if d1 <= 0:
                break  # o segmento ainda não chegou à secção da estação j
            q = p0 + max(0.0, -d0 / (d1 - d0)) * (p1 - p0)  # d0 > 0 só se a primeira amostra já a passou
            alfa[j], velocidade[j], tempo[j] = float(np.dot(q[:2] - pista.centro[j], pista.normal[j])), q[2], q[3]
            j, feitas = (j + 1) % n, feitas + 1
    vistas = ~np.isnan(alfa)
    estacoes = np.arange(n)
    preencher = lambda valores: np.interp(estacoes, estacoes[vistas], valores[vistas], period=n)
    return preencher(alfa), preencher(velocidade), tempo


def fechar(alfa, estacoes=10):
    """Fecha a volta: a AI faz voltas lançadas, mas a tua começa e acaba em sítios diferentes da linha de partida.

    O salto entre o fim e o início (até 10 m numa estação de 5 m, um bico que obrigava a travar quase até parar)
    espalha-se pelas primeiras `estacoes` estações.
    """
    salto = alfa[0] - (2 * alfa[-1] - alfa[-2])  # o início contra o prolongamento do fim
    return alfa - salto * np.clip(1 - np.arange(len(alfa)) / estacoes, 0, None)


def suavizar(valores, largura):
    """Média móvel circular: tira os bicos que a interpolação deixa nos pontos de passagem."""
    nucleo = np.ones(largura) / largura
    return np.convolve(np.r_[valores[-largura:], valores, valores[:largura]], nucleo, mode="same")[largura:-largura]


def tracar(pista, referencia, banda, posicoes=9, rigidez=RIGIDEZ, teto=None, w=1, inicio=None, fim=None, relva=False):
    """Traçado com A* (planeador.pesquisar) num corredor de ±`banda` metros à volta de `referencia`.

    Em cada estação há `posicoes` posições laterais no corredor. Um nó é (estação, posição na estação
    anterior, posição nesta): as duas últimas posições dão a direção, e com a seguinte dão a curvatura κ.
    De uma estação para a seguinte só se muda uma posição para cada lado. O custo de uma aresta de
    comprimento d é d/v + rigidez·d·κ², com v = sqrt(A_LAT/κ) até `teto` (V_MAX em cada estação, se não for
    dado): o tempo à velocidade que a curva permite, mais uma penalização convexa da curvatura. Sem ela,
    como d/v só cresce com √κ, sai mais barato juntar a curva toda num bico do que fazer um arco. Este custo
    não tem travagens (o tempo real calcula-se depois com `perfil`); `teto` deixa pôr-lhas por fora (ver
    `competir`). A volta começa e acaba no meio do corredor.

    Heurística: soma, até ao fim, da menor distância possível entre cada estação e a seguinte, a dividir
    pelo teto dessa estação. Nenhuma aresta custa menos do que isso, por isso nunca sobrestima
    (admissível); e como é uma soma aresta a aresta, h(n) <= custo(n, n') + h(n') (consistente).

    `inicio` (nó) e `fim` (estação) limitam a pesquisa a um troço, para quem só vê parte da pista (`explorar`).
    Com `relva`, as posições podem ir até 1 m da barreira e as que ficam na relva têm teto V_FORA; a heurística
    continua a dividir pelo teto da estação, que é maior ou igual, por isso continua admissível.
    """
    n = len(pista.centro)
    baixo, alto = limites(pista, relva)
    teto = np.full(n, V_MAX) if teto is None else np.minimum(teto, V_MAX)
    grelha = np.clip(referencia[:, None] + np.linspace(-banda, banda, posicoes), baixo[:, None], alto[:, None])
    xy = pista.centro[:, None, :] + grelha[..., None] * pista.normal[:, None, :]
    fora = na_relva(pista, grelha.T).T if relva else np.zeros(grelha.shape, bool)
    p, limite = xy.tolist(), np.where(fora, np.minimum(teto[:, None], V_FORA), teto[:, None]).tolist()
    distancia = np.linalg.norm(np.roll(xy, -1, axis=0)[:, None, :, :] - xy[:, :, None, :], axis=3)
    falta = np.r_[np.cumsum((distancia.min(axis=(1, 2)) / teto)[::-1])[::-1], 0]  # falta[i]: de i até ao fim
    meio = posicoes // 2

    def sucessores(no):
        i, a, b = no
        p0, p1 = p[(i - 1) % n][a], p[i % n][b]
        for c in [meio] if i + 1 == n else range(max(0, b - 1), min(posicoes, b + 2)):
            p2 = p[(i + 1) % n][c]
            cruz = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
            kappa = 2 * abs(cruz) / max(math.dist(p0, p1) * math.dist(p1, p2) * math.dist(p0, p2), 1e-12)
            v = min(limite[i][b], math.sqrt(A_LAT / kappa)) if kappa > 0 else limite[i][b]
            d = math.dist(p1, p2)
            yield (i + 1, b, c), d / v + rigidez * d * kappa ** 2

    inicio, fim = inicio or (0, meio, meio), fim or n
    r = pesquisar(inicio, lambda no: no[0] == fim, sucessores, lambda no: falta[no[0]] - falta[fim], w)
    return np.array([grelha[i, b] for i, _, b in r.caminho[:-1]]), r


def afinar(pista, partida, bandas, repeticoes=3, rigidez=RIGIDEZ, folga=None, relva=False):
    """Etapas de traçado com A* a partir da etapa `partida`; devolve só as etapas que melhoraram.

    Cada etapa corre o A* (`tracar`) num corredor à volta da linha da etapa anterior, cada vez mais estreito
    e por isso com posições laterais mais finas; o último corredor repete-se enquanto melhorar, até
    `repeticoes` vezes. Uma etapa só fica se o tempo real da volta (`perfil`, com travagens) melhorar.
    Com `folga`, o A* limita a velocidade de cada estação à da etapa anterior × folga (ver `competir`).
    Com `relva`, em cada etapa faz o A* só em pista e com a relva (ver `tracar`) e fica com o mais rápido:
    só vai à relva quando ganha à melhor alternativa em pista.
    """
    alfa, velocidade, tempo = partida.alfa, partida.velocidade, partida.tempo
    etapas = []
    for banda in bandas[:-1] + bandas[-1:] * repeticoes:
        teto = None if folga is None else velocidade * folga
        candidatos = []
        for com_relva in (False, True) if relva else (False,):
            alfa_t, r = tracar(pista, alfa, banda, rigidez=rigidez, teto=teto, relva=com_relva)
            alfa_t = np.clip(alfa_t, *limites(pista, com_relva))
            candidatos.append((perfil_da_rota(pista, alfa_t, relva), alfa_t, r))
        (velocidade_t, tempo_t), alfa_t, r = min(candidatos, key=lambda c: c[0][1])
        if tempo_t < tempo - 1e-6:
            alfa, velocidade, tempo = alfa_t, velocidade_t, tempo_t
            o_que = "traçado com A*" if folga is None else "A* com as travagens da volta anterior"
            etapas.append(Etapa(alfa, tempo, velocidade, f"{o_que}, corredor de ±{decimal(banda, 1)} m: "
                                                         f"{r.expandidos} nós expandidos", banda))
        elif banda == bandas[-1]:
            break  # o corredor mais fino já não melhora
    return etapas


def melhorar(pista, alfa_inicial, bandas=(8.0, 4.0, 2.0, 1.0, 0.5), repeticoes=5, rigidez=RIGIDEZ, relva=False):
    """Melhora a volta por etapas: primeiro os pedais no teu traçado, depois o traçado com A* (`afinar`).

    Com `relva` é a AI 4: igual, mas pode passar pela relva (a V_FORA), como tu. Parte da mesma rota que a AI,
    dentro da pista, e cada etapa só fica se a volta melhorar: só vai à relva onde compensa.
    """
    baixo, alto = limites(pista)
    # Etapa de partida: o teu traçado, fechado, dentro da pista e sem o ruído do teclado, com os pedais no limite.
    # Cada etapa só procura num corredor à volta da anterior, por isso o fim depende do início: parte-se de três
    # suavizações do teu traçado e fica a que acabar mais rápida.
    tentativas = []
    for largura in (4, 8, 16):
        alfa = np.clip(suavizar(fechar(alfa_inicial), largura), baixo, alto)
        velocidade, tempo = perfil_da_rota(pista, alfa, relva)
        pedais = Etapa(alfa, tempo, velocidade, "pedais: o teu traçado, a travar e acelerar no limite")
        tentativas.append([pedais] + afinar(pista, pedais, bandas, repeticoes, rigidez, relva=relva))
    return min(tentativas, key=lambda etapas: etapas[-1].tempo)


def aprender(pista, partida, bandas=(8.0, 4.0, 2.0, 1.0, 0.5), voltas=6, folga=FOLGA, primeira=1):
    """Melhora uma volta com as suas próprias travagens, volta a volta.

    O custo de `tracar` não tem travagens: vê a velocidade que cada curva permite, mas não que é preciso
    travar antes dela. Aqui o A* limita a velocidade de cada estação à da volta anterior (com travagens)
    vezes `folga`, por isso procura ganhos onde se trava de facto. Cada volta é um ciclo de corredores do
    largo ao fino (`afinar`); a volta seguinte usa as travagens desta. Para quando uma volta ganha menos de
    0,01 s, ou ao fim de `voltas`. Devolve uma etapa por volta que melhorou, numeradas desde `primeira`.
    """
    etapas = [partida]
    while len(etapas) <= voltas:
        ciclo = afinar(pista, etapas[-1], bandas, repeticoes=5, folga=folga)
        if not ciclo:
            break
        etapas.append(ciclo[-1]._replace(descricao=f"volta {primeira + len(etapas) - 1}, corredores de ±{decimal(bandas[0], 0)} a "
                                                   f"±{decimal(bandas[-1], 1)} m com as travagens da volta anterior"))
        if ciclo[-1].tempo > etapas[-2].tempo - 0.01:
            break
    return etapas[1:]


def alargar(pista, etapa, rigidez):
    """A* em toda a largura da pista (25 posições, 1 m entre elas) à volta da linha de `etapa`."""
    baixo, alto = limites(pista)
    alfa, _ = tracar(pista, etapa.alfa, 12.0, posicoes=25, rigidez=rigidez)
    alfa = np.clip(alfa, baixo, alto)
    velocidade, tempo = perfil(pontos(pista, alfa))
    return Etapa(alfa, tempo, velocidade, "", 12.0)


# Estratégias da AI 2: (nome, folga, rigidez do A* em toda a largura antes de aprender, ou None para não o fazer).
ESTRATEGIAS = (("folga 1,1", 1.1, None), ("folga 1,15", 1.15, None),
               ("largura toda, rigidez 20", FOLGA, 20), ("largura toda, rigidez 80", FOLGA, 80))


def estrategia(pista, etapa, folga, rigidez):
    """Uma estratégia da AI 2 a partir de `etapa`; função de topo para poder correr noutro processo."""
    if rigidez is None:
        return aprender(pista, etapa, folga=folga)
    largo = alargar(pista, etapa, rigidez)
    return [largo._replace(descricao=f"A* em toda a largura da pista, rigidez {rigidez}")] + aprender(pista, largo, folga=folga)


def competir(pista, rival, alvo=None, rondas=6):
    """AI 2: parte da volta da AI (`rival`) e tenta bater o tempo `alvo` (o da AI 3), ronda a ronda.

    Cada procura (`aprender`) é local: acaba na melhor rota perto da de partida, e qual é a melhor depende de
    onde se começa. Por isso, em cada ronda, a AI 2 tenta as `ESTRATEGIAS` a partir da sua melhor volta e
    fica com a mais rápida: aprender com folga 1,1 e 1,15, e aprender depois de um A* em toda a largura da pista
    (`alargar`) com rigidez 20 e 80. As quatro correm em paralelo, uma por processo. Para quando bate o `alvo`
    ou uma ronda ganha menos de 0,01 s. Nunca vê a rota da AI 3, só o tempo a bater. Devolve as etapas da
    estratégia vencedora de cada ronda, da primeira rota que planeou (o A* em toda a largura, nas estratégias
    que o usam) até à última volta.
    """
    nomes, folgas, rigidezes = zip(*ESTRATEGIAS)
    etapas, melhor = [], rival
    with ProcessPoolExecutor(len(ESTRATEGIAS)) as processos:
        for ronda in range(1, rondas + 1):
            resultados = processos.map(estrategia, repeat(pista), repeat(melhor), folgas, rigidezes)
            tentativas = [(nome, lista) for nome, lista in zip(nomes, resultados) if lista]
            if not tentativas:
                break
            nome, lista = min(tentativas, key=lambda t: t[1][-1].tempo)
            if lista[-1].tempo > melhor.tempo - 0.01:
                break
            etapas += [e._replace(descricao=f"ronda {ronda} ({nome}), {e.descricao}") for e in lista]
            melhor = lista[-1]
            if alvo is not None and melhor.tempo < alvo:
                break  # já bate a AI 3
    return etapas


def explorar(pista, vista=30, avanco=6, posicoes=25, rigidez=RIGIDEZ):
    """AI 3: não conhece a pista nem a tua volta; descobre a pista enquanto conduz e depois aprende com as suas voltas.

    Volta de descoberta, com planeamento com horizonte: corre o A* (`tracar`) em toda a largura da pista, mas só
    nas `vista` estações seguintes (150 m), segue as primeiras `avanco` (30 m) e volta a planear com o que vê de
    lá. A velocidade é a de `perfil`: ver 150 m chega para travar a tempo, porque travar de V_MAX para 100 km/h
    leva cerca de 90 m. Depois aprende (`aprender`) com as travagens das suas próprias voltas.
    """
    n = len(pista.centro)
    baixo, alto = limites(pista)
    alfa, no, expandidos = [], None, 0
    while len(alfa) < n:
        fim = min(len(alfa) + vista, n)
        troco, r = tracar(pista, np.zeros(n), 12.0, posicoes, rigidez, inicio=no, fim=fim)
        expandidos += r.expandidos
        if fim == n:
            alfa.extend(troco)  # já vê a linha de chegada: segue o plano até ao fim
            break
        alfa.extend(troco[:avanco])
        no = r.caminho[avanco]
    alfa = np.clip(np.array(alfa), baixo, alto)
    velocidade, tempo = perfil(pontos(pista, alfa))
    descoberta = Etapa(alfa, tempo, velocidade, f"volta 1, descobre a pista: vê {vista * DS:.0f} m à frente e volta a "
                                                f"planear a cada {avanco * DS:.0f} m, {expandidos} nós expandidos", 12.0)
    return [descoberta] + aprender(pista, descoberta, primeira=2)


def curvas(pista, raio_maximo=200, angulo_minimo=20):
    """Curvas da pista: troços contíguos com raio abaixo de `raio_maximo`, sempre para o mesmo lado.

    Uma chicane fica em duas curvas, uma para cada lado; troços que viram menos
    de `angulo_minimo` graus não contam.
    """
    kappa = suavizar(curvatura(pista.centro), 6)
    lado = np.where(np.abs(kappa) > 1 / raio_maximo, np.sign(kappa), 0)
    n = len(lado)
    if not (lado == 0).any():
        return []
    inicio = int(np.argmin(np.abs(lado)))  # começa numa reta para não partir uma curva ao meio
    grupos, atual = [], []
    for j in range(n + 1):
        i = (inicio + j) % n
        if atual and (j == n or lado[i] != lado[atual[-1]]):
            grupos.append(atual)
            atual = []
        if j < n and lado[i] != 0:
            atual.append(i)
    return [g for g in grupos if abs(np.degrees(kappa[g].sum() * DS)) >= angulo_minimo]


def com_barreiras(pista):
    """Põe uma barreira por fora de cada curva, da entrada à saída, onde um carro rápido demais se despista."""
    barreira = np.full(len(pista.centro), np.nan)
    n = len(pista.centro)
    for grupo in curvas(pista):
        sentido = geometria(pista, grupo)[3]
        zona = np.arange(grupo[0] - 2, grupo[-1] + 5) % n  # prolonga-se um pouco depois da saída
        # Curva à esquerda: o exterior é a direita (desvio negativo), e vice-versa.
        barreira[zona] = -(pista.direita[zona] + AFASTAMENTO) if sentido > 0 else pista.esquerda[zona] + AFASTAMENTO
    return pista._replace(barreira=barreira)


def decimal(x, casas=2, sinal=False):
    """Número com vírgula decimal, como se escreve em português."""
    return f"{x:{'+' if sinal else ''}.{casas}f}".replace(".", ",")


def ponto_de_travagem(velocidade, apice, n):
    """Estação onde a velocidade começa a descer antes do ápice."""
    i = apice
    for _ in range(n // 4):
        anterior = (i - 1) % n
        if velocidade[anterior] <= velocidade[i] + 0.1:
            return i
        i = anterior
    return i


def geometria(pista, grupo):
    """Sentido, ângulo total (graus) e raio mínimo (m) de uma curva, pela linha central."""
    kappa = suavizar(curvatura(pista.centro), 6)[grupo]
    angulo = float(np.degrees(kappa.sum() * DS))
    raio = 1 / max(float(np.max(np.abs(kappa))), 1e-9)
    sentido = 1 if angulo > 0 else -1
    return ("esquerda" if sentido > 0 else "direita"), abs(angulo), raio, sentido


def comparar_linha(pista, grupo, sentido, alfa_tu, alfa_ai, apice):
    """Diferença entre a linha da AI e a tua à entrada, no ápice e à saída (em metros, 'por dentro' > 0)."""
    n = len(pista.centro)
    pontos_chave = (("entra", (grupo[0] - 4) % n), ("passa o ápice", apice), ("sai", (grupo[-1] + 4) % n))
    frases = []
    for verbo, i in pontos_chave:
        dentro = sentido * (alfa_ai[i] - alfa_tu[i])  # na curva à esquerda, por dentro é à esquerda
        if abs(dentro) >= 1.5:
            frases.append(f"{verbo} {abs(dentro):.0f} m mais por {'dentro' if dentro > 0 else 'fora'}")
    return ("a AI " + ", ".join(frases)) if frases else "a linha da AI é parecida com a tua"


def analisar(pista, volta, etapas):
    """Compara a volta gravada com a da AI, curva a curva; devolve frases ordenadas pelo tempo perdido."""
    n = len(pista.centro)
    alfa_tu, v_tu, t_tu = linha_da_volta(pista, volta)
    ai = etapas[-1]
    ds = np.linalg.norm(np.roll(pontos(pista, ai.alfa), -1, axis=0) - pontos(pista, ai.alfa), axis=1)
    t_ai = np.r_[0, np.cumsum(2 * ds / (ai.velocidade + np.roll(ai.velocidade, -1)))[:-1]]
    volta_tu, volta_ai = volta[-1][3], ai.tempo

    def setor(tempos, a, b, total):
        """Tempo de a até b; se o setor passa pela linha de partida, soma uma volta."""
        return tempos[b] - tempos[a] + (total if b < a else 0)

    frases = []
    for k, grupo in enumerate(curvas(pista), 1):
        apice = grupo[int(np.argmin(ai.velocidade[grupo]))]
        if ai.velocidade[apice] > 0.97 * V_MAX:
            continue  # curva feita a fundo: não há travagem nem linha a comparar
        a, b = (grupo[0] - 20) % n, (grupo[-1] + 20) % n  # de 100 m antes a 100 m depois da curva
        if np.isnan(t_tu[a]) or np.isnan(t_tu[b]):
            continue
        perdido = setor(t_tu, a, b, volta_tu) - setor(t_ai, a, b, volta_ai)
        min_tu = float(np.min(v_tu[grupo])) * 3.6
        min_ai = float(ai.velocidade[apice]) * 3.6
        diferenca = (ponto_de_travagem(v_tu, apice, n) - ponto_de_travagem(ai.velocidade, apice, n)) * DS
        travagem = "no mesmo sítio" if abs(diferenca) < 10 else (
            f"{abs(diferenca):.0f} m {'mais tarde' if diferenca > 0 else 'mais cedo'} do que a AI")
        tipo, angulo, raio, sentido = geometria(pista, grupo)
        zona = np.arange(grupo[0] - 4, grupo[-1] + 5) % n  # a curva, da travagem à saída
        fora = np.nan_to_num((alfa_tu[zona] > pista.esquerda[zona]) | (alfa_tu[zona] < -pista.direita[zona])).any()
        frases.append((perdido, f"Curva {k}, à {tipo}, {angulo:.0f}° com raio de {raio:.0f} m: "
                                f"perdeste {decimal(perdido)} s{'; saíste de pista' if fora else ''}; "
                                f"mínima {min_tu:.0f} km/h contra {min_ai:.0f} km/h da AI; "
                                f"travaste {travagem}; {comparar_linha(pista, grupo, sentido, alfa_tu, ai.alfa, apice)}"))
    return [f for _, f in sorted(frases, key=lambda x: -x[0])]


def condutor_simulado(pista, cautela=0.8, dt=0.05):
    """Segue a linha central a `cautela` da velocidade possível: um condutor pior do que a AI."""
    alvo, _ = perfil(pontos(pista, np.zeros(len(pista.centro))))
    carro, n = Carro(pista), len(pista.centro)
    while not carro.terminou and len(carro.volta) < 20000:
        frente = pista.centro[(carro.estacao + 6) % n] - [carro.x, carro.y]
        erro = (math.atan2(frente[1], frente[0]) - carro.rumo + math.pi) % (2 * math.pi) - math.pi
        v_alvo = cautela * alvo[(carro.estacao + 4) % n]
        carro.passo(dt, carro.v < v_alvo, carro.v > v_alvo + 2, float(np.clip(3 * erro, -1, 1)))
    return carro
