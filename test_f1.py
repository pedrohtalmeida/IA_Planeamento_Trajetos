"""Validação do modelo F1 e da AI que melhora a volta. Executar com: python test_f1.py"""
import math
import sys

import numpy as np

from f1 import (A_LAT, Carro, V_FORA, V_MAX, analisar, carregar_pista, com_barreiras, competir, condutor_simulado,
                explorar, geometria, limites, na_relva, perfil_da_rota, linha_da_volta, melhorar, perfil, pontos, tracar)


def test_circulo():
    # Num círculo de raio R a velocidade é a do limite de aderência, sqrt(a·R), em toda a volta.
    r = 100
    angulos = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    velocidade, tempo = perfil(np.column_stack([r * np.cos(angulos), r * np.sin(angulos)]))
    assert np.allclose(velocidade, math.sqrt(A_LAT * r))
    assert math.isclose(tempo, 2 * math.pi * r / math.sqrt(A_LAT * r), rel_tol=1e-3)


def test_trava_antes_da_curva():
    # Reta de 1 km seguida de uma curva lenta: a velocidade tem de descer antes da curva, não nela.
    pista = carregar_pista("Norisring")
    velocidade, _ = perfil(pontos(pista, np.zeros(len(pista.centro))))
    apice = int(np.argmin(velocidade))
    assert velocidade[apice - 10] > velocidade[apice] and velocidade.max() <= V_MAX


def test_geometria_de_um_gancho():
    # Pista circular percorrida no sentido anti-horário: meia volta = curva à esquerda de 180° com o raio do círculo.
    r, n = 50, 200
    angulos = np.linspace(0, 2 * np.pi, n, endpoint=False)
    centro = np.column_stack([r * np.cos(angulos), r * np.sin(angulos)])
    normal = -centro / r  # para a esquerda de quem anda no sentido anti-horário
    import f1
    passo_original, f1.DS = f1.DS, 2 * np.pi * r / n
    try:
        tipo, angulo, raio, sentido = geometria(f1.Pista("círculo", centro, normal, np.ones(n), np.ones(n)), list(range(n // 2)))
    finally:
        f1.DS = passo_original
    assert tipo == "esquerda" and sentido == 1 and abs(angulo - 180) < 3 and abs(raio - r) < 1


def test_barreira_intransponivel():
    # A fundo e sem virar: o carro tem de bater na barreira da primeira curva e nunca a atravessar.
    pista = com_barreiras(carregar_pista("Spielberg", 0.3, 2.5))
    carro, tocou = Carro(pista), False
    for _ in range(600):
        carro.passo(0.05, True, False, 0)
        tocou |= carro.encostado
        b = pista.barreira[carro.estacao]
        desvio = float(np.dot([carro.x, carro.y] - pista.centro[carro.estacao], pista.normal[carro.estacao]))
        assert np.isnan(b) or desvio * np.sign(b) <= abs(b) + 1e-6
    assert tocou


def test_raspar_conta_uma_vez():
    # Encostado à barreira com o volante contra ela: uma batida, não uma por quadro.
    pista = com_barreiras(carregar_pista("Spielberg", 0.3, 2.5))
    carro = Carro(pista)
    for k in range(400):
        carro.passo(0.03, True, False, 0 if k < 150 else 1)
    assert carro.batidas == 1 and carro.saidas == 1, (carro.batidas, carro.saidas)
    # No limite da pista, meio metro para fora e para dentro a cada quadro: uma saída só.
    carro = Carro(carregar_pista("Spielberg", 0.3, 2.5))
    for k in range(40):
        i = carro.estacao
        carro.x, carro.y = carro.pista.centro[i] + (carro.pista.esquerda[i] + (0.5 if k % 2 else -0.5)) * carro.pista.normal[i]
        carro.passo(0.03, False, False, 0)
    assert carro.saidas == 1, carro.saidas


def test_projecao_segue_junto_as_margens():
    # Andar colado a cada margem, curvas apertadas incluídas: a estação do carro acompanha sempre a pista.
    # Falhava quando a pista encolhida tinha curvas com raio menor do que meia largura.
    pista = com_barreiras(carregar_pista("Spielberg", 0.3, 2.5))
    n = len(pista.centro)
    for lado in (1, -1):
        carro = Carro(pista)
        alvo = lado * 0.9 * np.where(lado > 0, pista.esquerda, pista.direita)  # a projeção vai à estação mais próxima: ~0,5 m de folga
        inicio = carro.estacao
        for k in range(1, n):
            i, j = (inicio + k - 1) % n, (inicio + k) % n
            for f in np.linspace(0, 1, 5)[1:]:  # vários passos por estação, como na condução
                carro.x, carro.y = ((1 - f) * (pista.centro[i] + alvo[i] * pista.normal[i])
                                    + f * (pista.centro[j] + alvo[j] * pista.normal[j]))
                carro.v = 0.0
                carro.passo(0.01, False, False, 0)
            assert abs((carro.estacao - j + n // 2) % n - n // 2) <= 1, (lado, k, carro.estacao, j)
        assert carro.saidas == 0 and carro.batidas == 0


def test_relva_limita_logo():
    # A 300 km/h, um passo na relva deixa o carro logo a V_FORA: cortar uma curva pela relva não compensa.
    pista = carregar_pista("Spielberg", 0.3, 2.5)
    carro = Carro(pista)
    i = carro.estacao
    carro.x, carro.y = pista.centro[i] + (pista.esquerda[i] + 2) * pista.normal[i]
    carro.passo(0.01, False, False, 0)  # fica a saber que está fora
    carro.v = 300 / 3.6
    carro.passo(0.01, True, False, 0)
    assert carro.fora and carro.v <= V_FORA


def test_volta_a_pista_depois_da_relva():
    # Cortar 99 m pela relva até outra parte da pista: ao chegar lá o carro tem de voltar a estar em pista.
    pista = com_barreiras(carregar_pista("Spielberg", 0.3, 2.5))
    carro = Carro(pista)
    carro.estacao = 60
    for f in np.linspace(0, 1, 400):
        carro.x, carro.y = (1 - f) * pista.centro[60] + f * pista.centro[100]
        carro.v = 0
        carro.passo(0.001, False, False, 0)
    assert carro.saidas == 1 and not carro.fora


def test_volta_conta_depois_de_cortar_a_direito():
    # Cortar a direito da estação 56 para a 150 perdia o carro (ficava a seguir a estação 42) e a volta nunca acabava.
    pista = com_barreiras(carregar_pista("Spielberg", 0.3, 2.5))
    carro = Carro(pista)
    carro.estacao, carro.ultima = 56, (56, 56)
    for f in np.linspace(0, 1, 200):
        carro.x, carro.y = (1 - f) * pista.centro[56] + f * pista.centro[150]
        carro.v = 0
        carro.passo(0.002, False, False, 0)
    assert carro.estacao == 150 and carro.progresso == 150 and not carro.fora


def test_cronometro_exato_na_linha():
    # A 50 m/s pela linha central, a volta tem de durar comprimento / 50, seja qual for o passo: o cronómetro
    # desconta o que o carro andou para lá da linha dentro do passo em que a cruzou.
    pista = carregar_pista("Spielberg", 0.3, 2.5)
    n = len(pista.centro)
    c = np.vstack([pista.centro, pista.centro[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    for dt in (0.05, 0.013):
        carro, k = Carro(pista), 0
        while not carro.terminou:
            k += 1
            d = (s[n - 60] + 50 * dt * k) % s[-1]
            carro.x, carro.y, carro.v = np.interp(d, s, c[:, 0]), np.interp(d, s, c[:, 1]), 50.0
            carro.passo(dt, False, False, 0)
            carro.v = 50.0
        assert abs(carro.t - s[-1] / 50) < 1e-3, (dt, carro.t)  # antes errava até 0,016 s


def test_linha_da_volta_reconstroi_o_percurso():
    # Um percurso sempre a 3 m do centro, amostrado a cada ~2 m como no jogo e a começar a meio de uma estação:
    # a linha reconstruída tem de dar 3 m em todas as estações, também nas curvas apertadas de Spielberg.
    pista = carregar_pista("Spielberg", 0.3, 2.5)
    xy = pontos(pista, np.full(len(pista.centro), 3.0))
    xy = np.vstack([xy, xy[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    k = np.arange(1.0, s[-1] + 1.0, 2.0)  # passa a linha de partida no fim
    amostras = [(np.interp(x % s[-1], s, xy[:, 0]), np.interp(x % s[-1], s, xy[:, 1]), 50.0, x / 50) for x in k]
    alfa, _, _ = linha_da_volta(pista, amostras)
    assert np.allclose(alfa, 3.0, atol=0.15), np.abs(alfa - 3).max()


def test_linha_da_volta_depois_de_cortar_a_curva():
    # Pelo centro, mas a direito da estação 106 para a 134 (o corte da curva 3 pela relva): antes, as estações
    # seguintes ficavam com pontos de muito mais tarde, a centenas de metros, ou sem tempo.
    pista = carregar_pista("Spielberg", 0.3, 2.5)
    n = len(pista.centro)
    xy = np.vstack([pista.centro[:107], np.linspace(pista.centro[106], pista.centro[134], 20)[1:-1], pista.centro[134:],
                    pista.centro[:1]])
    xy = np.vstack([np.linspace(a, b, 4, endpoint=False) for a, b in zip(xy, xy[1:])] + [xy[-1:]])
    amostras = [(x, y, 50.0, k * 0.03) for k, (x, y) in enumerate(xy)]
    alfa, _, tempo = linha_da_volta(pista, amostras)
    fora = np.r_[0:106, 135:n]
    assert np.abs(alfa[fora]).max() < 0.5, np.abs(alfa[fora]).max()
    assert not np.isnan(tempo[fora]).any() and np.all(np.diff(tempo[fora]) > 0)


def test_tracado_astar_iguala_dijkstra():
    # Com w=0 a heurística não conta e o A* é o Dijkstra: mesmo custo ótimo, mais nós expandidos.
    pista = carregar_pista("Spielberg", 0.3, 2.5)
    referencia = np.zeros(len(pista.centro))
    _, astar = tracar(pista, referencia, 2.0)
    _, dijkstra = tracar(pista, referencia, 2.0, w=0)
    print(f"traçado: A* {astar.expandidos} nós, Dijkstra {dijkstra.expandidos} nós, custo {astar.custo:.3f}")
    assert math.isclose(astar.custo, dijkstra.custo, rel_tol=1e-9) and astar.expandidos <= dijkstra.expandidos
    # O mesmo com o teto de velocidade da AI 2: a heurística divide pelo teto e continua admissível.
    teto = perfil(pontos(pista, referencia))[0] * 1.05
    _, astar = tracar(pista, referencia, 2.0, teto=teto)
    _, dijkstra = tracar(pista, referencia, 2.0, teto=teto, w=0)
    print(f"com travagens: A* {astar.expandidos} nós, Dijkstra {dijkstra.expandidos} nós")
    assert math.isclose(astar.custo, dijkstra.custo, rel_tol=1e-9) and astar.expandidos <= dijkstra.expandidos


def test_ai_melhora_a_volta():
    pista = carregar_pista("Norisring")
    carro = condutor_simulado(pista)
    assert carro.terminou, "o piloto automático não completou a volta"
    alfa, _, _ = linha_da_volta(pista, carro.volta)
    etapas = melhorar(pista, alfa)
    tempos = [carro.t] + [e.tempo for e in etapas]
    print("volta", " → ".join(f"{t:.2f}" for t in tempos), "| saídas de pista:", carro.saidas)
    assert all(a >= b for a, b in zip(tempos, tempos[1:])), tempos  # nenhuma etapa piora
    assert tempos[-1] < tempos[1] < tempos[0]  # os pedais e o traçado ganham tempo
    baixo, alto = limites(pista)
    assert np.all((baixo - 1e-9 <= etapas[-1].alfa) & (etapas[-1].alfa <= alto + 1e-9))  # dentro da pista
    rivais = competir(pista, etapas[-1])
    print("AI 2", " → ".join(f"{e.tempo:.2f}" for e in rivais))
    assert rivais and all(a.tempo > b.tempo for a, b in zip(etapas[-1:] + rivais, rivais))  # a AI 2 bate a AI
    conselhos = analisar(pista, carro.volta, etapas)
    print(*conselhos[:3], sep="\n")
    assert conselhos and "perdeste" in conselhos[0]
    perdas = [float(c.split("perdeste ")[1].split(" s")[0].replace(",", ".")) for c in conselhos]
    assert sum(perdas) < carro.t - etapas[-1].tempo + 1, perdas  # as curvas não perdem mais do que a volta


def test_ai3_sem_volta_de_partida():
    # A AI 3 descobre a pista (só vê 150 m à frente) e aprende com as suas voltas: cada volta melhora e fica em pista.
    pista = com_barreiras(carregar_pista("Spielberg", 0.3, 2.5))
    etapas = explorar(pista)
    baixo, alto = limites(pista)
    assert all(e.tempo > f.tempo for e, f in zip(etapas, etapas[1:]))
    assert (etapas[-1].alfa >= baixo - 1e-9).all() and (etapas[-1].alfa <= alto + 1e-9).all()
    assert etapas[-1].tempo < 24.45, etapas[-1].tempo


def test_ai4_relva_limitada():
    # A AI 4 pode ir até 1 m da barreira, mas na relva fica a V_FORA; numa volta limpa não compensa e fica em pista.
    pista = com_barreiras(carregar_pista("Spielberg", 0.3, 2.5))
    baixo, alto = limites(pista, relva=True)
    assert (alto > pista.esquerda).all() and (baixo < -pista.direita).all()
    v, _ = perfil_da_rota(pista, np.where(np.arange(len(pista.centro)) < 10, alto, 0.0), relva=True)
    assert (v[:10] <= V_FORA + 1e-9).all()
    carro = condutor_simulado(pista, 0.8)
    ai4 = melhorar(pista, linha_da_volta(pista, carro.volta)[0], relva=True)
    assert all(a.tempo > b.tempo for a, b in zip(ai4, ai4[1:])) and not na_relva(pista, ai4[-1].alfa).any()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # a consola do Windows usa cp1252 por omissão
    for nome, teste in list(globals().items()):
        if nome.startswith("test_"):
            teste()
            print("ok", nome)
