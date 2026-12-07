"""Validação do planeador. Executar com: python test_planeador.py"""
import math
import random
import sys
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

from planeador import (Cenario, SQRT2, astar, carregar_cenario, carregar_percurso, chebyshev,
                       custo_percurso, dijkstra, etapas_de_melhoria, euclidiana, manhattan, vizinhos)

PASTA = Path(__file__).parent
ADMISSIVEIS = {4: (manhattan, euclidiana, chebyshev), 8: (euclidiana, chebyshev)}
# Anexo A: custo ótimo por cenário e modelo de movimento.
ESPERADO = {"A": {4: 17, 8: 17}, "B": {4: 20, 8: 16 + 2 * SQRT2}, "C": {4: math.inf, 8: math.inf}}


def validar_caminho(cenario, resultado, direcoes):
    """Confirma que o caminho é legal e que o custo é o dos movimentos feitos."""
    assert resultado.caminho[0] == cenario.inicio and resultado.caminho[-1] == cenario.objetivo
    total = 0
    for a, b in zip(resultado.caminho, resultado.caminho[1:]):
        total += dict(vizinhos(cenario.custos, a, direcoes))[b]  # KeyError = movimento ilegal
    assert math.isclose(total, resultado.custo)


def test_anexo_a():
    for nome, custos in ESPERADO.items():
        cenario = carregar_cenario(PASTA / "cenarios" / f"{nome}.txt")
        for direcoes, esperado in custos.items():
            resultados = [dijkstra(cenario, direcoes)]
            resultados += [astar(cenario, direcoes, h) for h in ADMISSIVEIS[direcoes]]
            for r in resultados:
                assert math.isclose(r.custo, esperado), (nome, direcoes, r.custo)
                if esperado == math.inf:
                    assert r.caminho is None
                else:
                    validar_caminho(cenario, r, direcoes)


def test_sem_caminho_explora_regiao_de_s():
    cenario = carregar_cenario(PASTA / "cenarios" / "C.txt")
    assert dijkstra(cenario).expandidos == astar(cenario, 4, manhattan).expandidos == 6


def test_mapas_calculados_a_mao():
    # Em frente custa 5 + 1 = 6; contornar por baixo custa 1 + 1 + 1 + 1 = 4.
    assert dijkstra(Cenario([[1, 5, 1], [1, 1, 1]], (0, 0), (0, 2))).custo == 4
    # Início igual ao objetivo: custo zero.
    assert dijkstra(Cenario([[1]], (0, 0), (0, 0))).custo == 0
    # Em terreno unitário a diagonal custa √2 e ganha a dois passos ortogonais.
    assert math.isclose(dijkstra(Cenario([[1, 1], [1, 1]], (0, 0), (1, 1)), 8).custo, SQRT2)
    # Destino de custo 3: diagonal 3√2 ≈ 4,24 perde para 1 + 3 = 4.
    assert dijkstra(Cenario([[1, 1], [1, 3]], (0, 0), (1, 1)), 8).custo == 4


def test_nao_corta_esquinas():
    # A única passagem seria a diagonal entre dois obstáculos.
    assert dijkstra(Cenario([[1, None], [None, 1]], (0, 0), (1, 1)), 8).caminho is None
    # Basta uma ortogonal bloqueada para impedir a diagonal.
    assert dijkstra(Cenario([[1, None], [1, 1]], (0, 0), (1, 1)), 8).custo == 2


def test_astar_iguala_dijkstra_em_mapas_aleatorios():
    rng = random.Random(42)
    for _ in range(300):
        custos = [[None if rng.random() < 0.25 else rng.randint(1, 9) for _ in range(12)]
                  for _ in range(12)]
        custos[0][0] = custos[11][11] = 1
        cenario = Cenario(custos, (0, 0), (11, 11))
        for direcoes, heuristicas in ADMISSIVEIS.items():
            base = dijkstra(cenario, direcoes)
            for h in heuristicas:
                r = astar(cenario, direcoes, h)
                assert math.isclose(r.custo, base.custo), (direcoes, h.__name__)
                if r.caminho:
                    validar_caminho(cenario, r, direcoes)


def test_heuristica_nao_admissivel_nunca_melhora_o_otimo():
    cenario = carregar_cenario(PASTA / "cenarios" / "B.txt")
    otimo = dijkstra(cenario).custo
    for w in (1.5, 2, 5, 10):
        r = astar(cenario, 4, manhattan, w)
        assert r.custo >= otimo
        validar_caminho(cenario, r, 4)


def test_melhorar_corrida():
    cenario = carregar_cenario(PASTA / "cenarios" / "B.txt")
    # Corrida de exemplo que atravessa o 9 mais abaixo: 2 + 3 + 9 + 4 + 4 + 4 = 26.
    corrida = ([(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (3, 2), (3, 3), (3, 4), (2, 4), (1, 4), (0, 4)]
               + [(0, c) for c in range(5, 9)] + [(l, 8) for l in range(1, 5)])
    assert custo_percurso(cenario, corrida) == 26
    etapas = etapas_de_melhoria(cenario, corrida)
    custos = [26] + [e.custo for e in etapas]
    assert all(a > b for a, b in pairwise(custos)), custos  # cada etapa melhora
    assert custos[-1] == 20  # a última etapa chega ao ótimo
    assert "terreno caro" in etapas[0].motivo  # a primeira correção é contornar o 9
    assert [e.janela for e in etapas] == sorted(e.janela for e in etapas)  # do local para o global
    for e in etapas:
        assert math.isclose(custo_percurso(cenario, e.caminho), e.custo)
    assert etapas_de_melhoria(cenario, dijkstra(cenario).caminho) == []  # já ótima
    for invalida in (corrida[1:], corrida[:3] + corrida[5:]):  # não parte de S; salta células
        try:
            custo_percurso(cenario, invalida)
        except ValueError:
            continue
        raise AssertionError("aceitou uma corrida inválida")


def test_carrinho():
    import matplotlib
    matplotlib.use("Agg")
    from corrida import Corrida

    destino = PASTA / "_corrida.txt"
    c = Corrida(carregar_cenario(PASTA / "cenarios" / "B.txt"), destino)
    conduzir = lambda teclas: [c.tecla(SimpleNamespace(key=t)) for t in teclas]
    conduzir(["up", "left"])  # contra os limites do mapa: não se mexe
    assert c.percurso == [(0, 0)]
    conduzir(["right", "right", "down", "down", "down", "right", "right",
              "up", "up", "up"] + ["right"] * 4 + ["down"] * 4)
    try:
        assert c.custo == 26 and carregar_percurso(destino) == c.percurso
        assert c.etapas and c.etapas[-1].custo == 20
        while c.avancar():
            pass
        assert "20" in c.ax.get_title()  # termina a mostrar o custo final da AI
        conduzir(["down"])  # depois de chegar, as setas já não conduzem
        assert c.percurso[-1] == c.cenario.objetivo
        conduzir(["r"])
        assert c.percurso == [c.cenario.inicio] and c.etapas is None
    finally:
        destino.unlink()


def test_pista_premeia_quem_evita_o_terreno_caro():
    cenario = carregar_cenario(PASTA / "cenarios" / "pista.txt")
    r = dijkstra(cenario)
    assert r.caminho and r.custo >= len(r.caminho) - 1
    sem_custos = Cenario([[c and 1 for c in linha] for linha in cenario.custos],
                         cenario.inicio, cenario.objetivo)
    curto = dijkstra(sem_custos).caminho
    print("pista: custo ótimo", r.custo, "em", len(r.caminho) - 1, "passos; o caminho mais curto tem",
          len(curto) - 1, "passos e custa", custo_percurso(cenario, curto))
    assert custo_percurso(cenario, curto) > r.custo
    # Monza: a barreira na meta obriga a uma volta completa (5790 m em células de 25 m).
    assert dijkstra(carregar_cenario(PASTA / "cenarios" / "monza.txt")).custo >= 5790 / 25


def test_ficheiros_invalidos():
    ficheiro = PASTA / "_invalido.txt"
    for conteudo in ("S..\n..\nG..", "S.x\n..G", "...\n..G", "S.S\n..G"):
        ficheiro.write_text(conteudo, encoding="utf-8")
        try:
            carregar_cenario(ficheiro)
        except ValueError:
            continue
        finally:
            ficheiro.unlink()
        raise AssertionError(f"aceitou {conteudo!r}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # a consola do Windows usa cp1252 por omissão
    for nome, teste in list(globals().items()):
        if nome.startswith("test_"):
            teste()
            print("ok", nome)
    for nome in "ABC":
        cenario = carregar_cenario(PASTA / "cenarios" / f"{nome}.txt")
        print(nome, "expandidos: Dijkstra", dijkstra(cenario).expandidos,
              "| A* Manhattan", astar(cenario, 4, manhattan).expandidos)
