"""Gera os cenários do grupo com semente fixa. Executar: python gerar_cenarios.py"""
import random
from pathlib import Path

from planeador import Cenario, carregar_cenario, custo_percurso, dijkstra

SEMENTE = 2026
PASTA = Path(__file__).parent / "cenarios"


def labirinto(rng, n=51, aberturas=0.05):
    """Labirinto por pesquisa em profundidade, com algumas paredes abertas para criar ciclos."""
    grelha = [["#"] * n for _ in range(n)]
    pilha = [(1, 1)]
    grelha[1][1] = "."
    while pilha:
        l, c = pilha[-1]
        opcoes = [(l + dl, c + dc, l + dl // 2, c + dc // 2)
                  for dl, dc in ((-2, 0), (2, 0), (0, -2), (0, 2))
                  if 0 < l + dl < n - 1 and 0 < c + dc < n - 1 and grelha[l + dl][c + dc] == "#"]
        if not opcoes:
            pilha.pop()
            continue
        nl, nc, pl, pc = rng.choice(opcoes)
        grelha[pl][pc] = grelha[nl][nc] = "."
        pilha.append((nl, nc))
    for l in range(1, n - 1):
        for c in range(1, n - 1):
            separa = (grelha[l - 1][c] == grelha[l + 1][c] == ".") or (grelha[l][c - 1] == grelha[l][c + 1] == ".")
            if grelha[l][c] == "#" and separa and rng.random() < aberturas:
                grelha[l][c] = "."
    grelha[1][1], grelha[n - 2][n - 2] = "S", "G"
    return grelha


def aberto(rng, n=120, densidade=0.05):
    grelha = [["#" if rng.random() < densidade else "." for _ in range(n)] for _ in range(n)]
    grelha[0][0], grelha[n - 1][n - 1] = "S", "G"
    return grelha


def terrenos(rng, n=80, manchas=45):
    """Manchas circulares de terreno caro: a diagonal direta deixa de ser a mais barata."""
    grelha = [["."] * n for _ in range(n)]
    for _ in range(manchas):
        l0, c0, raio, custo = rng.randrange(n), rng.randrange(n), rng.randint(4, 11), rng.choice("359")
        for l in range(max(0, l0 - raio), min(n, l0 + raio + 1)):
            for c in range(max(0, c0 - raio), min(n, c0 + raio + 1)):
                if (l - l0) ** 2 + (c - c0) ** 2 <= raio ** 2:
                    grelha[l][c] = custo
    grelha[0][0], grelha[n - 1][n - 1] = "S", "G"
    return grelha


if __name__ == "__main__":
    rng = random.Random(SEMENTE)
    for gerador in (labirinto, aberto, terrenos):
        ficheiro = PASTA / f"{gerador.__name__}.txt"
        ficheiro.write_text("".join("".join(linha) + "\n" for linha in gerador(rng)), encoding="utf-8")
        cenario = carregar_cenario(ficheiro)
        r = dijkstra(cenario)
        assert r.caminho, f"{ficheiro.name} sem caminho: mudar a semente"
        print(ficheiro.name, f"{len(cenario.custos)}x{len(cenario.custos[0])}", "custo", r.custo, "passos", len(r.caminho) - 1)
    # Requisito 4.4: o caminho mais curto em passos não pode ser o de menor custo.
    cenario = carregar_cenario(PASTA / "terrenos.txt")
    unitario = Cenario([[1] * len(linha) for linha in cenario.custos], cenario.inicio, cenario.objetivo)
    curto = dijkstra(unitario).caminho
    print("terrenos: o mais curto em passos custa", custo_percurso(cenario, curto))
    assert custo_percurso(cenario, curto) > dijkstra(cenario).custo
