"""Desenha o mapa, os nós explorados e o caminho. Executar: python visualizacao.py [A|B|C]"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from planeador import astar, carregar_cenario, dijkstra, manhattan

COR_OBSTACULO = "#2b2f36"
COR_EXPLORADO = "#9cc4e8"
COR_CAMINHO = "#c2410c"


def desenhar_terreno(ax, cenario):
    # Terreno numa só escala de cinzentos: mais escuro = mais caro.
    terreno = np.array([[np.nan if c is None else c for c in linha] for linha in cenario.custos], float)
    cinzentos = plt.get_cmap("Greys").copy()
    cinzentos.set_bad(COR_OBSTACULO)
    ax.imshow(terreno, cmap=cinzentos, vmin=0, vmax=14)
    for texto, (l, c) in (("S", cenario.inicio), ("G", cenario.objetivo)):
        ax.text(c, l, texto, ha="center", va="center", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    return terreno


def desenhar(ax, cenario, resultado, titulo):
    terreno = desenhar_terreno(ax, cenario)
    explorados = np.full(terreno.shape, np.nan)
    for l, c in resultado.explorados:
        explorados[l, c] = 1
    ax.imshow(explorados, cmap=ListedColormap([COR_EXPLORADO]), alpha=0.75)

    if resultado.caminho:
        linhas, colunas = zip(*resultado.caminho)
        ax.plot(colunas, linhas, color=COR_CAMINHO, linewidth=2)

    custo = f"custo {resultado.custo:.2f}" if resultado.caminho else "sem caminho"
    ax.set_title(f"{titulo}\n{custo}, {resultado.expandidos} nós expandidos", fontsize=10)


def comparar(cenario, direcoes=4):
    """Dijkstra e A* (Manhattan) lado a lado, com uma legenda comum."""
    figura, eixos = plt.subplots(1, 2, figsize=(9, 4.5), layout="constrained")
    desenhar(eixos[0], cenario, dijkstra(cenario, direcoes), "Dijkstra")
    desenhar(eixos[1], cenario, astar(cenario, direcoes, manhattan), "A* (Manhattan)")
    legenda = [Patch(color=COR_EXPLORADO, label="Explorado"), Patch(color=COR_CAMINHO, label="Caminho"),
               Patch(color=COR_OBSTACULO, label="Obstáculo")]
    figura.legend(handles=legenda, loc="outside lower center", ncols=3, frameon=False)
    return figura


if __name__ == "__main__":
    nome = sys.argv[1] if len(sys.argv) > 1 else "A"
    pasta = Path(__file__).parent
    destino = pasta / "figuras"
    destino.mkdir(exist_ok=True)
    comparar(carregar_cenario(pasta / "cenarios" / f"{nome}.txt")).savefig(destino / f"{nome}.png", dpi=150)
