"""Converte um circuito público num cenário. Executar: python importar_pista.py Spielberg [celula_m]

Dados: https://github.com/TUMFTM/racetrack-database (LGPL-3.0), com a linha central do circuito.
A pista fica mais larga do que a real (3 células) para ser conduzível: é um esquema, não uma medição.
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np

from planeador import carregar_cenario, dijkstra

URL = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/{}.csv"
PISTA, ESCAPATORIA = 1.5, 3  # meias-larguras, em células


def importar(nome, celula=25):
    with urllib.request.urlopen(URL.format(nome), timeout=30) as resposta:
        dados = np.loadtxt(resposta, delimiter=",", comments="#")

    # Linha central fechada, reamostrada de 5 em 5 m e convertida para células.
    fechada = np.vstack([dados[:, :2], dados[:1, :2]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(fechada, axis=0).T))]
    comprimento = s[-1]
    s_fino = np.arange(0, comprimento, 5)
    x = np.interp(s_fino, s, fechada[:, 0]) / celula
    y = np.interp(s_fino, s, fechada[:, 1]) / celula
    margem = ESCAPATORIA + 1
    colunas = x - x.min() + margem
    linhas = y.max() - y + margem  # nas imagens o y cresce para baixo
    altura, largura = int(linhas.max() + margem) + 1, int(colunas.max() + margem) + 1

    # Distância de cada célula à linha central, e ponto da volta mais próximo.
    l, c = np.mgrid[:altura, :largura]
    distancias = np.hypot(l[..., None] - linhas, c[..., None] - colunas)
    distancia = distancias.min(axis=2)
    volta = s_fino[distancias.argmin(axis=2)] / celula  # em células desde a meta

    grelha = np.full((altura, largura), "#")
    grelha[distancia <= ESCAPATORIA] = "5"
    grelha[distancia <= PISTA] = "."
    # Barreira atrás da meta: obriga a dar a volta em vez de chegar a G por trás.
    grelha[(volta > comprimento / celula - 3) & (distancia <= ESCAPATORIA)] = "#"

    def celula_da_volta(posicao):
        i = np.searchsorted(s_fino / celula, posicao)
        return round(float(linhas[i])), round(float(colunas[i]))

    grelha[celula_da_volta(2)] = "S"
    grelha[celula_da_volta(comprimento / celula - 6)] = "G"

    destino = Path(__file__).parent / "cenarios" / f"{nome.lower()}.txt"
    destino.write_text("".join("".join(linha) + "\n" for linha in grelha), encoding="utf-8")

    # Se houver atalho pela barreira ou entre troços próximos, o caminho fica muito curto.
    resultado = dijkstra(carregar_cenario(destino))
    passos = len(resultado.caminho) - 1 if resultado.caminho else 0
    print(f"{destino.name}: {altura}x{largura}, volta de {comprimento:.0f} m, ótimo {resultado.custo} em {passos} passos")
    if passos < 0.8 * comprimento / celula:
        destino.unlink()
        sys.exit("a pista tem um atalho: reduzir a célula (circuitos com pontes, como Suzuka, não dão)")


if __name__ == "__main__":
    importar(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 25)
