"""Conduz o carrinho com as setas; ao chegar a G, a AI analisa a corrida e melhora-a por etapas.

Executar: python corrida.py [cenario]    (por omissão: pista)
Teclas: setas para conduzir, r para recomeçar.
"""
import math
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

from planeador import carregar_cenario, dijkstra, etapas_de_melhoria, vizinhos
from visualizacao import COR_CAMINHO, desenhar_terreno

COR_AI = "#1d4ed8"
TECLAS = {"up": (-1, 0, "^"), "down": (1, 0, "v"), "left": (0, -1, "<"), "right": (0, 1, ">")}
AJUDA = "Setas para conduzir, r para recomeçar"


class Corrida:
    def __init__(self, cenario, destino):
        self.cenario, self.destino = cenario, destino
        self.otimo = dijkstra(cenario).custo
        self.figura, self.ax = plt.subplots(figsize=(11, 5.5), layout="constrained")
        desenhar_terreno(self.ax, cenario)
        for l, linha in enumerate(cenario.custos):
            for c, custo in enumerate(linha):
                if custo and custo > 1 and len(cenario.custos) < 30:  # em mapas grandes só o tom
                    self.ax.text(c, l, custo, ha="center", va="center", fontsize=8, color="#555555")
        (self.rasto,) = self.ax.plot([], [], color=COR_CAMINHO, linewidth=2, label="A tua corrida")
        (self.rasto_ai,) = self.ax.plot([], [], color=COR_AI, linewidth=2, label="Corrida da AI")
        (self.destaque,) = self.ax.plot([], [], color=COR_AI, linewidth=7, alpha=0.3,
                                        solid_capstyle="round", label="Troço melhorado nesta etapa")
        (self.carro,) = self.ax.plot([], [], ">", color="#111111", markersize=11)
        self.figura.legend(handles=[self.rasto, self.rasto_ai, self.destaque], loc="outside lower center",
                           ncols=3, frameon=False)
        self.temporizador = None
        self.figura.canvas.mpl_connect("key_press_event", self.tecla)
        self.recomecar()

    def recomecar(self):
        if self.temporizador:
            self.temporizador.stop()
        self.percurso = [self.cenario.inicio]
        self.custo = 0
        self.etapas = None
        self.rasto_ai.set_data([], [])
        self.destaque.set_data([], [])
        self.carro.set_marker(">")
        self.atualizar(self.rasto, self.percurso)
        self.ax.set_title(f"{AJUDA}\nCusto 0")
        self.figura.canvas.draw_idle()

    def atualizar(self, rasto, celulas):
        linhas, colunas = zip(*celulas)
        rasto.set_data(colunas, linhas)
        self.carro.set_data(colunas[-1:], linhas[-1:])

    def tecla(self, evento):
        if evento.key == "r":
            self.recomecar()
        elif evento.key in TECLAS and self.etapas is None:
            dl, dc, simbolo = TECLAS[evento.key]
            l, c = self.percurso[-1]
            movimentos = dict(vizinhos(self.cenario.custos, (l, c), 4))
            if (l + dl, c + dc) not in movimentos:
                return  # contra um obstáculo ou o limite do mapa: não sai do sítio
            self.percurso.append((l + dl, c + dc))
            self.custo += movimentos[l + dl, c + dc]
            self.carro.set_marker(simbolo)
            self.atualizar(self.rasto, self.percurso)
            self.ax.set_title(f"{AJUDA}\nCusto {self.custo}")
            if self.percurso[-1] == self.cenario.objetivo:
                self.terminar()
            self.figura.canvas.draw_idle()

    def terminar(self):
        self.destino.parent.mkdir(exist_ok=True)
        self.destino.write_text("".join(f"{l} {c}\n" for l, c in self.percurso), encoding="utf-8")
        self.ax.set_title("A AI está a analisar a tua corrida…")
        self.figura.canvas.draw()
        self.etapas = etapas_de_melhoria(self.cenario, self.percurso)

        # Quadros da animação: cada etapa fica uns instantes no ecrã, depois o carro da AI faz a volta final.
        print(f"A tua corrida: custo {self.custo}")
        self.quadros = []
        repete = max(4, min(12, 150 // max(1, len(self.etapas))))
        anterior = self.custo
        for k, e in enumerate(self.etapas, 1):
            texto = (f"Etapa {k}/{len(self.etapas)} (troços até {e.janela} movimentos): {e.motivo}\n"
                     f"custo {anterior:.0f} → {e.custo:.0f}")
            print(f"  etapa {k}, troços até {e.janela} movimentos: {e.motivo}: {anterior:.0f} → {e.custo:.0f}")
            self.quadros += [(e.caminho, e.trocos, texto)] * repete
            anterior = e.custo
        final = self.etapas[-1].caminho if self.etapas else self.percurso
        if self.etapas:
            ganho = 100 * (self.custo - anterior) / self.custo
            fim = f"Tu: {self.custo:.0f}  →  AI: {anterior:.0f} (-{ganho:.0f}%) em {len(self.etapas)} etapa{'s' if len(self.etapas) > 1 else ''}"
        else:
            fim = f"A tua corrida já é ótima: custo {self.custo:.0f}"
        self.quadros += [(final[:i], [], f"{fim}\nr para voltar a correr") for i in range(2, len(final) + 1)]

        self.indice = 0
        self.carro.set_marker("o")
        self.temporizador = self.figura.canvas.new_timer(interval=120)
        self.temporizador.add_callback(self.avancar)
        self.temporizador.start()

    def avancar(self):
        """Mostra o quadro seguinte; devolver False para o temporizador."""
        caminho, trocos, texto = self.quadros[self.indice]
        self.atualizar(self.rasto_ai, caminho)
        # Todos os troços da etapa numa só linha, separados por NaN para não se ligarem entre si.
        pontos = [p for troco in trocos for p in troco + [(math.nan, math.nan)]]
        self.destaque.set_data([c for _, c in pontos], [l for l, _ in pontos])
        self.ax.set_title(texto)
        self.figura.canvas.draw_idle()
        self.indice += 1
        return self.indice < len(self.quadros)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # a consola do Windows usa cp1252 por omissão
    for chave in plt.rcParams:
        if chave.startswith("keymap."):
            plt.rcParams[chave] = []  # as setas e o r são nossos, não da barra do matplotlib
    nome = sys.argv[1] if len(sys.argv) > 1 else "pista"
    pasta = Path(__file__).parent
    destino = pasta / "corridas" / f"{nome}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    corrida = Corrida(carregar_cenario(pasta / "cenarios" / f"{nome}.txt"), destino)
    plt.show()
