"""Pilota um F1 num circuito real; no fim a AI analisa a volta, melhora-a por etapas, uma AI 2 tenta
bater a AI, uma AI 3 descobre a pista sozinha e aprende volta a volta, e as três pilotam a sua versão.

Executar: python pilotar.py [circuito] [escala_de_tempo] [tamanho] [largura]    (por omissão: Spielberg 0.8 0.3 2.5)
O tamanho encolhe o desenho do circuito (0.3 = 30%) e a largura multiplica a largura real da pista.
A pista do jogo é Spielberg (a 30% e 2,5x mais larga); circuitos/ tem também o Norisring, usado na comparação.
Teclas: ↑ acelerar, ↓ travar, ← → virar, r recomeçar; no fim, espaço salta para a repetição e 1 a 6 mostram ou escondem cada rota.
"""
import csv
import sys
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from f1 import (PERDA_BATIDA, V_FORA, Carro, analisar, carregar_pista, com_barreiras, curvas, curvatura, decimal,
                competir, explorar, geometria, na_relva, linha_da_volta, melhorar, pontos, suavizar)
from visualizacao import COR_CAMINHO

COR_AI = "#1d4ed8"
COR_AI2 = "#7c3aed"
COR_AI3 = "#0d9488"
COR_AI4 = "#ca8a04"
AJUDA = "↑ acelerar   ↓ travar   ← → virar   r recomeçar"


# F1 visto de cima, em metros, com o nariz para +x: asa da frente, corpo, asa de trás, cockpit e 4 rodas.
F1_CORPO = [
    [(2.4, -1.0), (2.8, -1.0), (2.8, 1.0), (2.4, 1.0)],
    [(2.6, 0.12), (1.2, 0.25), (0.6, 0.45), (-0.4, 0.75), (-1.8, 0.6), (-2.5, 0.35),
     (-2.5, -0.35), (-1.8, -0.6), (-0.4, -0.75), (0.6, -0.45), (1.2, -0.25), (2.6, -0.12)],
    [(-2.8, -0.75), (-2.4, -0.75), (-2.4, 0.75), (-2.8, 0.75)],
]
F1_PRETO = [[(0.4, -0.2), (-0.3, -0.25), (-0.3, 0.25), (0.4, 0.2)]] + [
    [(x0, lado * y0), (x1, lado * y0), (x1, lado * 1.0), (x0, lado * 1.0)]
    for x0, x1, y0 in ((1.4, 2.1, 0.65), (-2.3, -1.5, 0.6)) for lado in (1, -1)]
AUMENTO = 4  # o carro é desenhado 4x maior do que o real para se ver com a pista toda no ecrã


def carro(ax, cor):
    """Desenho de um F1, para mover com `pousar`."""
    return ax.add_collection(PolyCollection([], facecolors=[cor] * 3 + ["#111111"] * 5, edgecolors="none", zorder=5))


def pousar(desenho, x, y, rumo):
    """Põe o desenho do carro em (x, y), virado para `rumo` (radianos)."""
    rotacao = AUMENTO * np.array([[np.cos(rumo), np.sin(rumo)], [-np.sin(rumo), np.cos(rumo)]])
    desenho.set_verts([np.array(p) @ rotacao + [x, y] for p in F1_CORPO + F1_PRETO])


def pose(t, tempos, xy):
    """Posição e rumo no instante t de um percurso amostrado em `tempos`."""
    x, y = (np.interp([t, t + 0.05], tempos, xy[:, k]) for k in (0, 1))
    return x[0], y[0], np.arctan2(y[1] - y[0], x[1] - x[0])


def tempo_de_volta(segundos):
    return f"{int(segundos // 60)}:{segundos % 60:06.3f}".replace(".", ",")


class Pilotagem:
    def __init__(self, pista, escala):
        self.pista, self.escala = pista, escala
        self.figura, self.ax = plt.subplots(figsize=(12, 7), layout="constrained")
        self.figura.canvas.manager.set_window_title(f"F1 — {pista.nome}")
        esquerda = pontos(pista, pista.esquerda)
        direita = pontos(pista, -pista.direita)
        quads = [[esquerda[i], esquerda[i - 1], direita[i - 1], direita[i]] for i in range(len(pista.centro))]
        # Contorno: a pista mais grossa e escura por baixo; assim as margens que se dobram nos ganchos ficam tapadas.
        self.ax.add_collection(PolyCollection(quads, facecolor="#52514e", edgecolor="#52514e", linewidth=3))
        self.ax.add_collection(PolyCollection(quads, facecolor="#d4d4d0", edgecolor="#d4d4d0", linewidth=0.5))
        self.ax.plot([esquerda[0, 0], direita[0, 0]], [esquerda[0, 1], direita[0, 1]], color="#111111", linewidth=3)
        # Barreiras: vermelho e branco, como as proteções de pneus.
        # Cada lado à parte, para não se ligarem através da pista; NaN interrompe a linha entre barreiras.
        for lado in (pista.barreira > 0, pista.barreira < 0):
            barreira = pista.centro + np.where(lado, pista.barreira, np.nan)[:, None] * pista.normal
            self.ax.plot(*barreira.T, color="#dc2626", linewidth=4, solid_capstyle="butt")
            self.ax.plot(*barreira.T, color="white", linewidth=4, linestyle=(0, (1.5, 1.5)))
        # Legenda das penalizações; add_artist para não ser substituída pela legenda das voltas.
        self.ax.add_artist(self.ax.legend(handles=[
            Patch(facecolor="#7aa36b", edgecolor="#52514e", label=f"Relva: no máximo {V_FORA * 3.6:.0f} km/h"),
            Line2D([], [], color="#dc2626", linewidth=4, label=f"Barreira: intransponível, perdes {PERDA_BATIDA:.0%} da velocidade"),
        ], title="Penalizações", loc="lower right", fontsize=9))
        # Número de cada curva, por fora do ponto mais apertado, para seguir os conselhos "Curva k" no mapa.
        kappa = np.abs(suavizar(curvatura(pista.centro), 6))
        for k, grupo in enumerate(curvas(pista), 1):
            meio = grupo[int(np.argmax(kappa[grupo]))]
            sentido = geometria(pista, grupo)[3]  # +1 esquerda: o exterior fica à direita, contra a normal
            x, y = pista.centro[meio] - sentido * pista.normal[meio] * 30
            self.ax.text(x, y, k, ha="center", va="center", fontsize=9, weight="bold", color="white",
                         bbox=dict(boxstyle="circle", facecolor="#111111", edgecolor="none"))
        self.ax.set_aspect("equal")
        self.ax.set_xlim(pista.centro[:, 0].min() - 70, pista.centro[:, 0].max() + 70)
        self.ax.set_ylim(pista.centro[:, 1].min() - 70, pista.centro[:, 1].max() + 70)
        self.ax.set_facecolor("#7aa36b")  # relva
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        (self.rasto,) = self.ax.plot([], [], color=COR_CAMINHO, linewidth=1.5, label="1  A tua volta")
        (self.linha_ai,) = self.ax.plot([], [], color=COR_AI, linewidth=3, label="2  Volta da AI")
        (self.linha_ai2,) = self.ax.plot([], [], color=COR_AI2, linewidth=1.5, label="3  AI 2, tenta bater a AI 3")
        (self.linha_ai3,) = self.ax.plot([], [], color=COR_AI3, linewidth=1.5, label="4  AI 3, descobre a pista")
        (self.linha_ai4,) = self.ax.plot([], [], color=COR_AI4, linewidth=1.5, label="5  AI 4, como a AI mas pode ir pela relva")
        # Primeira rota planeada por cada AI, a tracejado no fim, para se ver quanto cada uma melhorou.
        self.primeiras = [self.ax.plot([], [], color=c, linewidth=1.2, linestyle="--", visible=False)[0]
                          for c in (COR_AI, COR_AI2, COR_AI3, COR_AI4)]
        self.carro_tu, self.carro_ai, self.carro_ai2, self.carro_ai3, self.carro_ai4 = (
            carro(self.ax, c) for c in (COR_CAMINHO, COR_AI, COR_AI2, COR_AI3, COR_AI4))
        # No fim, cada tecla mostra ou esconde uma rota e o seu carro (6: as primeiras rotas a tracejado).
        self.filtros = {"1": (self.rasto, self.carro_tu), "2": (self.linha_ai, self.carro_ai, self.primeiras[0]),
                        "3": (self.linha_ai2, self.carro_ai2, self.primeiras[1]),
                        "4": (self.linha_ai3, self.carro_ai3, self.primeiras[2]),
                        "5": (self.linha_ai4, self.carro_ai4, self.primeiras[3]), "6": tuple(self.primeiras)}
        # A AI 3 não depende da tua volta: calcula-se ao abrir e corre contigo, como fantasma, em todas as voltas.
        print("A AI 3 está a descobrir a pista (uns segundos)…")
        self.exploradas = explorar(pista)
        self.fantasma = self.volta_ai(self.exploradas[-1])  # (tempos, posições) da volta da AI 3
        # O teu recorde em corridas/, como fantasma transparente; e os tempos por setor, contra ele e contra a AI 3.
        self.carro_recorde = carro(self.ax, COR_CAMINHO)
        self.carro_recorde.set_alpha(0.35)
        self.recorde = self.ler_recorde()
        self.textos_setores = [self.ax.text(0.01, 0.02 + 0.05 * (2 - k), "", transform=self.ax.transAxes, va="bottom",
                                            fontsize=11, family="monospace",
                                            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none")) for k in range(3)]
        self.painel = self.ax.text(0.01, 0.98, "", transform=self.ax.transAxes, va="top", fontsize=12,
                                   family="monospace", bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
        # Blitting: a pista desenha-se uma vez (o fundo) e em cada quadro só se redesenham os `animados`.
        self.animados, self.fundo = (), None
        self.figura.canvas.mpl_connect("draw_event", self.guardar_fundo)
        self.teclas = set()
        self.figura.canvas.mpl_connect("key_press_event", lambda e: self.tecla(e.key, True))
        self.figura.canvas.mpl_connect("key_release_event", lambda e: self.tecla(e.key, False))
        self.temporizador = self.figura.canvas.new_timer(interval=33)
        self.temporizador.add_callback(self.quadro)
        self.recomecar()
        self.temporizador.start()

    def recomecar(self):
        self.carro = Carro(self.pista)
        self.estado, self.relogio = "conduzir", time.perf_counter()
        for linha in (self.rasto, self.linha_ai, self.linha_ai2, self.linha_ai3, self.linha_ai4, *self.primeiras):
            linha.set_data([], [])
        for grupo in self.filtros.values():
            for artista in grupo:
                artista.set_visible(artista not in self.primeiras)
        self.carro_ai.set_verts([])
        self.carro_ai2.set_verts([])
        self.carro_ai3.set_verts([])
        self.carro_ai4.set_verts([])
        self.ax.set_xlabel("")
        self.ax.legend().remove() if self.ax.get_legend() else None
        self.ax.set_title(AJUDA)
        pousar(self.carro_ai3, *pose(0.0, *self.fantasma))  # à espera na linha de partida
        if self.recorde:
            pousar(self.carro_recorde, *pose(0.0, self.recorde[2][:, 3], self.recorde[2][:, :2]))
        self.setores = []  # tempo de cada setor já feito
        for texto in self.textos_setores:
            texto.set_text("")
        self.animar(self.rasto, self.carro_tu, self.carro_recorde, self.carro_ai3, self.painel, *self.textos_setores)

    def ler_recorde(self):
        """A tua volta mais rápida em corridas/ nesta pista, ou None (ver `recorde_de`)."""
        voltas = [np.loadtxt(f, delimiter=",", ndmin=2)
                  for f in (Path(__file__).parent / "corridas").glob(f"{self.pista.nome}_*.csv")]
        return self.recorde_de(min(voltas, key=lambda v: v[-1, 3])) if voltas else None

    def recorde_de(self, volta):
        """(tempo da volta, tempo de passagem em cada estação e na chegada, amostras x, y, v, t)."""
        n = len(self.pista.centro)
        tempos = linha_da_volta(self.pista, [tuple(a) for a in volta])[2]
        vistas = ~np.isnan(tempos)  # estações que um corte pela relva saltou: interpola-se
        tempos = np.interp(np.arange(n), np.flatnonzero(vistas), tempos[vistas])
        return volta[-1, 3], np.r_[tempos, volta[-1, 3]], np.asarray(volta)

    def fechar_setor(self, k, c):
        """Mostra o tempo do setor k (1 a 3) contra o teu recorde e contra a AI 3."""
        n = len(self.pista.centro)
        a, b = round((k - 1) * n / 3), round(k * n / 3)
        tempo = c.t - sum(self.setores)
        self.setores.append(tempo)
        linha = f"S{k} {decimal(tempo)} s"
        cor = "#111111"
        if self.recorde:
            diferenca = tempo - (self.recorde[1][b] - self.recorde[1][a])
            linha += f"   recorde {decimal(diferenca, sinal=True)}"
            cor = "#15803d" if diferenca < 0 else "#b91c1c"
        tempos_ai3 = self.fantasma[0]
        linha += f"   AI 3 {decimal(tempo - (tempos_ai3[b] - tempos_ai3[a]), sinal=True)}"
        self.textos_setores[k - 1].set_text(linha)
        self.textos_setores[k - 1].set_color(cor)  # verde: bateste o recorde neste setor

    def animar(self, *artistas):
        """Passa a redesenhar só `artistas` em cada quadro; o resto fica no fundo, desenhado uma vez."""
        for a in self.animados:
            a.set_animated(False)
        for a in artistas:
            a.set_animated(True)
        self.animados, self.fundo = artistas, None
        self.figura.canvas.draw_idle()

    def guardar_fundo(self, _):
        self.fundo = self.figura.canvas.copy_from_bbox(self.figura.bbox)

    def tecla(self, tecla, premida):
        if tecla == "r" and premida:
            self.recomecar()
        elif tecla == " " and premida and self.estado == "mostrar" and self.indice < len(self.etapas) - 1:
            self.indice = len(self.etapas) - 1  # salta as etapas e vai para a repetição
            self.mostrar_etapa()
        elif tecla in self.filtros and premida and self.estado == "mostrar":
            grupo = self.filtros[tecla]
            visivel = not any(artista.get_visible() for artista in grupo)
            for artista in grupo:
                artista.set_visible(visivel)
            self.figura.canvas.draw_idle()  # redesenha o fundo sem as rotas escondidas
        elif premida:
            self.teclas.add(tecla)
        else:
            self.teclas.discard(tecla)

    def quadro(self):
        agora = time.perf_counter()
        dt, self.relogio = min(agora - self.relogio, 0.05), agora
        if self.estado == "conduzir":
            self.conduzir(dt * self.escala)
        elif self.estado == "mostrar":
            self.mostrar(dt)
        if self.animados and self.fundo is not None:
            canvas = self.figura.canvas
            canvas.restore_region(self.fundo)
            for a in self.animados:
                self.ax.draw_artist(a)
            canvas.blit(self.figura.bbox)

    def conduzir(self, dt):
        virar = ("left" in self.teclas) - ("right" in self.teclas)
        self.carro.passo(dt, "up" in self.teclas, "down" in self.teclas, virar)
        c = self.carro
        pousar(self.carro_tu, c.x, c.y, c.rumo)
        if c.volta:
            self.rasto.set_data([a[0] for a in c.volta], [a[1] for a in c.volta])
        cronometro, contra = "parte quando cruzares a linha", ""
        if c.t is not None:
            tempos, xy = self.fantasma
            pousar(self.carro_ai3, *pose(min(c.t, tempos[-1]), tempos, xy))  # no fim fica parada na linha
            cronometro = tempo_de_volta(c.t)
            if 0 <= c.progresso < len(self.pista.centro):
                atraso = c.t - tempos[c.progresso]  # quanto mais tarde do que a AI 3 chegaste a esta estação
                contra = f"\nAI 3: {decimal(abs(atraso), 1)} s {'à tua frente' if atraso > 0 else 'atrás de ti'}"
            if self.recorde:
                total, passagens, amostras = self.recorde
                pousar(self.carro_recorde, *pose(min(c.t, total), amostras[:, 3], amostras[:, :2]))
                if 0 <= c.progresso < len(self.pista.centro):
                    atraso = c.t - passagens[c.progresso]
                    contra += (f"\nRecorde ({tempo_de_volta(total)}): {decimal(abs(atraso), 1)} s "
                               f"{'à tua frente' if atraso > 0 else 'atrás de ti'}")
            n = len(self.pista.centro)
            if len(self.setores) < 2 and c.progresso >= round((len(self.setores) + 1) * n / 3):
                self.fechar_setor(len(self.setores) + 1, c)
            elif len(self.setores) == 2 and c.terminou:
                self.fechar_setor(3, c)
        self.painel.set_text(f"{c.v * 3.6:3.0f} km/h   {cronometro}   saídas {c.saidas}   batidas {c.batidas}{contra}"
                             + ("\nFORA DE PISTA" if c.fora else "") + ("\nBARREIRA" if c.encostado else ""))
        if c.terminou:
            self.terminar()

    def terminar(self, guardar=True):
        """Analisa a volta conduzida; com guardar=False não a grava em corridas/ (o notebook usa uma gravada)."""
        self.estado = "analisar"
        volta, pista = self.carro.volta, self.pista
        nome = f"{pista.nome}_{datetime.now():%Y%m%d_%H%M%S}"
        self.carro_recorde.set_verts([])
        novo_recorde = guardar and (self.recorde is None or self.carro.t < self.recorde[0])
        if novo_recorde:
            self.recorde = self.recorde_de(np.array(volta))
        if guardar:
            destino = Path(__file__).parent / "corridas" / f"{nome}.csv"
            destino.parent.mkdir(exist_ok=True)
            np.savetxt(destino, volta, delimiter=",", header="x_m,y_m,v_ms,t_s", fmt="%.3f")
        self.animar()
        self.painel.set_text("")
        self.ax.set_title(f"Volta: {tempo_de_volta(self.carro.t)}. A AI está a analisar a tua volta…")
        self.figura.canvas.draw()
        self.figura.canvas.flush_events()

        alfa, _, _ = linha_da_volta(pista, volta)
        with ProcessPoolExecutor(1) as outro:  # a AI 4 não depende das outras: corre ao mesmo tempo, noutro processo
            pedido_ai4 = outro.submit(melhorar, pista, alfa, relva=True)
            etapas = melhorar(pista, alfa)
            self.ax.set_title(f"AI: {tempo_de_volta(etapas[-1].tempo)}. Agora a AI 2 tenta bater a AI 3 "
                              f"({tempo_de_volta(self.exploradas[-1].tempo)})…")
            self.figura.canvas.draw()
            self.figura.canvas.flush_events()
            rivais = competir(pista, etapas[-1], alvo=self.exploradas[-1].tempo) or etapas[-1:]  # sem melhorar, fica com a da AI
            relvas = pedido_ai4.result()
        exploradas = self.exploradas
        final, final2, final3 = etapas[-1], rivais[-1], exploradas[-1]
        melhor = min(final2, final3, key=lambda e: e.tempo)
        conselhos = analisar(pista, volta, [melhor])

        # Cada etapa: (linha a atualizar, traçado, título). A tua volta, os pedais, o traçado, e a AI 2.
        c = self.carro
        saidas = (f", {c.saidas} saída{'s' if c.saidas != 1 else ''} de pista" if c.saidas else "") + (
            f", {c.batidas} batida{'s' if c.batidas != 1 else ''} na barreira" if c.batidas else "")
        self.etapas = [(None, alfa, f"A tua volta: {tempo_de_volta(self.carro.t)}{saidas}"
                                    f"{' — novo recorde!' if novo_recorde else ''}")]
        anterior = self.carro.t
        for quem, linha, lista in (("AI", self.linha_ai, etapas), ("AI 2", self.linha_ai2, rivais),
                                   ("AI 3", self.linha_ai3, exploradas), ("AI 4", self.linha_ai4, relvas)):
            if quem in ("AI 3", "AI 4"):
                anterior = self.carro.t  # não continuam das outras: comparam-se contigo
            for k, e in enumerate(lista, 1):
                nota = (" — a AI não sai da pista" if quem != "AI 4" and e.tempo > self.carro.t and c.saidas
                        and anterior == self.carro.t else "")
                if quem == "AI 4" and (relva := int(na_relva(pista, e.alfa).sum())):
                    nota += f" — {relva * 5} m na relva"
                self.etapas.append((linha, e.alfa, f"{quem}, etapa {k} — {e.descricao}: {tempo_de_volta(e.tempo)} "
                                                   f"({decimal(e.tempo - anterior, sinal=True)} s){nota}"))
                anterior = e.tempo
        listas = {"AI": etapas, "AI 2": rivais, "AI 3": exploradas, "AI 4": relvas}
        for linha, lista in zip(self.primeiras, listas.values()):
            xy = pontos(pista, lista[0].alfa)
            linha.set_data(*np.vstack([xy, xy[:1]]).T)
        if guardar:
            self.registar(nome, listas)
        ritmo = 100 * melhor.tempo / self.carro.t  # 100% = tão rápido como a melhor AI
        melhoria = "   ".join(f"{quem}: {tempo_de_volta(lista[0].tempo)} → {tempo_de_volta(lista[-1].tempo)} "
                               f"({100 * (lista[-1].tempo / lista[0].tempo - 1):+.0f}%)" for quem, lista in listas.items())
        resumo = (f"Tu: {tempo_de_volta(self.carro.t)} ({ritmo:.0f}% do ritmo da "
                  f"melhor AI)   1–6 mostram/escondem rotas   r para pilotar outra vez\nPrimeira rota (tracejado) → final:   {melhoria}")
        self.etapas.append((None, None, resumo))
        texto = f"Onde perdeste mais tempo, contra a {'AI 2' if melhor is final2 else 'AI 3'}:\n" + "\n".join(textwrap.fill(c, 130, subsequent_indent="   ")
                                                          for c in conselhos[:3])
        self.ax.set_xlabel(texto, loc="left", fontsize=9)  # no rótulo do eixo o layout reserva-lhe espaço
        print(*(t for _, _, t in self.etapas), texto, sep="\n")

        # Repetição: os cinco carros em simultâneo, cada AI na sua linha e com o seu perfil de velocidade.
        self.voltas_ai = [(desenho, *self.volta_ai(e)) for desenho, e in
                          ((self.carro_ai, final), (self.carro_ai2, final2), (self.carro_ai3, final3),
                           (self.carro_ai4, relvas[-1]))]
        self.volta_tu = np.array(volta)
        self.indice, self.mostrado, self.repeticao = 0, 0.0, 0.0
        self.estado = "mostrar"
        tracejado = Line2D([], [], color="#52514e", linewidth=1.2, linestyle="--", label="6  Primeira rota de cada AI")
        self.ax.legend(handles=[self.rasto, self.linha_ai, self.linha_ai2, self.linha_ai3, self.linha_ai4, tracejado],
                       loc="upper right")
        self.mostrar_etapa()

    def registar(self, nome, listas):
        """Grava em corridas/ai/ todas as etapas de cada AI: tempos e rotas, da primeira planeada à final."""
        pasta = Path(__file__).parent / "corridas" / "ai"
        pasta.mkdir(parents=True, exist_ok=True)
        with open(pasta / f"{nome}_etapas.csv", "w", newline="", encoding="utf-8") as f:
            escrita = csv.writer(f)
            escrita.writerow(["ai", "etapa", "tempo_s", "descricao"])
            for quem, lista in listas.items():
                escrita.writerows([quem, k, f"{e.tempo:.3f}", e.descricao] for k, e in enumerate(lista, 1))
        colunas = {f"{quem} etapa {k} {eixo}": pontos(self.pista, e.alfa)[:, j]
                   for quem, lista in listas.items() for k, e in enumerate(lista, 1) for j, eixo in enumerate("xy")}
        np.savetxt(pasta / f"{nome}_rotas.csv", np.column_stack(list(colunas.values())), delimiter=",",
                   header=",".join(f"{c} (m)" for c in colunas), comments="", fmt="%.3f")

    def volta_ai(self, etapa):
        """Tempos e posições de uma volta da AI, para a repetição."""
        p = pontos(self.pista, etapa.alfa)
        ds = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        return np.r_[0, np.cumsum(2 * ds / (etapa.velocidade + np.roll(etapa.velocidade, -1)))], np.vstack([p, p[:1]])

    def mostrar_etapa(self):
        linha, alfa, titulo = self.etapas[self.indice]
        if linha is not None:
            xy = pontos(self.pista, alfa)
            linha.set_data(*np.vstack([xy, xy[:1]]).T)
        self.ax.set_title(titulo if self.indice == len(self.etapas) - 1 else f"{titulo}\n(espaço: saltar para a repetição)")
        if self.indice == len(self.etapas) - 1:
            for linha in self.primeiras:
                linha.set_visible(True)
            self.animar(self.carro_tu, self.carro_ai, self.carro_ai2, self.carro_ai3, self.carro_ai4)  # repetição: só os carros mexem
        else:
            self.figura.canvas.draw_idle()

    def mostrar(self, dt):
        """Mostra cada etapa 2 s (espaço salta) e depois repete as cinco voltas a velocidade 4x."""
        self.mostrado += dt
        if self.indice < len(self.etapas) - 1:
            if self.mostrado > 2:
                self.indice, self.mostrado = self.indice + 1, 0.0
                self.mostrar_etapa()
            return
        self.repeticao = (self.repeticao + 4 * dt) % max(self.voltas_ai[0][1][-1], self.volta_tu[-1, 3])
        t = self.repeticao
        for desenho, tempos, xy in self.voltas_ai:
            pousar(desenho, *pose(t, tempos, xy))
        pousar(self.carro_tu, *pose(t, self.volta_tu[:, 3], self.volta_tu[:, :2]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # a consola do Windows usa cp1252 por omissão
    for chave in plt.rcParams:
        if chave.startswith("keymap."):
            plt.rcParams[chave] = []  # as setas e o r são nossos, não da barra do matplotlib
    nome = sys.argv[1] if len(sys.argv) > 1 else "Spielberg"
    escala = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
    tamanho = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
    largura = float(sys.argv[4]) if len(sys.argv) > 4 else 2.5
    jogo = Pilotagem(com_barreiras(carregar_pista(nome, tamanho, largura)), escala)
    plt.show()
