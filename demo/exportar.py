"""Prepara demo/f1.json para a página da apresentação: a pista do jogo, voltas gravadas e as etapas das quatro AIs.

python demo/exportar.py [volta ...]   (por omissão, a melhor volta gravada e a mais recente; ex.: 20261113_153914)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from f1 import (carregar_pista, com_barreiras, competir, curvas, explorar, linha_da_volta, melhorar,  # noqa: E402
                pontos)

PASTA = Path(__file__).resolve().parent.parent
TESTE = "20261112_235344"  # gravada por um teste automático do jogo, não foi conduzida


def lista(valores, casas=1):
    return [None if np.isnan(v) else round(float(v), casas) for v in np.ravel(valores)]


def etapas(pista, lista_etapas):
    return [{"tempo": round(e.tempo, 3), "descricao": e.descricao, "xy": lista(pontos(pista, e.alfa)),
             "v": lista(e.velocidade)} for e in lista_etapas]


if __name__ == "__main__":
    pista = com_barreiras(carregar_pista("Spielberg", 0.3, 2.5))
    gravadas = {f.stem.split("_", 1)[1]: np.loadtxt(f, delimiter=",")
                for f in sorted((PASTA / "corridas").glob("Spielberg_*.csv")) if TESTE not in f.stem}
    nomes = sys.argv[1:] or sorted({min(gravadas, key=lambda k: gravadas[k][-1, 3]), max(gravadas)})
    exploradas = explorar(pista)  # a AI 3 não usa a volta: é a mesma para todas
    voltas = {}
    for nome in nomes:
        amostras = gravadas[nome]
        alfa, _, tempos = linha_da_volta(pista, [tuple(a) for a in amostras])
        ai = melhorar(pista, alfa)
        voltas[nome] = {"tempo": round(float(amostras[-1, 3]), 3), "amostras": lista(amostras, 3), "tempos": lista(tempos, 3),
                        "ais": {"AI": etapas(pista, ai),
                                "AI 2": etapas(pista, competir(pista, ai[-1], alvo=exploradas[-1].tempo) or ai[-1:]),
                                "AI 3": etapas(pista, exploradas),
                                "AI 4": etapas(pista, melhorar(pista, alfa, relva=True))}}
        print(nome, voltas[nome]["tempo"], {q: l[-1]["tempo"] for q, l in voltas[nome]["ais"].items()})
    barreira = np.where(np.isnan(pista.barreira), 0.0, pista.barreira)
    dados = {"pista": {"esquerda": lista(pontos(pista, pista.esquerda)), "direita": lista(pontos(pista, -pista.direita)),
                       "barreira": [lista(pontos(pista, barreira)[i]) if not np.isnan(pista.barreira[i]) else None
                                    for i in range(len(pista.centro))],
                       "curvas": [[int(g[0]), int(g[-1])] for g in curvas(pista)]},
             "voltas": voltas}
    (PASTA / "demo" / "f1.json").write_text(json.dumps(dados, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("demo/f1.json:", round((PASTA / "demo" / "f1.json").stat().st_size / 1e6, 2), "MB")
