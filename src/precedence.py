"""Öncelik diyagramını çizer ve hat dengeleme için temel hesapları yapar.

Çalıştırma (proje klasöründen):
    python src/precedence.py
Çıktı:
    outputs/oncelik_diyagrami.png
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from data import load_tasks

# ---- Senaryo: talepten çevrim süresi ----
GUN_SAYISI = 20         # ayda çalışılan gün
GUNLUK_DAKIKA = 450     # günlük net çalışma süresi (dk)
AYLIK_TALEP = 30        # ayda üretilmesi gereken İHA sayısı

# Kategori -> renk. Renk kategoriye sabit bağlı, sırası değişmez.
RENKLER = {
    "Hazırlık": "#8a8983",
    "Yapısal": "#2a78d6",
    "Yakıt-İtki": "#eb6834",
    "Elektrik": "#eda100",
    "Aviyonik": "#6250d6",
    "Kontrol": "#1baf7a",
    "Faydalı yük": "#e87ba4",
    "Test": "#e34948",
}


def build_graph(sure, oncul):
    """Öncül ilişkilerinden yönlü bir grafik kurar: p -> i, 'p, i'den önce yapılmalı'."""
    G = nx.DiGraph()
    for i in sure:
        G.add_node(i)
        for p in oncul[i]:
            G.add_edge(p, i)
    return G


def assign_layers(G):
    """Her işe bir 'katman' numarası verir: öncülü olmayanlar 0, diğerleri öncüllerinin en büyüğü + 1.

    Diyagramda işler katmanlarına göre soldan sağa dizilir; böylece oklar hep sağa doğru akar.
    """
    for node in nx.topological_sort(G):
        preds = list(G.predecessors(node))
        G.nodes[node]["layer"] = 0 if not preds else max(G.nodes[p]["layer"] for p in preds) + 1


def critical_path(G, sure):
    """En uzun öncül zinciri (dk) ve o zincirdeki işler."""
    finish = {}
    best_pred = {}
    for node in nx.topological_sort(G):
        preds = list(G.predecessors(node))
        if preds:
            p = max(preds, key=lambda k: finish[k])
            finish[node] = finish[p] + sure[node]
            best_pred[node] = p
        else:
            finish[node] = sure[node]
    end = max(finish, key=finish.get)
    path = [end]
    while path[-1] in best_pred:
        path.append(best_pred[path[-1]])
    return finish[end], list(reversed(path))


def draw(G, kategori, path):
    pos = nx.multipartite_layout(G, subset_key="layer", align="vertical")
    colors = [RENKLER.get(kategori[n], "#8a8983") for n in G.nodes]

    fig, ax = plt.subplots(figsize=(16, 8))
    # Komşu katmanlar arasındaki oklar düz; birden fazla katman atlayan oklar kavisli çizilir.
    # Kavis olmazsa uzun oklar aradaki düğümlerin üzerinden geçer ve yanlış okunur.
    kisa = [(u, v) for u, v in G.edges if G.nodes[v]["layer"] - G.nodes[u]["layer"] == 1]
    uzun = [(u, v) for u, v in G.edges if G.nodes[v]["layer"] - G.nodes[u]["layer"] > 1]
    nx.draw_networkx_edges(G, pos, edgelist=kisa, ax=ax, edge_color="#b5b4ae", arrows=True,
                           arrowsize=12, node_size=650, width=1.2)
    nx.draw_networkx_edges(G, pos, edgelist=uzun, ax=ax, edge_color="#b5b4ae", arrows=True,
                           arrowsize=12, node_size=650, width=1.2,
                           connectionstyle="arc3,rad=0.25")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=650,
                           edgecolors="white", linewidths=1.5)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=9, font_color="white", font_weight="bold")

    for name, color in RENKLER.items():
        ax.scatter([], [], color=color, s=80, label=name)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=len(RENKLER), frameon=False)
    ax.set_title("İHA final montajı öncelik diyagramı", loc="left", fontsize=14, fontweight="bold")
    ax.axis("off")

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    sure, oncul, ad, kategori = load_tasks()
    G = build_graph(sure, oncul)
    assign_layers(G)

    toplam = sum(sure.values())
    en_uzun_is = max(sure, key=sure.get)
    kullanilabilir = GUN_SAYISI * GUNLUK_DAKIKA
    C = kullanilabilir / AYLIK_TALEP                 # çevrim süresi
    alt_sinir = math.ceil(toplam / C)                # teorik en az istasyon sayısı
    kp_sure, kp_isler = critical_path(G, sure)

    print(f"İş sayısı              : {len(sure)}")
    print(f"Toplam iş süresi       : {toplam} dk")
    print(f"En uzun iş             : {en_uzun_is}. iş, {sure[en_uzun_is]} dk ({ad[en_uzun_is]})")
    print(f"Kullanılabilir süre    : {kullanilabilir} dk/ay")
    print(f"Aylık talep            : {AYLIK_TALEP} İHA")
    print(f"Çevrim süresi (C)      : {C:.0f} dk")
    print(f"Teorik alt sınır       : {alt_sinir} istasyon  (= tavan({toplam} / {C:.0f}))")
    print(f"Kritik yol             : {kp_sure} dk  ->  {' -> '.join(map(str, kp_isler))}")

    if sure[en_uzun_is] > C:
        print("[!] En uzun iş çevrim süresinden uzun: bu talep bu hatla karşılanamaz.")

    draw(G, kategori, "outputs/oncelik_diyagrami.png")
    print("Diyagram kaydedildi     : outputs/oncelik_diyagrami.png")


if __name__ == "__main__":
    main()
