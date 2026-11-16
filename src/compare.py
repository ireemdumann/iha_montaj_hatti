"""Yöntem karşılaştırması: matematiksel model, RPW ve "en uzun iş önce" (LTT).

Her aylık talep değeri için çevrim süresini hesaplar, üç yöntemi çalıştırır ve
kaç istasyon bulduklarını teorik alt sınırla karşılaştırır.

Çalıştırma (proje klasöründen):
    python src/compare.py
Çıktılar:
    outputs/karsilastirma.csv   -> ham sonuçlar
    outputs/karsilastirma.md    -> README'ye yapıştırılabilecek tablo
    outputs/karsilastirma.png   -> grafik
"""

import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import balance_milp
import balance_rpw
from balance_milp import metrics
from data import load_tasks
from precedence import GUN_SAYISI, GUNLUK_DAKIKA

TALEPLER = list(range(20, 52, 2))   # 20, 22, ..., 50 İHA/ay
MODEL_SURE_SINIRI = 120             # her model çözümü için en fazla kaç saniye

YONTEMLER = ["Model (MILP)", "RPW", "En uzun iş önce"]
# Renkler: mor, mavi, pembe. Renk körlüğü dahil birbirinden ayırt edilebildikleri kontrol edildi.
RENKLER = {"Alt sınır": "#8a8983", "Model (MILP)": "#6250d6", "RPW": "#1e9bd7", "En uzun iş önce": "#d9558f"}
ISARETLER = {"Model (MILP)": "o", "RPW": "s", "En uzun iş önce": "^"}


def run():
    sure, oncul, ad, kategori = load_tasks()
    toplam = sum(sure.values())
    satirlar = []

    for talep in TALEPLER:
        C = GUN_SAYISI * GUNLUK_DAKIKA / talep
        if max(sure.values()) > C:
            print(f"Talep {talep}: çevrim süresi {C:.0f} dk en uzun işten kısa, atlanıyor")
            continue
        alt_sinir = math.ceil(toplam / C)
        satir = {"talep": talep, "cevrim_suresi": round(C, 1), "alt_sinir": alt_sinir}

        cozumler = {}
        basla = time.perf_counter()
        cozumler["Model (MILP)"], kanitlandi = balance_milp.solve(sure, oncul, C,
                                                                  time_limit=MODEL_SURE_SINIRI)
        satir["model_sure_sn"] = round(time.perf_counter() - basla, 2)
        satir["model_kanitlandi"] = kanitlandi
        cozumler["RPW"] = balance_rpw.solve(sure, oncul, C, kural="rpw")
        cozumler["En uzun iş önce"] = balance_rpw.solve(sure, oncul, C, kural="ltt")

        for yontem, atama in cozumler.items():
            m, etkinlik, _, _ = metrics(atama, sure, C)
            satir[f"{yontem} istasyon"] = m
            satir[f"{yontem} etkinlik %"] = round(100 * etkinlik, 1)

        satirlar.append(satir)
        print(f"Talep {talep:>2} | C {C:5.0f} | alt sınır {alt_sinir:>2} | "
              + " | ".join(f"{y} {satir[f'{y} istasyon']}" for y in YONTEMLER)
              + f" | model {satir['model_sure_sn']:.1f} sn" + ("" if kanitlandi else " (kanıtlanmadı)"))

    return pd.DataFrame(satirlar)


def to_markdown(df):
    baslik = ["Talep", "Çevrim (dk)", "Alt sınır"] + YONTEMLER
    satirlar = ["| " + " | ".join(baslik) + " |", "|" + "---|" * len(baslik)]
    for r in df.to_dict("records"):
        hucreler = [str(r["talep"]), f"{r['cevrim_suresi']:.0f}", str(r["alt_sinir"])]
        for y in YONTEMLER:
            m = r.get(f"{y} istasyon")
            if m is None or pd.isna(m):
                hucreler.append("-")
            else:
                # alt sınırın üstündeki sonuçları kalın yaz
                hucreler.append(f"**{int(m)}**" if m > r["alt_sinir"] else str(int(m)))
        satirlar.append("| " + " | ".join(hucreler) + " |")
    return "\n".join(satirlar) + "\n\nKalın değerler: teorik alt sınırın üstünde kalan sonuçlar.\n"


def plot(df, path):
    """Her yöntemin alt sınırın kaç istasyon üstünde kaldığını gösterir."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    genislik = 0.6
    for j, yontem in enumerate(YONTEMLER):
        fazla = df[f"{yontem} istasyon"] - df["alt_sinir"]
        x = df["talep"] + (j - 1) * genislik
        ax.bar(x, fazla, width=genislik * 0.9, color=RENKLER[yontem], label=yontem)
        # 0 değerli çubuklar görünmez; onları küçük bir işaretle göster
        sifir = fazla == 0
        ax.scatter(x[sifir], [0.03] * sifir.sum(), marker=ISARETLER[yontem], s=28,
                   color=RENKLER[yontem], zorder=3)

    ax.set_xticks(df["talep"])
    ax.set_yticks(range(0, int((df[[f"{y} istasyon" for y in YONTEMLER]].max(axis=1)
                               - df["alt_sinir"]).max()) + 2))
    ax.set_xlabel("Aylık talep (İHA)")
    ax.set_ylabel("Alt sınırın üstündeki istasyon sayısı")
    ax.set_title("Hangi yöntem kaç istasyon fazla kullanıyor?\n", loc="left", fontsize=13, fontweight="bold")
    ax.text(0, 1.02, "0 = teorik alt sınıra ulaşıldı · model bir talepte 0'ın üstündeyse o talepte "
            "alt sınıra ulaşmak mümkün değil · düşük olan daha iyi",
            transform=ax.transAxes, fontsize=9, color="#52514e")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e4e3df")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    Path("outputs").mkdir(exist_ok=True)
    df = run()
    df.to_csv("outputs/karsilastirma.csv", index=False)
    Path("outputs/karsilastirma.md").write_text(to_markdown(df), encoding="utf-8")
    plot(df, "outputs/karsilastirma.png")

    print()
    for y in YONTEMLER:
        ulasti = int((df[f"{y} istasyon"] == df["alt_sinir"]).sum())
        print(f"{y:<16}: {len(df)} senaryonun {ulasti} tanesinde alt sınıra ulaştı")
    kanitsiz = df.loc[~df["model_kanitlandi"], "talep"].tolist()
    if kanitsiz:
        print(f"[!] Şu taleplerde model süre sınırına takıldı, sonuç kanıtlanmadı: {kanitsiz}")
    else:
        print("Modelin bütün sonuçlarının en iyi olduğu kanıtlandı.")
    print("\nKaydedildi: outputs/karsilastirma.csv, outputs/karsilastirma.md, outputs/karsilastirma.png")


if __name__ == "__main__":
    main()
