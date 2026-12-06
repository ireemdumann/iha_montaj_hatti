"""İstasyon sayısı sabitken en dengeli dağılım.

İlk model (balance_milp.py) sadece istasyon sayısını küçültüyor. Aynı sayıda
istasyonla çok farklı yük dağılımları mümkün: bir istasyon 300 dk, diğeri
215 dk yüklü olabilir. Hattın gerçek hızını EN YÜKLÜ istasyon belirler
(darboğaz), bu yüzden ikinci adımda şunu soruyoruz:

    m istasyonla, en yüklü istasyonun yükü en az ne kadar olabilir?

Literatürde bu soruya SALBP-2 denir. Model:
    Değişkenler : x[i, k] (ilk modeldeki gibi) ve c_max = en yüklü istasyonun yükü
    Amaç        : min c_max
    Kısıtlar    : her iş bir istasyona; her istasyonun yükü <= c_max; öncelik kuralları

Çalıştırma (proje klasöründen):
    python src/balance_even.py
Çıktılar:
    outputs/dengeli_cozum.csv     -> simülasyonun kullanacağı istasyon ataması
    outputs/istasyon_yukleri.png  -> iki çözümün istasyon yükleri
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pulp

import balance_milp
from balance_milp import binary, metrics, solver, station_ranges
from data import load_tasks
from precedence import AYLIK_TALEP, GUN_SAYISI, GUNLUK_DAKIKA

RENK_ILK = "#1e9bd7"      # mavi: en az istasyonlu ilk çözüm
RENK_DENGELI = "#6250d6"  # mor: dengelenmiş çözüm


def continuous(model, name, low, up):
    """Sürekli (ondalıklı) karar değişkeni. PuLP 4 ve eski sürümlerle uyumlu."""
    if hasattr(model, "add_variable"):
        return model.add_variable(name, low, up)
    return pulp.LpVariable(name, lowBound=low, upBound=up)


def solve_even(sure, oncul, m, C, time_limit=120):
    """m istasyonla en yüklü istasyonun yükünü en aza indirir.

    Dönen değer: (atama, kanitlandi)
    """
    isler = sorted(sure)
    istasyonlar = range(1, m + 1)
    # İstasyon aralıkları ilk modeldekiyle aynı mantık: yükler C'yi aşamayacağı için geçerli.
    aralik = station_ranges(sure, oncul, C, m)

    def olasi(i):
        return range(aralik[i][0], aralik[i][1] + 1)

    model = pulp.LpProblem("dengeli_hat", pulp.LpMinimize)
    x = {(i, k): binary(model, f"x_{i}_{k}") for i in isler for k in olasi(i)}

    # c_max için alt sınır: toplam iş m istasyona tam eşit bölünse bile her biri
    # ortalamadan az olamaz; ayrıca en uzun işten de kısa olamaz.
    alt = max(math.ceil(sum(sure.values()) / m), max(sure.values()))
    c_max = continuous(model, "c_max", alt, C)

    # ---- Amaç: en yüklü istasyonun yükünü en aza indir ----
    model += c_max

    # ---- Her iş tam olarak bir istasyona ----
    for i in isler:
        model += pulp.lpSum(x[i, k] for k in olasi(i)) == 1

    # ---- Her istasyonun yükü c_max'ı aşamaz ----
    for k in istasyonlar:
        model += pulp.lpSum(sure[i] * x[i, k] for i in isler if (i, k) in x) <= c_max

    # ---- Öncelik ----
    for i in isler:
        for p in oncul[i]:
            model += (pulp.lpSum(k * x[p, k] for k in olasi(p))
                      <= pulp.lpSum(k * x[i, k] for k in olasi(i)))

    sonuc = model.solve(solver(time_limit))
    durum = getattr(sonuc, "status_str", None) or pulp.LpStatus[model.status]

    atama = {}
    for i in isler:
        degerler = {k: pulp.value(x[i, k]) for k in olasi(i)}
        bilinen = {k: v for k, v in degerler.items() if v is not None}
        if bilinen and max(bilinen.values()) > 0.5:
            k = max(bilinen, key=bilinen.get)
        elif len(degerler) == 1:
            k = next(iter(degerler))
        else:
            raise RuntimeError(f"{i}. işin istasyonu okunamadı (çözücü durumu: {durum})")
        atama.setdefault(k, []).append(i)
    return dict(sorted(atama.items())), durum == "Optimal"


def ozet(atama, sure, C):
    yukler = [sum(sure[i] for i in v) for v in atama.values()]
    m, etkinlik, _, duzgunluk = metrics(atama, sure, C)
    return {"istasyon": m, "en_yuklu": max(yukler), "en_az_yuklu": min(yukler),
            "fark": max(yukler) - min(yukler), "duzgunluk": duzgunluk, "etkinlik": etkinlik}


def plot_loads(ilk, dengeli, sure, C, path):
    """İki çözümün istasyon yüklerini yan yana çizer."""
    m = len(ilk)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    w = 0.38
    for j, (ad, atama, renk) in enumerate([("En az istasyon (ilk model)", ilk, RENK_ILK),
                                           ("Dengelenmiş", dengeli, RENK_DENGELI)]):
        yukler = [sum(sure[i] for i in atama[k]) for k in sorted(atama)]
        x = [k + (j - 0.5) * w for k in range(1, m + 1)]
        ax.bar(x, yukler, width=w * 0.92, color=renk, label=ad)
    ax.axhline(C, color="#52514e", linewidth=1, linestyle="--")
    ax.text(m + 0.6, C, f"Çevrim süresi {C:.0f} dk", va="bottom", ha="right", fontsize=9, color="#52514e")
    ax.set_xticks(range(1, m + 1))
    ax.set_xlabel("İstasyon")
    ax.set_ylabel("İstasyon yükü (dk)")
    ax.set_ylim(0, C * 1.12)
    ax.set_title("İstasyon yükleri: aynı istasyon sayısı, farklı denge", loc="left",
                 fontsize=13, fontweight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e4e3df")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    sure, oncul, ad, kategori = load_tasks()
    C = GUN_SAYISI * GUNLUK_DAKIKA / AYLIK_TALEP

    # 1. adım: en az istasyon sayısı (ilk model)
    ilk, _ = balance_milp.solve(sure, oncul, C)
    m = len(ilk)

    # 2. adım: aynı istasyon sayısında en dengeli dağılım
    dengeli, kanitlandi = solve_even(sure, oncul, m, C)

    a, b = ozet(ilk, sure, C), ozet(dengeli, sure, C)
    print(f"Çevrim süresi C = {C:.0f} dk, istasyon sayısı = {m}\n")
    print(f"{'':24}{'İlk model':>12}{'Dengelenmiş':>14}")
    print(f"{'En yüklü istasyon (dk)':24}{a['en_yuklu']:>12}{b['en_yuklu']:>14}")
    print(f"{'En az yüklü istasyon':24}{a['en_az_yuklu']:>12}{b['en_az_yuklu']:>14}")
    print(f"{'En büyük fark (dk)':24}{a['fark']:>12}{b['fark']:>14}")
    print(f"{'Düzgünlük indeksi':24}{a['duzgunluk']:>12.1f}{b['duzgunluk']:>14.1f}")
    print(f"\nEn dengeli çözüm kanıtlandı mı: {'evet' if kanitlandi else 'hayır (süre sınırı)'}")

    # Hattın gerçek hızını en yüklü istasyon belirler.
    kapasite_ilk = GUN_SAYISI * GUNLUK_DAKIKA / a["en_yuklu"]
    kapasite_dengeli = GUN_SAYISI * GUNLUK_DAKIKA / b["en_yuklu"]
    print(f"\nHat en yüklü istasyonun hızında çalışır:")
    print(f"  İlk model    : her {a['en_yuklu']} dk'da bir İHA -> ayda en fazla {kapasite_ilk:.1f} İHA")
    print(f"  Dengelenmiş  : her {b['en_yuklu']} dk'da bir İHA -> ayda en fazla {kapasite_dengeli:.1f} İHA")

    print(f"\n{'İst.':>4}  {'Yük':>5}  {'Boş':>4}  İşler")
    satirlar = []
    for k, isler_k in dengeli.items():
        yuk = sum(sure[i] for i in isler_k)
        print(f"{k:>4}  {yuk:>5}  {C - yuk:>4.0f}  {', '.join(map(str, isler_k))}")
        for i in isler_k:
            satirlar.append({"istasyon": k, "is_id": i, "is_adi": ad[i], "sure_dk": sure[i],
                             "kategori": kategori[i]})

    Path("outputs").mkdir(exist_ok=True)
    pd.DataFrame(satirlar).to_csv("outputs/dengeli_cozum.csv", index=False)
    plot_loads(ilk, dengeli, sure, C, "outputs/istasyon_yukleri.png")
    print("\nKaydedildi: outputs/dengeli_cozum.csv, outputs/istasyon_yukleri.png")


if __name__ == "__main__":
    main()
