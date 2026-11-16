"""Montaj hattı dengeleme: tamsayılı programlama modeli (PuLP + CBC).

Problem (literatürde SALBP-1 diye geçer):
    Çevrim süresi C verilmiş. İşleri istasyonlara, öncelik kurallarını bozmadan
    ve hiçbir istasyonun yükü C'yi aşmadan atayıp İSTASYON SAYISINI en aza indir.

Çalıştırma (proje klasöründen):
    python src/balance_milp.py
Çıktı:
    ekrana istasyon tablosu ve ölçütler, outputs/milp_cozum.csv
"""

import math
from pathlib import Path

import pandas as pd
import pulp

from data import load_tasks
from precedence import AYLIK_TALEP, GUN_SAYISI, GUNLUK_DAKIKA


def binary(model, name):
    """0-1 karar değişkeni oluşturur.

    PuLP 4'te değişkenler modelin üzerinden oluşturulur (model.add_variable);
    eski sürümlerde ise pulp.LpVariable ile. İnternetteki örneklerin çoğu eski
    yazımı (LpVariable.dicts) kullanır; PuLP 4'te o fonksiyon kaldırıldı.
    """
    if hasattr(model, "add_variable"):
        return model.add_variable(name, cat="Binary")
    return pulp.LpVariable(name, cat="Binary")


def solve(sure, oncul, C, time_limit=120):
    """Modeli kurar ve çözer. Dönen değer: {istasyon_no: [iş, iş, ...]}"""
    isler = sorted(sure)
    toplam = sum(sure.values())

    # Kaç istasyon "açılabilir"? Modele bir üst sınır vermemiz gerekiyor.
    # 2 * alt sınır + 1 her zaman yeterli (istasyonlar en az yarı dolu doldurulabilir).
    K = 2 * math.ceil(toplam / C) + 1
    istasyonlar = range(1, K + 1)

    model = pulp.LpProblem("hat_dengeleme", pulp.LpMinimize)

    # ---- Karar değişkenleri ----
    # x[i, k] = 1  ->  i. iş k. istasyona atandı
    x = {(i, k): binary(model, f"x_{i}_{k}") for i in isler for k in istasyonlar}
    # y[k] = 1  ->  k. istasyon kullanılıyor (açık)
    y = {k: binary(model, f"y_{k}") for k in istasyonlar}

    # ---- Amaç: açık istasyon sayısını en aza indir ----
    model += pulp.lpSum(y[k] for k in istasyonlar)

    # ---- Kısıt 1: her iş tam olarak bir istasyona atanır ----
    for i in isler:
        model += pulp.lpSum(x[i, k] for k in istasyonlar) == 1

    # ---- Kısıt 2: istasyon yükü çevrim süresini aşamaz; kapalı istasyona iş atanamaz ----
    for k in istasyonlar:
        model += pulp.lpSum(sure[i] * x[i, k] for i in isler) <= C * y[k]

    # ---- Kısıt 3: öncelik. p, i'nin öncülüyse p'nin istasyon numarası i'ninkinden büyük olamaz ----
    # Σ k·x[p,k] işin atandığı istasyonun numarasını verir (çünkü tek bir k için x = 1).
    for i in isler:
        for p in oncul[i]:
            model += (pulp.lpSum(k * x[p, k] for k in istasyonlar)
                      <= pulp.lpSum(k * x[i, k] for k in istasyonlar))

    # ---- Kısıt 4: istasyonlar sırayla açılır (k+1 açıksa k de açık) ----
    # Modelin doğruluğu için şart değil; aynı çözümün farklı numaralanmış kopyalarını
    # eleyerek çözücüyü hızlandırır.
    for k in list(istasyonlar)[:-1]:
        model += y[k + 1] <= y[k]

    sonuc = model.solve(pulp.COIN_CMD(msg=False, timeLimit=time_limit))
    # PuLP 4 çözüm durumunu dönen nesnede verir, PuLP 3 model.status'ta tutar.
    durum = getattr(sonuc, "status_str", None) or pulp.LpStatus[model.status]
    if durum != "Optimal":
        raise RuntimeError(f"Çözücü en iyi çözümü bulamadı. Durum: {durum}")

    atama = {}
    for k in istasyonlar:
        isler_k = [i for i in isler if pulp.value(x[i, k]) > 0.5]
        if isler_k:
            atama[k] = isler_k
    return atama


def metrics(atama, sure, C):
    """Hat dengeleme ölçütleri."""
    yukler = [sum(sure[i] for i in isler_k) for isler_k in atama.values()]
    m = len(yukler)
    toplam = sum(yukler)
    etkinlik = toplam / (m * C)
    denge_kaybi = 1 - etkinlik
    # Düzgünlük indeksi: istasyon yükleri en yüklü istasyona ne kadar yakın? 0 = hepsi eşit.
    en_yuklu = max(yukler)
    duzgunluk = math.sqrt(sum((en_yuklu - s) ** 2 for s in yukler))
    return m, etkinlik, denge_kaybi, duzgunluk


def main():
    sure, oncul, ad, kategori = load_tasks()
    C = GUN_SAYISI * GUNLUK_DAKIKA / AYLIK_TALEP
    alt_sinir = math.ceil(sum(sure.values()) / C)

    print(f"Çevrim süresi C = {C:.0f} dk, teorik alt sınır = {alt_sinir} istasyon")
    print("Model çözülüyor...")
    atama = solve(sure, oncul, C)

    satirlar = []
    print(f"\n{'İst.':>4}  {'Yük':>5}  {'Boş':>4}  İşler")
    for k, isler_k in atama.items():
        yuk = sum(sure[i] for i in isler_k)
        print(f"{k:>4}  {yuk:>5}  {C - yuk:>4.0f}  {', '.join(map(str, isler_k))}")
        for i in isler_k:
            satirlar.append({"istasyon": k, "is_id": i, "is_adi": ad[i], "sure_dk": sure[i],
                             "kategori": kategori[i]})

    m, etkinlik, denge_kaybi, duzgunluk = metrics(atama, sure, C)
    print(f"\nİstasyon sayısı   : {m}  (alt sınır {alt_sinir})")
    print(f"Hat etkinliği     : %{100 * etkinlik:.1f}")
    print(f"Denge kaybı       : %{100 * denge_kaybi:.1f}")
    print(f"Düzgünlük indeksi : {duzgunluk:.1f}")

    Path("outputs").mkdir(exist_ok=True)
    pd.DataFrame(satirlar).to_csv("outputs/milp_cozum.csv", index=False)
    print("Çözüm kaydedildi  : outputs/milp_cozum.csv")


if __name__ == "__main__":
    main()
