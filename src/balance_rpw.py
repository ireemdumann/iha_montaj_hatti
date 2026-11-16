"""Montaj hattı dengeleme: Konum Ağırlığı Yöntemi (Ranked Positional Weight, RPW).

Helgeson ve Birnie'nin (1961) sezgisel yöntemi. Fikir:
    Bir işin "konum ağırlığı" = kendi süresi + kendisinden SONRA yapılması gereken
    tüm işlerin süreleri. Ağırlığı büyük olan iş, arkasında çok iş bekleten iştir;
    onu erken bir istasyona koymak hattı tıkanmaktan kurtarır.

Adımlar:
    1. Her işin konum ağırlığını hesapla.
    2. İstasyon aç. Atanabilir işler = tüm öncülleri atanmış VE istasyonun kalan
       süresine sığan işler.
    3. Atanabilir işlerden ağırlığı en büyük olanı istasyona ata. 2. adıma dön.
    4. Atanabilir iş kalmadıysa istasyonu kapat, yenisini aç.
    5. Tüm işler atanınca dur.

Çalıştırma (proje klasöründen):
    python src/balance_rpw.py
"""

import math

import networkx as nx

from balance_milp import metrics
from data import load_tasks
from precedence import AYLIK_TALEP, GUN_SAYISI, GUNLUK_DAKIKA, build_graph


def positional_weights(sure, oncul):
    """Her iş için konum ağırlığı: {iş: ağırlık}"""
    G = build_graph(sure, oncul)
    agirlik = {}
    for i in sure:
        ardillar = nx.descendants(G, i)   # i'den sonra gelmesi gereken BÜTÜN işler (doğrudan ve dolaylı)
        # ---------------- GÖREV 1 (tamamlandı) ----------------
        # agirlik[i] = i'nin kendi süresi + ardıllarının sürelerinin toplamı
        # İpucu: sum(sure[j] for j in ardillar)
        agirlik[i] = sure[i] + sum(sure[j] for j in ardillar)
        # -----------------------------------------
    return agirlik


def solve(sure, oncul, C, kural="rpw"):
    """Öncelik kuralına göre istasyon ataması. Dönen değer: {istasyon_no: [iş, iş, ...]}

    kural = "rpw" -> adaylar arasından konum ağırlığı en büyük olan seçilir
    kural = "ltt" -> adaylar arasından süresi en uzun olan seçilir (Largest Task Time)
    """
    agirlik = positional_weights(sure, oncul)
    oncelik = agirlik if kural == "rpw" else sure
    atanmis = set()
    atama = {}
    k = 0

    while len(atanmis) < len(sure):
        k += 1                     # yeni istasyon aç
        atama[k] = []
        kalan = C                  # bu istasyonda kalan süre

        while True:
            # ---------------- GÖREV 2 (tamamlandı) ----------------
            # adaylar: henüz atanmamış, TÜM öncülleri atanmış ve süresi 'kalan'a sığan işler
            # İpucu: all(p in atanmis for p in oncul[i])
            adaylar = [i for i in sure if i not in atanmis and all(p in atanmis for p in oncul[i]) and sure[i] <= kalan]
            # -----------------------------------------
            if not adaylar:
                break              # bu istasyona sığan iş kalmadı -> istasyonu kapat

            # Önceliği en büyük aday seçilir; eşitlikte numarası küçük olan.
            secilen = max(adaylar, key=lambda i: (oncelik[i], -i))
            atama[k].append(secilen)
            atanmis.add(secilen)
            kalan -= sure[secilen]

    return atama


def main():
    sure, oncul, ad, kategori = load_tasks()
    C = GUN_SAYISI * GUNLUK_DAKIKA / AYLIK_TALEP
    alt_sinir = math.ceil(sum(sure.values()) / C)

    agirlik = positional_weights(sure, oncul)
    print("Konum ağırlığı en büyük 5 iş:")
    for i in sorted(agirlik, key=agirlik.get, reverse=True)[:5]:
        print(f"  {i:>2}. iş  ağırlık {agirlik[i]:>5}  ({ad[i]})")

    atama = solve(sure, oncul, C)
    print(f"\nÇevrim süresi C = {C:.0f} dk, teorik alt sınır = {alt_sinir} istasyon")
    print(f"\n{'İst.':>4}  {'Yük':>5}  {'Boş':>4}  İşler")
    for k, isler_k in atama.items():
        yuk = sum(sure[i] for i in isler_k)
        print(f"{k:>4}  {yuk:>5}  {C - yuk:>4.0f}  {', '.join(map(str, isler_k))}")

    m, etkinlik, denge_kaybi, duzgunluk = metrics(atama, sure, C)
    print(f"\nİstasyon sayısı   : {m}  (alt sınır {alt_sinir})")
    print(f"Hat etkinliği     : %{100 * etkinlik:.1f}")
    print(f"Denge kaybı       : %{100 * denge_kaybi:.1f}")
    print(f"Düzgünlük indeksi : {duzgunluk:.1f}")


if __name__ == "__main__":
    main()
