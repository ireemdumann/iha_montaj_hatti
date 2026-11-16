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


def solver(time_limit):
    """Kurulu en hızlı çözücüyü seçer.

    HiGHS (pip install highspy) bu problemde CBC'den belirgin şekilde hızlı.
    Kurulu değilse PuLP'un varsayılan açık kaynak çözücüsü CBC kullanılır.
    """
    mevcut = pulp.listSolvers(onlyAvailable=True)
    if "HiGHS" in mevcut:
        return pulp.HiGHS(msg=False, timeLimit=time_limit)
    return pulp.COIN_CMD(msg=False, timeLimit=time_limit)


def station_ranges(sure, oncul, C, K):
    """Her işin hangi istasyon aralığında olabileceğini hesaplar: {iş: (en_erken, en_gec)}

    En erken istasyon: iş ve bütün öncülleri, kendisinden önceki istasyonlara sığmak
    zorunda. Toplam süreleri C'nin 2,3 katıysa iş en erken 3. istasyonda olabilir.
        en_erken = tavan((süre + öncüllerin toplam süresi) / C)
    En geç istasyon: aynı mantığın tersi; iş ve bütün ardılları son istasyonlara sığmalı.
        en_gec = K + 1 - tavan((süre + ardılların toplam süresi) / C)

    Bu aralığın dışındaki x[i, k] değişkenleri zaten 0 olmak zorunda; onları hiç
    oluşturmayınca model küçülür ve çözücü çok daha hızlı çalışır.
    """
    import networkx as nx
    from precedence import build_graph

    G = build_graph(sure, oncul)
    aralik = {}
    for i in sure:
        once = sure[i] + sum(sure[j] for j in nx.ancestors(G, i))
        sonra = sure[i] + sum(sure[j] for j in nx.descendants(G, i))
        aralik[i] = (math.ceil(once / C), K + 1 - math.ceil(sonra / C))
    return aralik


def solve(sure, oncul, C, time_limit=120):
    """Modeli kurar ve çözer.

    Dönen değer: (atama, kanitlandi)
        atama      -> {istasyon_no: [iş, iş, ...]}
        kanitlandi -> True ise çözücü bu çözümün en iyi olduğunu kanıtladı.
                      False ise süre sınırına takıldı; bulunan en iyi çözüm döndü.
    """
    # Lazım olduğu anda içe aktarıyoruz: balance_rpw de bu dosyadan içe aktarım yapıyor.
    from balance_rpw import solve as kural_ile_coz

    isler = sorted(sure)

    # Üst sınır K: iki sezgisel kuralın bulduğu en iyi istasyon sayısı.
    # Model bundan kötüsünü zaten aramamalı. Ayrıca sezgisel çözüm, çözücü
    # süre sınırına takılırsa elimizde kalacak yedek çözüm olur.
    yedek = min((kural_ile_coz(sure, oncul, C, kural=k) for k in ("rpw", "ltt")), key=len)
    K = len(yedek)

    # Sezgisel çözüm zaten alt sınıra ulaştıysa daha iyisi olamaz: en iyi olduğu kanıtlanmıştır.
    # Modeli çözmeye gerek yok.
    if K == math.ceil(sum(sure.values()) / C):
        return yedek, True

    istasyonlar = range(1, K + 1)
    aralik = station_ranges(sure, oncul, C, K)

    def olasi(i):
        """i işinin atanabileceği istasyonlar."""
        return range(aralik[i][0], aralik[i][1] + 1)

    model = pulp.LpProblem("hat_dengeleme", pulp.LpMinimize)

    # ---- Karar değişkenleri ----
    # x[i, k] = 1  ->  i. iş k. istasyona atandı (sadece mümkün istasyonlar için)
    x = {(i, k): binary(model, f"x_{i}_{k}") for i in isler for k in olasi(i)}
    # y[k] = 1  ->  k. istasyon kullanılıyor (açık)
    y = {k: binary(model, f"y_{k}") for k in istasyonlar}

    # ---- Amaç: açık istasyon sayısını en aza indir ----
    model += pulp.lpSum(y[k] for k in istasyonlar)

    # ---- Kısıt 1: her iş tam olarak bir istasyona atanır ----
    for i in isler:
        model += pulp.lpSum(x[i, k] for k in olasi(i)) == 1

    # ---- Kısıt 2: istasyon yükü çevrim süresini aşamaz; kapalı istasyona iş atanamaz ----
    for k in istasyonlar:
        model += pulp.lpSum(sure[i] * x[i, k] for i in isler if (i, k) in x) <= C * y[k]

    # ---- Kısıt 3: öncelik. p, i'nin öncülüyse p'nin istasyon numarası i'ninkinden büyük olamaz ----
    # Σ k·x[p,k] işin atandığı istasyonun numarasını verir (çünkü tek bir k için x = 1).
    for i in isler:
        for p in oncul[i]:
            model += (pulp.lpSum(k * x[p, k] for k in olasi(p))
                      <= pulp.lpSum(k * x[i, k] for k in olasi(i)))

    # ---- Kısıt 4: istasyonlar sırayla açılır (k+1 açıksa k de açık) ----
    # Modelin doğruluğu için şart değil; aynı çözümün farklı numaralanmış kopyalarını
    # eleyerek çözücüyü hızlandırır.
    for k in list(istasyonlar)[:-1]:
        model += y[k + 1] <= y[k]

    sonuc = model.solve(solver(time_limit))
    # PuLP 4 çözüm durumunu dönen nesnede verir, PuLP 3 model.status'ta tutar.
    durum = getattr(sonuc, "status_str", None) or pulp.LpStatus[model.status]

    # Her iş için değeri en büyük x[i, k] değişkeninin istasyonunu al.
    # Çözücü bazı değişkenleri ön işlemde modelden çıkarabilir; PuLP onlar için değer
    # döndürmeyebilir (None). Tek bir olası istasyonu olan iş zaten oraya atanmak zorunda.
    atama = {}
    for i in isler:
        degerler = {k: pulp.value(x[i, k]) for k in olasi(i)}
        bilinen = {k: v for k, v in degerler.items() if v is not None}
        if bilinen and max(bilinen.values()) > 0.5:
            k = max(bilinen, key=bilinen.get)
        elif len(degerler) == 1:
            k = next(iter(degerler))
        else:
            continue
        atama.setdefault(k, []).append(i)
    atama = dict(sorted(atama.items()))

    tam_cozum = sum(len(v) for v in atama.values()) == len(isler)
    if durum == "Optimal" and tam_cozum:
        return atama, True
    print(f"    [bilgi] çözücü durumu: {durum}, çözüm tam mı: {tam_cozum}")
    if tam_cozum and len(atama) <= K:
        return atama, False     # süre doldu ama çözücünün bulduğu bir çözüm var
    return yedek, False         # çözücü hiç çözüm bulamadı: sezgisel çözümü kullan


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
    print(f"Model çözülüyor... (çözücü: {type(solver(1)).__name__})")
    atama, kanitlandi = solve(sure, oncul, C)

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
    print("En iyi çözüm mü?  : " + ("evet, kanıtlandı" if kanitlandi
                                    else "kanıtlanmadı (süre sınırı doldu)"))
    print(f"Hat etkinliği     : %{100 * etkinlik:.1f}")
    print(f"Denge kaybı       : %{100 * denge_kaybi:.1f}")
    print(f"Düzgünlük indeksi : {duzgunluk:.1f}")

    Path("outputs").mkdir(exist_ok=True)
    pd.DataFrame(satirlar).to_csv("outputs/milp_cozum.csv", index=False)
    print("Çözüm kaydedildi  : outputs/milp_cozum.csv")


if __name__ == "__main__":
    main()
