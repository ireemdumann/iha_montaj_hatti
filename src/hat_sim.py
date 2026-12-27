import random
import pandas as pd
import simpy

AY_DAKIKA = 9000      # 20 gün x 450 dk
ISINMA = 9000         # ilk ay: hat dolsun, sayma
IHA_SAYISI = 100      # hattın önünde bekleyen yeterince gövde
SAPMA = 0.20          # süreler ortalamadan en fazla %20 sapar (varsayım)
ARIZA_ARALIGI = 2400  # MTBF: 40 saat (varsayım)
ONARIM_SURESI = 30   # MTTR: 30 dk (varsayım)

# İrem'in çözümünden istasyon süreleri
df = pd.read_csv("outputs/dengeli_cozum.csv")
SURELER = df.groupby("istasyon")["sure_dk"].sum().to_dict()

def rastgele_sure(k):
    ort = SURELER[k]
    return random.triangular(ort * (1 - SAPMA), ort * (1 + SAPMA), ort)
def islem_suresi(k):
    sure = rastgele_sure(k)
    if random.random() < sure / ARIZA_ARALIGI:
        sure += random.expovariate(1 / ONARIM_SURESI)  # onarım süresini ekle
    return sure
def iha(env, alan, makine, bitisler):
    onceki = None
    for k in SURELER:
        yer = alan[k].request()          # sonraki istasyonun alanında yer iste
        yield yer
        if onceki:                       # yer bulundu: eski istasyonu boşalt
            alan[onceki[0]].release(onceki[1])
            makine[onceki[0]].release(onceki[2])
        sira = makine[k].request()       # montaj yerinin boşalmasını bekle
        yield sira
        yield env.timeout(islem_suresi(k))  # işlem süresi kadar zaman geçir
        onceki = (k, yer, sira)
    alan[onceki[0]].release(onceki[1])
    makine[onceki[0]].release(onceki[2])
    bitisler.append(env.now)

def simule(tohum, tampon):
    random.seed(tohum)
    bitisler = []
    env = simpy.Environment()
    alan = {k: simpy.Resource(env, capacity=tampon+1) for k in SURELER}
    makine = {k: simpy.Resource(env, capacity=1) for k in SURELER}
    for no in range(IHA_SAYISI):
        env.process(iha(env, alan, makine, bitisler))
    env.run(until=ISINMA + AY_DAKIKA)
    return len([t for t in bitisler if t > ISINMA])

for tampon in [0, 1, 2, 100]:
    sonuclar = [simule(t, tampon) for t in range(1, 31)]
    ort = sum(sonuclar) / len(sonuclar)
    print(f"Tampon {tampon:>3}: ortalama {ort:.2f} | en kötü {min(sonuclar)} | en iyi {max(sonuclar)}")