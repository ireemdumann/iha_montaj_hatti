import pandas as pd
import simpy

AY_DAKIKA = 9000        # 20 gün x 450 dk
ISINMA = 9000      
IHA_SAYISI = 100      # hattın önünde bekleyen yeterince gövde

# İrem'in çözümünden istasyon süreleri
df = pd.read_csv("outputs/dengeli_cozum.csv")
SURELER = df.groupby("istasyon")["sure_dk"].sum().to_dict()
print("İstasyon süreleri:", SURELER)

bitisler = []         # her İHA'nın bitiş zamanı

def iha(env, no, istasyonlar):
    for k in SURELER:
        with istasyonlar[k].request() as istek:
            yield istek
            yield env.timeout(SURELER[k])
    bitisler.append(env.now)

env = simpy.Environment()
istasyonlar = {k: simpy.Resource(env, capacity=1) for k in SURELER}
for no in range(1, IHA_SAYISI + 1):
    env.process(iha(env, no, istasyonlar))
env.run(until=ISINMA + AY_DAKIKA)

sayilan = [t for t in bitisler if t > ISINMA]
print("Isınma sonrası bir ayda biten İHA:", len(sayilan))
print("İrem'in hesabı:", round(AY_DAKIKA / max(SURELER.values()), 1))