"""İş listesini okuyan ve doğrulayan modül.

Projedeki diğer bütün dosyalar veriyi buradan alacak. Böylece CSV'nin
nasıl okunduğu tek bir yerde tanımlı olur.
"""

import pandas as pd


def load_tasks(path="data/tasks.csv"):
    """CSV'yi okur, kontrol eder ve sözlükler halinde döndürür.

    Dönen sözlüklerin hepsinde anahtar iş numarasıdır (id):
        sure[i]     -> i. işin süresi (dk)
        oncul[i]    -> i. işin öncüllerinin listesi, örn. [3, 4]
        ad[i]       -> i. işin adı
        kategori[i] -> i. işin kategorisi
    """
    # dtype=str ve keep_default_na=False: boş öncül hücresi NaN (ondalık) değil
    # boş metin ("") olarak okunsun. Önceki çıktıda gördüğünüz 1.0, 3.0 sorununu çözer.
    df = pd.read_csv(path, dtype={"oncul": str}, keep_default_na=False)

    sure = {}
    oncul = {}
    ad = {}
    kategori = {}
    for row in df.itertuples(index=False):
        i = int(row.id)
        sure[i] = int(row.sure_dk)
        # "3 4" -> [3, 4] ;  "" -> []
        oncul[i] = [int(p) for p in row.oncul.split()]
        ad[i] = row.is_adi
        kategori[i] = row.kategori

    _validate(sure, oncul)
    return sure, oncul, ad, kategori


def _validate(sure, oncul):
    """Verideki hataları erkenden yakalar. Bir sorun varsa açıklayıcı hata verir."""
    for i, t in sure.items():
        if t <= 0:
            raise ValueError(f"{i}. işin süresi pozitif olmalı (şu an {t})")
    for i, preds in oncul.items():
        for p in preds:
            if p not in sure:
                raise ValueError(f"{i}. işin öncülü olan {p} numaralı iş listede yok")
            if p >= i:
                # Kuralımız: öncül her zaman daha küçük numaralı iştir.
                # Bu kural döngü (A, B'den önce; B, A'dan önce) oluşmasını da engeller.
                raise ValueError(f"{i}. işin öncülü {p}; öncül daha küçük numaralı olmalı")


if __name__ == "__main__":
    sure, oncul, ad, kategori = load_tasks()
    print(f"{len(sure)} iş okundu, toplam süre {sum(sure.values())} dk")
    print("18. işin öncülleri:", oncul[18])
