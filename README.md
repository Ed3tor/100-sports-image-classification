# 100 Sports – képosztályozás CNN-nel

Beadandó a *Bevezetés az adattudományba* és a *Gépi tanulás a gyakorlatban* tárgyakhoz.

A feladat egy konvolúciós neurális háló készítése, ami egy képről megmondja, a 100 sportág közül melyik
látható rajta. PyTorch-ot használtam, az adathalmaz a
[100 Sports (HES-XPLAIN/SportsImageClassification)](https://huggingface.co/datasets/HES-XPLAIN/SportsImageClassification).

A teljes megoldás a [`sports_classification.ipynb`](sports_classification.ipynb) notebookban van, a
futtatás kimeneteivel együtt.

**Eredmény:** a teszthalmazon 0.970 makro F1, 97% pontosság.

## Adathalmaz

| halmaz | képek | kép / osztály |
|---|---|---|
| train | 13 493 | 59–191 |
| valid | 500 | 5 |
| test | 500 | 5 |

224×224-es RGB képek, 100 osztály. A fő nehézség, hogy osztályonként kevés a tanítókép, és az osztályok
mérete is eltér egymástól.

## Megoldás

**Adattisztítás** (csak a tanítóhalmazon):
- egyszerű ellenőrzés: kiterjesztés, fájlméret, megnyitható-e a kép (1 hibás fájl, egy `.lnk`),
- képminőség OpenCV-vel: élesség, kontraszt, világosság (15 kép),
- duplikátumok perceptuális hash-sel (dHash) (7 kép, ebből 2 a teszt/valid halmazban is szerepelt),
- gyanús címkék az előtanított háló jellemzővektorai alapján (112 kép).

**Új feature-ök:** 10 jellemző a képek színeiből és éleiből (pl. zöld, kék, fehér pixelek aránya), ezek
második bemenetként mennek a hálóba.

**Normalizálás:** a képeknél ImageNet-átlag és -szórás, a feature-öknél `StandardScaler`.

**A kevés kép kezelése:**
- transfer learning: ImageNeten előtanított EfficientNet-B0 törzs,
- augmentation: véletlen kivágás, tükrözés, forgatás, színváltoztatás, Random Erasing,
- osztálysúlyok a veszteségfüggvényben.

**Modell:** az EfficientNet-B0 után 2 saját konvolúciós réteg (512 és 256 szűrő), egy 2 rétegű ág a
feature-öknek (32, 32), és 3 teljesen összekötött réteg (512, 256, 128), BatchNorm és Dropout rétegekkel.
Ez 7 saját rejtett réteg, kb. 6,2 millió paraméter.

**Tanítás:** két fázisban. Először csak a saját rétegek tanultak befagyasztott törzzsel (10 epoch), utána
az egész háló kisebb learning rate-tel (25 epoch). AdamW optimalizálót, `ReduceLROnPlateau` ütemezést és
early stoppingot használtam.

## Eredmények

RTX 2060 SUPER GPU-n futott, a tanítás kb. 71 perc volt.

| metrika (teszt) | érték |
|---|---|
| pontosság | 0.970 |
| makro precision | 0.975 |
| makro recall | 0.970 |
| makro F1 | 0.970 |
| top-5 pontosság | 0.996 |

| halmaz | makro F1 |
|---|---|
| train (augmentation nélkül) | 0.999 |
| valid | 0.970 |
| test | 0.970 |

Az 500 tesztképből 15-öt sorolt rossz osztályba. Ezek főleg hasonló sportágak voltak, pl. sidecar racing
és motorcycle racing, bmx és motorcycle racing, ultimate és lacrosse. A Grad-CAM ábrákon látszik, hogy
ilyenkor a modell gyakran a háttérre (pálya, víz, hó) figyelt.

## Konklúzió

- A transfer learning és az augmentation együtt elég volt ahhoz, hogy osztályonként ~135 képpel is jól
  tanuljon a modell. A finomhangolás hozta a legnagyobb javulást (validációs F1: 0.866 → 0.970).
- A tanító és a teszt eredmény között kicsi a különbség, a modell nem tanult túl.
- A tisztítás során kiderült, hogy 2 tanítókép a teszt/valid halmazban is benne volt, ezeket kivettem.
- A validációs veszteség a tanítás végéig csökkent, ezért a learning rate nem csökkent, és az early
  stopping sem állította le korábban a tanítást. A végén a legjobb epoch súlyai lettek visszatöltve.
- A hibák a hasonló sportágak között vannak. Nagyobb felbontás, erősebb törzs vagy több kép segíthetne.

## Futtatás

1. PyTorch telepítése GPU-támogatással (a pontos parancs a [pytorch.org](https://pytorch.org/get-started/locally/)
   oldalon van), pl. CUDA 12.6-hoz:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

2. A többi csomag:

```bash
pip install -r requirements.txt
```

3. A `sports_classification.ipynb` megnyitása és az összes cella futtatása. Az adathalmazt (~376 MB) a
   notebook letölti a `data/` mappába.

Gyors próba kis részhalmazon (`QUICK=1`):

```bash
QUICK=1 jupyter nbconvert --to notebook --execute sports_classification.ipynb --output quick_test.ipynb
```
