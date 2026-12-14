# 100 Sports – képosztályozás konvolúciós neurális hálóval

Beadandó projekt a *Bevezetés az adattudományba* és a *Gépi tanulás a gyakorlatban* tárgyakhoz.

**Feladat:** egy kép alapján felismerni, hogy a 100 sportág közül melyik látható rajta, konvolúciós
neurális hálóval (**PyTorch**).

**Adathalmaz:** [100 Sports – HES-XPLAIN/SportsImageClassification](https://huggingface.co/datasets/HES-XPLAIN/SportsImageClassification)

A teljes megoldás egyetlen notebookban van: [`sports_classification.ipynb`](sports_classification.ipynb).
A cellák kimenetei (ábrák, táblázatok, metrikák) a végső futtatás után a fájlban maradtak, így GitHubon
futtatás nélkül is megtekinthetők.

---

## Tartalom

1. [Az adathalmaz és a kihívás](#1-az-adathalmaz-és-a-kihívás)
2. [A megoldás menete](#2-a-megoldás-menete)
3. [A modell](#3-a-modell)
4. [Tanítás](#4-tanítás)
5. [Kiértékelés](#5-kiértékelés)
6. [Eredmények](#6-eredmények)
7. [Konklúzió](#7-konklúzió)
8. [Futtatás](#8-futtatás)
9. [A követelmények teljesítése](#9-a-követelmények-teljesítése)

---

## 1. Az adathalmaz és a kihívás

| halmaz | képek száma | képek / osztály |
|---|---|---|
| train | 13 493 | 59 – 191 (átlag ~135) |
| valid | 500 | 5 |
| test | 500 | 5 |

- 100 osztály (sportág), 224×224-es RGB képek, előre szétválasztott tanító / validációs / teszt halmaz.
- **A fő kihívás: osztályonként kevés kép van.** Egy nulláról tanított CNN-nek ennyi adat 100 osztályhoz
  nagyon kevés, könnyen túltanul.
- Az osztályok nem teljesen kiegyensúlyozottak (kb. 3-szoros különbség a legkisebb és legnagyobb között).
- Vannak vizuálisan nagyon hasonló osztályok (pl. különböző lovas, motoros, jeges/havas sportok).

**A kihívás kezelése („trükkök”):**

1. **Transfer learning:** az ImageNeten előtanított EfficientNet-B0 törzs már ismer általános vizuális
   jellemzőket (éleket, textúrákat, formákat, tárgyakat). Erre építünk saját rétegeket.
2. **Adatbővítés (data augmentation):** minden epochban a képek véletlenszerűen módosított változatait
   látja a háló (vágás, tükrözés, forgatás, színtorzítás, Random Erasing). Így gyakorlatilag végtelen
   sok különböző tanítómintát kapunk.
3. **Osztálysúlyozás** a veszteségfüggvényben, a kiegyensúlyozatlanság ellen.
4. **Kétfázisú tanítás:** először csak az új rétegek tanulnak, utána kis tanulási rátával az egész háló.
5. **Regularizáció:** Dropout, BatchNorm, súlycsökkentés (AdamW), címkesimítás (label smoothing), early stopping.

## 2. A megoldás menete

```
letöltés ─► EDA ─► egyszerű hibaszűrés ─► komplex hibaszűrés ─► új feature-ök ─► normalizálás + bővítés
        ─► modell ─► 2 fázisú tanítás ─► tanulási görbék ─► kiértékelés ─► hibaelemzés (Grad-CAM)
```

### Adattisztítás

| lépés | módszer | mit szűr ki |
|---|---|---|
| egyszerű | kiterjesztés, fájlméret, `PIL.Image.verify()` + teljes dekódolás, képméret/színmód | sérült, nem kép fájlok (pl. egy `.lnk` parancsikon a `high jump` mappában), szürkeárnyalatos képek RGB-re alakítása |
| komplex 1 | **OpenCV**: Laplace-variancia (élesség), szürke szórás (kontraszt), szürke átlag (expozíció) | elmosódott, közel egyszínű, túl sötét vagy beégett képek |
| komplex 2 | **perceptuális hash (dHash)** + Hamming-távolság | duplikátumok a tanítóhalmazon belül, **adatszivárgás** (a valid/test halmazban is szereplő tanítóképek), ellentmondásos címkék |
| komplex 3 | **beágyazás-alapú anomáliadetektálás** (EfficientNet jellemzővektorok, osztály-centroidok, koszinusz-hasonlóság) | valószínűleg rossz címkéjű vagy a sportághoz nem kapcsolódó képek |

A minőségi és a címkeszűrés csak a tanítóhalmazt érinti, a validációs és a teszthalmaz változatlan marad.

### Új feature-ök

10 kézzel tervezett, a sportágak környezetét leíró jellemző (OpenCV, HSV színtér): zöld (pálya), kék
(víz, ég) és fehér (hó, jég) pixelarány, átlagos telítettség és világosság, domináns színárnyalat
(szinusz/koszinusz kódolással), színesség, élsűrűség (Canny), élesség. Ezek **második bemenetként**
kerülnek a hálóba.

### Normalizálás

- képek: [0, 1] skálázás, majd csatornánkénti standardizálás az ImageNet átlagával és szórásával;
- kézi feature-ök: `StandardScaler`, amelyet csak a tanítóhalmazon illesztünk.

## 3. A modell

```
 kép (3×224×224) ─► EfficientNet-B0 törzs (előtanított) ─► 1280×7×7
                    ├─► [1] Conv2d 1×1, 512 szűrő + BatchNorm + SiLU
                    ├─► [2] Conv2d 3×3, 256 szűrő + BatchNorm + SiLU
                    └─► Global Average Pooling ─► 256
 kézi feature-ök (10) ─► [3] Linear 32 + ReLU ─► [4] Linear 32 + ReLU ─► 32
                             konkatenáció ─► 288
                    [5] Linear 512 + BatchNorm + ReLU + Dropout(0.4)
                    [6] Linear 256 + BatchNorm + ReLU + Dropout(0.3)
                    [7] Linear 128 + ReLU + Dropout(0.2)
                        Linear 100 (kimenet)
```

- **7 saját rejtett réteg**, amelyeknél szűrőszámot vagy neuronszámot adunk meg (`[1]`–`[7]`), ezen felül
  a törzs 81 konvolúciós rétege.
- **Speciális rétegek:** konvolúció, mélységi szeparálható konvolúció és Squeeze-and-Excitation blokk
  (a törzsben), BatchNorm, Dropout, Global Average Pooling. Leírásuk a notebook 7. fejezetében olvasható.
- Kb. 6,2 millió paraméter (törzs: 4,0 M, saját fej: 2,2 M).

## 4. Tanítás

| | 1. fázis | 2. fázis |
|---|---|---|
| tanítható rész | csak a saját fej (befagyasztott törzs) | a teljes háló |
| optimalizáló | AdamW, lr = 1e-3 | AdamW, fej: 3e-4, törzs: 3e-5 |
| max. epoch | 10 | 25 |

- **Veszteség:** súlyozott kereszt-entrópia, label smoothing = 0.1.
- **Dinamikus tanulási ráta:** `ReduceLROnPlateau` (a validációs veszteség stagnálásakor ×0.3).
- **Early stopping:** a validációs makro F1 figyelésével, a legjobb epoch súlyainak visszaállításával.
- GPU-n vegyes pontosságú (float16, AMP) tanítás.

## 5. Kiértékelés

A teszthalmazon (500 kép, osztályonként 5) mért mutatók:

- pontosság (accuracy), **makro precision, recall és F1**, súlyozott F1, top-5 pontosság;
- osztályonkénti F1 oszlopdiagram, a modell magabiztosságának eloszlása (helyes vs. hibás predikciók);
- **tévesztési mátrix** (100×100) és a leggyakoribb tévesztési párok almátrixa;
- a legmagabiztosabb hibás predikciók megjelenítése **Grad-CAM** hőtérképpel, amely megmutatja, hogy a
  modell mely képrészletek alapján döntött.

## 6. Eredmények

> A végső számok a notebook teljes (GPU-s) futtatása után kerülnek ide.

| metrika | teszt |
|---|---|
| pontosság | – |
| makro precision | – |
| makro recall | – |
| **makro F1** | – |
| top-5 pontosság | – |

## 7. Konklúzió

> A végső futtatás eredményei alapján kerül kitöltésre.

## 8. Futtatás

### Környezet

Python 3.10+ ajánlott. A tanítás GPU-n kb. 10–20 perc, CPU-n több óra.

**1. PyTorch telepítése GPU-támogatással** (Windows és Linux, NVIDIA kártya). A pontos parancs a
[pytorch.org](https://pytorch.org/get-started/locally/) oldalon választható ki, például CUDA 12.6-hoz:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

**2. A többi csomag:**

```bash
pip install -r requirements.txt
```

**3. Ellenőrzés, hogy a PyTorch látja-e a GPU-t:**

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### A notebook futtatása

Nyisd meg a `sports_classification.ipynb` fájlt (VS Code vagy Jupyter), és futtasd az összes cellát
(*Run All*). Az adathalmazt (~376 MB) az első cella automatikusan letölti a `data/` mappába, a betanított
modell a `models/` mappába kerül (egyik sincs verziókezelve).

Gyors kipróbálás kis részhalmazon (pár perc, a kódot ellenőrzi, a modell itt még nem tanul meg semmit):

```bash
QUICK=1 jupyter nbconvert --to notebook --execute sports_classification.ipynb --output quick_test.ipynb
```

## 9. A követelmények teljesítése

| szempont | hol |
|---|---|
| hibás képek kezelése egyszerű algoritmikus úton | 3. fejezet |
| hibás, irreleváns, megtévesztő képek kezelése komplexebb módon (cv2) | 4. fejezet (cv2 minőség, dHash, beágyazás) |
| új, releváns feature létrehozása | 5. fejezet (10 képjellemző, második bemenetként) |
| normalizálás | 6. fejezet |
| adatfeltárás vizualizálása | 2., 4. és 5. fejezet |
| legalább 5, illetve 7 rejtett réteg | 7. fejezet (7 saját + a törzs rétegei) |
| speciális rétegek | 7. fejezet (konvolúció, BatchNorm, Dropout, GAP, SE-blokk) |
| dinamikus learning rate | 8. fejezet (`ReduceLROnPlateau`, differenciális lr) |
| early stopping | 8. fejezet |
| a tanítás vizualizálása | 9. fejezet (tanulási görbék) |
| over-/underfitting vizsgálata | 9. fejezet |
| a teljesítmény vizuális kiértékelése | 10. fejezet |
| nem csak pontosság (precision, recall, F1, top-5) | 10. fejezet |
| tévesztési mátrix | 10. fejezet |
| F1 ≥ 0,85 / 0,9 | 10. és 12. fejezet |
| az adathalmaz kihívásának kezelése (kevés kép / osztály) | transfer learning, adatbővítés, osztálysúlyok |
| hibásan osztályozott példák magyarázata | 11. fejezet (Grad-CAM) |
| dokumentáció | ez a README és a notebook markdown cellái |

## A repository szerkezete

```
.
├── sports_classification.ipynb   # a teljes megoldás (adatelőkészítés, modell, tanítás, kiértékelés)
├── requirements.txt              # szükséges Python csomagok
├── README.md
└── .gitignore                    # data/ és models/ kizárva
```
