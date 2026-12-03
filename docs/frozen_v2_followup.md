# EyePACS — trzy eksperymenty z zamrożonym autoenkoderem V2

Punkt odniesienia to `full_512_seed42_01/best_model.pt` z epoki 29. Model ma
446 499 parametrów. Najniższe healthy-validation masked L1 wyniosło 0,013171,
a końcowe train masked L1 0,013359. Raport V2 z czterech masek obejmuje 5268
obrazów walidacyjnych i częstość DR 0,2663. Archiwalne wyniki służą do
porównań na tych samych oczach.

| Metoda archiwalna | ROC-AUC | AP |
| --- | ---: | ---: |
| V2 `mean` | 0,4703 | 0,2582 |
| V2 `top5pct` | 0,4769 | 0,2615 |
| V2 `patch_max` | 0,4945 | 0,2649 |
| V2 `patch_topk` | 0,4912 | 0,2652 |
| V1 `local_knn_top5pct_mean` | 0,5382 | 0,2928 |

U wszystkich metod wyższy wynik oznacza większą anomalię. Jako główne
porównania można stosować ustalone wcześniej `top5pct` dla reszt i
`local_knn_top5pct_mean` dla kNN. Pilotaż służy do kontroli pokrycia, map,
powtarzalności i kosztu. Wielokrotne porównania na tej samej walidacji są
eksploracyjne. Etykiety poziomu DR dotyczą całego obrazu. Podejrzane
struktury na mapach wymagają osobnych adnotacji do oceny lokalizacji.

## 1. Wrażliwość na brzeg siatkówki

Dla każdego oka jedna rekonstrukcja z czterech masek daje mapę reszt L1.
Ta sama mapa i to samo pokrycie służą wszystkim wariantom. Euklidesowa
transformata odległości uwzględnia piksele tła wewnątrz kadru oraz
jednopikselową ramkę tła dookoła. Maska oceny zachowuje piksele o odległości
większej od 0, 8, 16, 24 lub 32 px na obrazie 512 × 512. Wariant 0 px
korzysta bezpośrednio z czterech oryginalnych agregacji. Dla wariantów
erodowanych nadal obowiązuje co najmniej 50% kwalifikowanej powierzchni
w każdym oknie 32 × 32. Jeśli nie ma takiego okna, wyniki okienkowe są puste,
a dostępne wyniki pikselowe są zachowywane.

Raport zawiera na obraz i łącznie udział wykluczonych pikseli w FOV oraz
udział sumy wykluczonych reszt w sumie reszt w oryginalnym FOV. Podaje też
średnie tych udziałów po obrazach i według poziomu DR. Silne reszty u
brzegu mogą wynikać ze struktur anatomicznych, jakości zdjęcia lub geometrii
maski. Erozja może też usunąć rzeczywiste zmiany obwodowe. To analiza
wrażliwości oceny obrazu.

**Tarcza nerwu wzrokowego.** Repozytorium nie zawiera zweryfikowanego
lokalizatora. Konserwatywny wariant do osobnej weryfikacji to wykrycie
głównych naczyń, głosowanie na miejsce zbiegu ich kierunków i akceptacja
tylko pojedynczego kandydata ze zgodnym zarysem oraz położeniem w FOV.
Jasność mogłaby wspierać zgodnego kandydata jako pomocniczy sygnał.
Wysięki, nierównomierne oświetlenie, rozmycie i ucięcie kadru mogą zaburzać
obydwa sygnały. Przed wykluczaniem tarczy potrzebny jest przegląd nakładek
na oznaczonych obrazach o różnej jakości i nasileniu DR, raport błędów
i możliwość wstrzymania decyzji dla niepewnych lokalizacji. Wykluczenie
tarczy oraz wariant łączony odłożono. [Foracchia i in., metoda oparta na geometrii naczyń](https://pubmed.ncbi.nlm.nih.gov/15493687/)

## 2. Cechy zamrożonego enkodera

- `full_rgb` podaje pełny RGB i zerowy kanał maski. Jest to wejście poza
  rozkładem maskowanego treningu. Ocenia komórki o pełnym wsparciu w FOV.
- `masked` używa tej samej funkcji losowania masek co trening. Dla każdego
  oka powstaje jedna deterministyczna maska na podstawie ziarna checkpointu,
  identyfikatora obrazu i epoki 0. Rozmiar okna i zadana frakcja pochodzą ze
  stanu treningu. Obrazy referencyjne i walidacyjne mają tę samą procedurę.
  Ukryty RGB jest zerowany przed pierwszą konwolucją.
- `discrepancy` jest osobnym wariantem opcjonalnym. Porównuje cechy
  pierwotnego RGB i mozaiki rekonstrukcji z czterech masek, z oryginalnym RGB
  poza FOV. Oba przebiegi enkodera używają zerowego kanału maski. Wynik to
  średni bezwzględny błąd kanałów cech, agregowany przez średnią, maksimum
  i top 5% komórek. Mozaika może wprowadzać artefakty granic okien. Ten
  wariant nie dopasowuje rozkładu i nie tworzy banku.

Numeracja etapów w raporcie zaczyna się od 1. Etap 2 ma wymiary
64 × 128 × 128 i konwolucyjne pole recepcyjne 19 × 19 px. Etap 3 ma
128 × 64 × 64 i pole 43 × 43 px. Lokalne wektory łączą oba etapy na
siatce etapu 3. Etap 2 jest próbkowany dokładnie w środkach komórek etapu 3.
Domyślny pooling 3 × 3 daje maksymalne wsparcie konwolucyjne 59 × 59 px
na siatce o kroku 8 px. Komórka wypada z oceny, jeśli jej wsparcie
dotyka ukrytego piksela, tła lub dopełnienia obrazu. GroupNorm wykorzystuje
również statystyki z innych pozycji w danym obrazie, więc filtr eliminuje
bezpośredni kontakt konwolucji z maską i nie izoluje komórek od wpływu
maskowania na normalizację. `masked` ocenia mniej lokalizacji niż
`full_rgb`, co wpływa szczególnie na maksimum i top 5%. Zmiany
chorobowe ukryte przez maskę mogą zostać pominięte.

Domyślnie każda procedura dopasowuje odrębne referencje na tych samych
250 deterministycznie wybranych obrazach `train` z poziomem 0.
Wykorzystywane są funkcje V1 dla losowania 32 komórek na obraz, standaryzacji
kanałów, normalizacji L2 i banku do 4096 wektorów o 192 składowych. Lokalne
wyniki to maksimum i średnia 5% największych odległości do sąsiada
(domyślnie `k=1`). Globalny wynik to odległość Mahalanobisa z estymacją
Ledoit–Wolfa, po uśrednieniu cech etapu 3 w kwalifikowanych komórkach.
Archiwalny globalny wariant V1 użył 18 070 obrazów do referencji.
Względem V1 różnią się też rozdzielczość, enkoder, geometria komórek
i dane wejściowe. Sparowanie pacjentów umożliwia porównanie rankingów
i nie identyfikuje przyczyny ich różnic.

Obrazy bez kwalifikowanych komórek mają puste wyniki i jawny licznik.
W porównaniu używa się części wspólnej wyników skończonych. Przykłady
pokazują RMS aktywacji etapów 2 i 3 oraz mapę odległości albo rozbieżności.
Raport zapisuje statystyki pokrycia i ukrycia, rzeczywiste rozmiary
banków, liczbę odległości, rozmiar fragmentu macierzy odległości
i szczytową pamięć CUDA procesu. Pamięć CUDA jest mierzona przez PyTorch.
Na CPU raport podaje rozmiar banku i maksymalny rozmiar fragmentu macierzy,
bez pomiaru całkowitego RSS.

## 3. Sparowane porównanie 4 i 16 masek

Dwa przebiegi używają tego samego checkpointu, porządku oczu, przygotowania
obrazu, rozmiaru okna, nominalnej frakcji maskowania 25% i agregacji.
Każdy piksel FOV jest mierzony raz w wariancie 4 i cztery razy w wariancie
16. Pierwszy cykl w wariancie 16 pokrywa się z wariantem 4. Kolejne cykle
przesuwają siatkę przez istniejącą implementację i pozwalają porównać
mapę z jednego cyklu z jej uśrednieniem po czterech zależnych cyklach.

Raport podaje różnice sparowane ROC-AUC i AP, korelację rang Spearmana
dla czterech agregacji, resztę średnią oraz MAE, RMSE i korelację Pearsona
między mapami w tych samych pikselach. Miara szwu porównuje średni skok
reszty w poprzek linii pierwotnej siatki ze średnią dwóch sąsiednich
skoków, przy komplecie czterech pikseli FOV. Opisuje artefakty związane
z pierwotną siatką. Przesunięte artefakty można obejrzeć na sparowanych
mapach ze wspólną skalą oraz mapie różnic. Domyślnie oba widoki
reszt i widok różnicy stosują zakres od 0 do 0,4, dobrany do zakresu
reszt widocznego w próbie technicznej. Zegar po rozgrzewce mierzy
generowanie masek, inferencję, składanie map i scoring. Kolejność
wariantów zmienia się pomiędzy batchami, z synchronizacją CUDA. Czas
nie obejmuje wczytywania plików, zapisu figur ani bootstrapu.

Podanie `--baseline-report` dodaje archiwalne wyniki czterech masek dla
dokładnie tych samych oczu, po sprawdzeniu SHA-256 checkpointu, epoki,
pełnej listy oczu, pacjentów i etykiet. Raport historyczny nie zawiera
map dla każdego oka, czasów inferencji ani zapisu AMP. Bieżąca para
zapewnia komplet tych pomiarów. Zgodność punktacji z archiwum jest
raportowana jako osobne porównanie, w tym przez maksymalną różnicę.

## Kolejność i polecenia PowerShell

Najpierw uruchom sparowany pilotaż masek, potem analizę brzegu i cechy na
tym samym podzbiorze 128 obrazów. Wybór podzbioru uwzględnia poziom DR
i ziarno 42 z checkpointu. Jeśli kontrola pokrycia, map i kosztu przejdzie,
uruchom pełną walidację w tej samej kolejności. Trzy polecenia są
niezależne. Domyślnie każde tworzy osobny katalog z czasem UTC w nazwie.
Po podaniu `--output-dir` ścieżka nowego katalogu musi znajdować się pod
`results/autoencoder_v2/`.

```powershell
# Run this block from the repository root.
$Python = '.\.venv\Scripts\python.exe'
$Eval = 'scripts/evaluate_frozen_v2.py'
$Checkpoint = 'results/autoencoder_v2/full_512_seed42_01/best_model.pt'
$V2Report = 'results/autoencoder_v2/full_512_seed42_01/validation_quick_20261123T215223_240775Z'
$V1Report = 'results/autoencoder_features/ae256_long_seed42'
$Common = @('--checkpoint', $Checkpoint, '--device', 'cuda', '--batch-size', '1', '--pattern-batch-size', '2')

# Pilot walidacyjny. Każdy wiersz można uruchomić osobno.
& $Python $Eval patterns @Common --max-validation-samples 128 --baseline-report $V2Report
& $Python $Eval border   @Common --max-validation-samples 128
& $Python $Eval features @Common --max-validation-samples 128 --v1-report $V1Report

# Pełna walidacja po przeglądzie pilota.
& $Python $Eval patterns @Common --max-validation-samples 0 --baseline-report $V2Report
& $Python $Eval border   @Common --max-validation-samples 0
& $Python $Eval features @Common --max-validation-samples 0 --v1-report $V1Report

# Opcjonalne porównanie cech oryginału i mozaiki.
& $Python $Eval features @Common --protocol discrepancy --max-validation-samples 128

# Testy nowych funkcji oraz wcześniejszych ścieżek scoringu i inferencji.
& $Python -B -m unittest -v tests.test_frozen_v2 tests.test_feature_anomaly tests.test_anomaly_scoring tests.test_inpainting_autoencoder.InpaintingInferenceTests
```

## Artefakty i interpretacja

| Katalog domyślny pod `results/autoencoder_v2/frozen_followup/` | Dodatkowe dane |
| --- | --- |
| `patterns_<UTC>/` | `timings.csv` oraz mapy 4, 16 i ich różnic, z pokryciem w NPZ |
| `border_<UTC>/` | udziały wykluczenia, przykłady erozji i transformata odległości w NPZ |
| `features_<UTC>/` | `reference_*_used.csv` dla kNN, rozmiar banku, koszt i mapy etapów |

W każdym katalogu `run_config.json` zapisuje konfigurację, ziarna,
pochodzenie checkpointu i wersje środowiska. `validation_used.csv`
zawiera listę oczu. `scores.csv` zawiera wyniki per obraz.
`metrics.json` zawiera ROC-AUC, AP, częstość DR, statystyki według
poziomu 0–4 i AUC dla poziomu 0 względem każdego poziomu DR.

Domyślnie raport liczy przedziały percentylowe 95% z 1000 powtórzeń
bootstrapu po pacjentach. Oczy pacjenta wchodzą razem do losowania,
a oba warianty otrzymują ten sam los dla różnicy ROC-AUC i AP.
Raport podaje liczbę poprawnych losowań i pomija losowania z jedną
klasą. Porównania dotyczą ustalonych checkpointów, masek i banków.
Przedziały są punktowe, bez korekty wielokrotności. Wyniki i przedziały
z walidacji służą do rozwoju metody. Pełna walidacja i zbiór testowy
pozostały poza zakresem wykonanych prób.

## Weryfikacja z 24 listopada 2026

Przeszły 33 ukierunkowane testy automatyczne, w tym 11 nowych. Próby
CUDA wykonały wszystkie trzy eksperymenty i opcjonalny wariant
rozbieżności na tych samych 8 z 5268 obrazów walidacyjnych. Dwa
banki cech użyły po 64 wektory z 8 zdrowych obrazów treningowych.
Średnia liczba ocenianych komórek na oko wyniosła 2272 dla pełnego RGB
i 248 dla wejścia maskowanego. Przykłady PNG i pokrycie w NPZ
zweryfikowano po zapisie. Powtórzenie porównania masek z dwoma
procesami wczytującymi w Windows dało identyczne wyniki.

Punktacja 4 masek odtworzyła archiwalne wartości dla tych samych oczu
z maksymalną różnicą bezwzględną poniżej `1e-15`. Oryginalne
wejście `--preset comprehensive` odtworzyło punktację 16 masek.
Średnia reszta L1 w tej próbie wyniosła 0,01246 dla 4 masek i 0,15749
dla 16. Na jednym z tych ośmiu obrazów osobne pomiary
czterech cykli dały kolejno 0,01875, 0,21738, 0,26365 i 0,29204
w AMP. Powtórzenie w FP32 dało zbliżone wyniki. Różnica dla tego
oka pochodziła głównie z cykli po przesunięciu siatki. To obserwacja
diagnostyczna o resztach na małej próbie.

Artefakty są w `results/autoencoder_v2/frozen_followup/smoke_20261124_9b21098a/`.
`preservation_audit.json` potwierdza zgodność 310 zastanych plików i
obecność 63 katalogów. Porównano SHA-256 dla 270 plików, w tym
14 checkpointów. Dla 40 artefaktów związanych z wcześniejszymi
ewaluacjami testowymi lub podglądami rekonstrukcji sprawdzono metadane plików.

## Opcjonalna inferencja z 16 maskami wyrównanymi do kroku enkodera

`--include-stride-aligned` dodaje do sparowanego porównania trzeci wariant.
Cztery cykle używają przesunięć `(0, 0)`, `(8, 8)`, `(16, 16)` i `(24, 24)`
w kolejności `(y, x)`. Protokół korzysta z siatki 32 px i czterech grup na
cykl. Każdy piksel FOV jest zasłaniany dokładnie raz w cyklu. Pierwszy
cykl jest wspólny dla wszystkich trzech metod. Dla wejść 512 × 512
i ziarna 42 oba warianty 16 masek mają identyczne etykiety grup
odpowiadających sobie kafli w każdym cyklu. Oryginalne przesunięcia
wynoszą `(0, 0)`, `(2, 6)`, `(23, 12)` i `(19, 26)`. Bez flagi porównanie
uruchamia dotychczasowe 4 i 16 masek.

`metrics.json` zawiera ROC-AUC, AP i AUC poziomu 0 względem każdego
poziomu DR dla czterech agregacji. Do porównań wszystkich trzech par
służą m.in. sparowane delty z bootstrapem po pacjentach, MAE i RMSE
map reszt, korelacja Pearsona map i korelacja rang Spearmana wyników.
L1 to średnia bezwzględnych reszt RGB z pomiarów zasłoniętych pikseli.
Pomiar czasu obejmuje maskowanie, inferencję, składanie map i scoring,
po rozgrzewce i z rotacją kolejności wariantów. Raport zapisuje
wyniki i pokrycie osobno w podkatalogach `patterns_4/`, `patterns_16/`
i `patterns_16_aligned/`. Zestawienie oraz wspólne mapy i czasy znajdują
się w nadrzędnym katalogu `patterns_stride_aligned_<UTC>/`.

```powershell
# Run this block from the repository root.
$Python = '.\.venv\Scripts\python.exe'
$Run = 'results/autoencoder_v2/full_512_seed42_01'
$Checkpoint = "$Run/best_model.pt"
$Baseline = "$Run/validation_quick_20261123T215223_240775Z"

# Pełna walidacja sparowana wszystkich trzech wariantów.
& $Python -B scripts/evaluate_frozen_v2.py patterns --include-stride-aligned `
  --checkpoint $Checkpoint --baseline-report $Baseline --max-validation-samples 0 --device cuda --num-workers 2

# Pełna walidacja samego wariantu wyrównanego z dotychczasowego skryptu.
& $Python -B scripts/evaluate_inpainting_autoencoder.py --preset comprehensive --mask-schedule stride-aligned `
  --checkpoint $Checkpoint --max-validation-samples 0 --device cuda --num-workers 2
```

### Pilotaż CUDA z 25 listopada 2026

Wspólna próba zawierała 128 oczu od 128 pacjentów. Liczebności dla
poziomów 0–4 wyniosły odpowiednio 94, 9, 19, 3 i 3. Częstość DR
wyniosła 0,2656. Poniższe ROC-AUC i AP dotyczą wcześniej ustalonego
scoringu `top5pct`.

| Wariant | Średnie L1 | ROC-AUC | AP | Czas ms/oko |
| --- | ---: | ---: | ---: | ---: |
| Oryginalne 4 | 0,01240 | 0,4991 | 0,3156 | 19,0 |
| Oryginalne 16 | 0,16949 | 0,4443 | 0,2902 | 69,0 |
| Wyrównane 16 | 0,01274 | 0,5044 | 0,3214 | 68,5 |

Średnie MAE między mapami czterech masek i oryginalnych 16 wyniosło
0,15716, a korelacja Pearsona 0,125. Dla czterech masek i wyrównanych
16 było to 0,00424 i 0,796. Sparowana różnica ROC-AUC `top5pct` między
wyrównanymi 16 i czterema maskami wyniosła +0,0053, z 95% przedziałem
od −0,0238 do +0,0321. Poprawa zgodności map jest widoczna w próbie,
a przewaga w rankingu DR pozostaje nieustalona.

Zapisano cały pilotaż pod `results/autoencoder_v2/frozen_followup/patterns_stride_aligned_20261125T003741_470544Z/`.
Testy regresyjne sprawdziły m.in. wspólny pierwszy cykl, identyczne
przypisania grup w obu harmonogramach 16 masek, uśrednianie wyłącznie
pomiarów zasłoniętych pikseli i pokrycie. Przeszło 20 testów.
Przeprowadzono jeden przebieg na 128 obrazach walidacyjnych.
