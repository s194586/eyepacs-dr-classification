# EyePACS. Zamrożone cechy WideResNet50-2 i bank zdrowych fragmentów

Eksperyment mierzy, czy reprezentacja pretrained poprawia ranking anomalii
przy ustalonych danych referencyjnych i scoringu V2. Starsze eksperymenty
podsumowano oddzielnie. [Podsumowanie V1 i V2](eyepacs_anomaly_research_summary.md)

## Dane i metody

`evaluate_pretrained_patch_anomaly.py` sprawdza SHA-256 etykiet i odtwarza
podział pacjentów zapisany w konfiguracji V2. Referencja zawiera te same
250 oczu treningowych poziomu 0 w tej samej kolejności. Pilotaż zawiera te
same 128 oczu walidacyjnych. Identyfikatory, pacjenci, etykiety i liczby
komórek FOV są porównywane z archiwami. Pełna walidacja używa 5268 oczu
i zachowuje ten sam bank 250 obrazów referencyjnych. Próba techniczna
wybiera deterministycznie 8 oczu referencyjnych i 8 walidacyjnych.

WideResNet50-2 używa wag TorchVision `IMAGENET1K_V1` z weryfikowanym
SHA-256. Podawany jest obraz RGB `crop_resize` 512 × 512 po normalizacji
kanałów ImageNet. Z gotowej specyfikacji transformacji pobierane są
wyłącznie średnie i odchylenia kanałów. Ekstrakcja kończy się po `layer3`.
`layer2` ma 512 × 64 × 64, a `layer3` 1024 × 32 × 32. Wspólna siatka ma
krok 8 px z wyrównaniem rzeczywistych środków komórek, biliniową
interpolacją i powtórzeniem brzegu rzadszej siatki. Kwalifikację określa
geometria V2 Full RGB, ze wsparciem 59 × 59 px wewnątrz FOV. Pozwala
porównać te same komórki i nie stanowi gwarancji, że całe pole recepcyjne
WideResNetu pozostaje w FOV. [Dokumentacja wag TorchVision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html)

| Polecenie | Reprezentacja i wybór banku |
| --- | --- |
| `--protocol matched --bank-selection random` | Wyrównanie, konkatenacja i przestrzenne uśrednienie 3 × 3 zgodnie z geometrią V2. 1536 kanałów lokalnych. |
| `--protocol patchcore --bank-selection random` | Jawne sąsiedztwa 3 × 3 na natywnych siatkach. Adaptacyjne uśrednianie spłaszcza każde sąsiedztwo do 512 składowych na warstwę. Po wyrównaniu i konkatenacji powstaje wektor 1024-elementowy. |
| `--protocol patchcore --bank-selection coreset` | Ta sama reprezentacja. Zamiast jednolitego losowania, dobór najdalszego kandydata w deterministycznej projekcji 128-wymiarowej. Pełne wektory trafiają do banku. |

Po 32 lokalizacje na oko losowane są jednolicie bez powtórzeń z tych
samych kwalifikowanych komórek co w V2. Standaryzację kanałów dopasowuje
się do 8000 kandydatów ze zdrowego treningu. Wektory są normalizowane L2.
Bank 4096 wektorów jest dobierany losowo albo metodą coreset z ziarnem 42.
Scoring liczy dokładny dystans euklidesowy do jednego najbliższego sąsiada
w partiach PyTorch, agregując maksimum, średnią i średnią najwyższych 5%
kwalifikowanych komórek. Mapa pikselowa interpoluje zmierzone komórki ze
wspólną skalą. Obszary poza FOV i bez lokalnego wsparcia pozostają puste.
Mapy są wizualizacją dystansu cech.

Implementacja czerpie z PatchCore ideę lokalnych sąsiedztw, wieloskalowej
reprezentacji, normalnego banku i redukcji coreset. Różnice obejmują dane
EyePACS zamiast MVTec, wejście 512 px, wyrównanie środków siatki,
próbkowanie stałej liczby komórek na obraz, redukcję do 512 składowych
na warstwę już przed wyrównaniem, geometrię FOV i normalizację V2.
Greedy coreset używa pojedynczego losowanego punktu startowego i wektora
minimalnych odległości zamiast macierzy wszystkich par. Pipeline używa
dystansów PyTorch zamiast indeksu FAISS i nie stosuje gaussowskiego
wygładzania map. Zatem jest to osobny baseline inspirowany PatchCore.
[Artykuł Roth i in.](https://arxiv.org/abs/2106.08265) · [Kod agregacji](https://github.com/amazon-science/patchcore-inspection/blob/main/src/patchcore/patchcore.py) · [Kod samplera](https://github.com/amazon-science/patchcore-inspection/blob/main/src/patchcore/sampler.py)

## Wyniki pilotażu z 25 listopada 2026

Każdy wariant miał 128 oczu, 34 dodatnie i częstość DR 0,2656.
Punkt końcowy to poziom 0 względem 1–4. Eksploracyjny wariant po
wykluczeniu 9 oczu poziomu 1 obejmuje 119 oczu i częstość 0,2101.
W tabeli porównania użyto lokalnego `MAX` odpowiadającego pełnowalidacyjnemu
wynikowi referencyjnemu V2. Średnia i top 5% są w pełnych raportach obok
krzywych ROC i PR oraz rozkładów per poziom dla obu punktów końcowych.

| Wariant MAX | ROC-AUC | AP | AUC 0 vs 1 | AUC 0 vs 2 | AUC 0 vs 3 | AUC 0 vs 4 | AUC / AP dla 0 vs 2–4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Archiwum V1 | 0,4931 | 0,3037 | 0,6749 | 0,4558 | 0,1489 | 0,5284 | 0,4277 / 0,2326 |
| Archiwum V2 Full RGB | 0,5447 | 0,2877 | 0,2872 | 0,6669 | 0,4539 | 0,6348 | 0,6374 / 0,2785 |
| WRN z protokołem V2 | 0,6568 | 0,4028 | 0,5177 | 0,7144 | 0,6596 | 0,7057 | 0,7068 / 0,3746 |
| PatchCore, bank losowy | 0,6874 | 0,4371 | 0,6631 | 0,6708 | 0,7305 | 0,8227 | 0,6962 / 0,3461 |
| PatchCore, coreset | 0,6589 | 0,4129 | 0,6253 | 0,6506 | 0,7730 | 0,6986 | 0,6711 / 0,3191 |

WRN z protokołem V2 miał względem V2 Full RGB sparowany przyrost AUC
0,1120 i AP 0,1151. Percentylowe przedziały 95% z 1000 bootstrapów
po pacjentach wyniosły odpowiednio [−0,0190, 0,2408] i [−0,0145, 0,2603].
Zmiana agregacji na PatchCore przy banku losowym zwiększyła AUC MAX
o 0,0307 [−0,0437, 0,1049]. Zamiana banku losowego na coreset
zmieniła je o −0,0285 [−0,0835, 0,0284]. Dla top 5% układ jest inny.
AP w kolejności WRN z protokołem V2, PatchCore losowy i coreset wyniosła
0,4283, 0,4631 i 0,4777. Brak ustalonej przewagi coresetu. Na poziomach
3 i 4 były po trzy obrazy. Dalsza pełna walidacja ma sens jako
porównanie z ustalonym MAX i punktem końcowym 0 vs 1–4. Pozostałe
agregacje, wariant 0 vs 2–4 i coreset pozostają analizami dodatkowymi.
Porównanie zachowuje scoring i dane, ale nowe cechy różnią się także
architekturą, liczbą kanałów, polem recepcyjnym i normalizacją wejścia.

| Wariant | Bank | GPU peak allocated | Wczytanie i ekstrakcja referencji | Dopasowanie banku | Walidacja z I/O | Obliczenia na oko |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| WRN z protokołem V2 | 4096 × 1536, 24 MiB | 0,234 GiB | 20,0 s | 0,12 s | 10,4 s | 11,1 ms |
| PatchCore, bank losowy | 4096 × 1024, 16 MiB | 0,304 GiB | 19,8 s | 0,07 s | 10,6 s | 11,5 ms |
| PatchCore, coreset | 4096 × 1024, 16 MiB | 0,304 GiB | 19,7 s | 0,48 s | 10,4 s | 10,5 ms |

Czas obliczeń obejmuje transfer batcha, ekstrakcję i kNN z synchronizacją
CUDA. Czas walidacji z I/O obejmuje zapis pięciu przykładów. Raporty
zawierają dodatkowo szczytową pamięć zarezerwowaną i liczbę dystansów.
Przeszło 31 testów, w tym 6 nowych. Próba CUDA przeszła na 8 zdrowych
referencjach, 8 oczach walidacyjnych i banku 64 wektorów.

[WRN/V2](../results/pretrained_patch_anomaly/pilot_matched_random_20261125T010924_498628Z/) · [PatchCore losowy](../results/pretrained_patch_anomaly/pilot_patchcore_random_20261125T011032_865230Z/) · [Coreset](../results/pretrained_patch_anomaly/pilot_patchcore_coreset_20261125T011140_741506Z/) · [Porównanie sparowane](../results/pretrained_patch_anomaly/pilot_comparison_20261125T011347_624251Z/paired_protocol_comparison.json) · [Audyt zachowania plików](../results/pretrained_patch_anomaly/pilot_comparison_20261125T011347_624251Z/preservation_audit.json)

## PowerShell

Domyślne wagi są zapisane pod `results/pretrained_weights/` i mają
sprawdzaną pełną sumę SHA-256. Każde polecenie tworzy nowy katalog pod
`results/pretrained_patch_anomaly/`. Zapis obejmuje manifesty, `bank.npz`,
wyniki per oko, `metrics.json`, `run_config.json` i przykłady PNG/NPZ.

```powershell
# Run this block from the repository root.
$Python = '.\.venv\Scripts\python.exe'
$Eval = 'scripts/evaluate_pretrained_patch_anomaly.py'

# Testy i mała próba techniczna
& $Python -B -m unittest -v tests.test_pretrained_patch_anomaly tests.test_feature_anomaly tests.test_frozen_v2
& $Python -B $Eval --scope smoke --device cuda --bank-size 64 --workers 0 --bootstrap-draws 30

# Pełna walidacja po przeglądzie pilotażu
& $Python -B $Eval --scope full --device cuda --protocol matched --bank-selection random
& $Python -B $Eval --scope full --device cuda --protocol patchcore --bank-selection random

# Dodatkowa analiza wrażliwości na dobór banku
& $Python -B $Eval --scope full --device cuda --protocol patchcore --bank-selection coreset
```
