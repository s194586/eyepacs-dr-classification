# EyePACS. Pełna walidacja zamrożonych cech WideResNet i PatchCore

Uzupełnienie [raportu pilotażowego](pretrained_patch_anomaly.md) i
[podsumowania badań V1/V2](eyepacs_anomaly_research_summary.md).
Pełna walidacja objęła 5 268 oczu od 2 634 pacjentów. Rozkład stopni
0–4 wyniósł 3 865 / 367 / 798 / 133 / 105. Częstość DR wynosiła 26,63%.
Każdy wariant używał oryginalnych 250 zdrowych oczu referencyjnych,
8 000 kandydatów na wektory, banku 4 096 wektorów, obrazu 512 px oraz
zamrożonego WideResNet50-2 z wagami ImageNet.

## Wyniki pełnej walidacji

W każdej komórce podano ROC-AUC / AP. Dla punktu eksploracyjnego
wykluczono stopień 1, co pozostawiło 4 901 oczu i 21,14% dodatnich.

| Wariant | Agregacja lokalnego 1-NN | 0 vs 1–4 | 0 vs 2–4 |
| --- | --- | ---: | ---: |
| WRN, protokół V2, bank losowy | MAX | 0,6221 / 0,3689 | 0,6437 / 0,3257 |
| WRN, protokół V2, bank losowy | Średnia | 0,5727 / 0,3135 | 0,5805 / 0,2601 |
| WRN, protokół V2, bank losowy | Top 5% | 0,6284 / 0,3694 | 0,6541 / 0,3279 |
| PatchCore, bank losowy | MAX | 0,6229 / 0,3778 | 0,6485 / 0,3373 |
| PatchCore, bank losowy | Średnia | 0,5750 / 0,3212 | 0,5822 / 0,2686 |
| PatchCore, bank losowy | **Top 5%** | **0,6358 / 0,3863** | 0,6626 / 0,3479 |
| PatchCore, coreset | MAX | 0,6188 / 0,3719 | 0,6461 / 0,3291 |
| PatchCore, coreset | Średnia | 0,5853 / 0,3263 | 0,5961 / 0,2742 |
| PatchCore, coreset | Top 5% | 0,6349 / 0,3854 | 0,6633 / 0,3460 |

Pilotaż wskazał MAX jako agregację porównawczą. Najwyższe wartości AUC
i AP w pełnej walidacji dla głównego punktu końcowego uzyskał wariant
losowy z agregacją top 5%. Wynik ten ustalono retrospektywnie. Dla tego
wariantu audyt obliczył 95% przedziały z 2 000 prób bootstrapu po pacjentach
[0,6155, 0,6565] dla AUC oraz [0,3545, 0,4181] dla AP.
[WRN/V2](../results/pretrained_patch_anomaly/full_matched_random_20261125T015537_773727Z/metrics.json) ·
[PatchCore losowy](../results/pretrained_patch_anomaly/full_patchcore_random_20261125T020112_684100Z/metrics.json) ·
[PatchCore coreset](../results/pretrained_patch_anomaly/full_patchcore_coreset_20261125T020646_659997Z/metrics.json)

## Audyt jakości

Na tych samych zapisanych wynikach PatchCore top 5% AUC/AP wyniosły
0,6621 / 0,4277 wśród 4 626 oczu zachowanych przez manifest i
0,4566 / 0,2418 wśród 642 odrzuconych. U zdrowych oczu wyniki
były zwykle wyższe w grupach EyeQ Usable i Reject niż w grupie Good.
Porównanie opisuje zależność obserwacyjną pomiędzy jakością obrazu,
wynikiem anomalii i składem podgrup. Planowana walidacja porówna
oryginalny bank z bankiem zawierającym wyłącznie zachowane zdrowe
referencje, na identycznym oryginalnym zbiorze walidacyjnym.
[Audyt i polecenia](../results/quality_audit_20261128_4c28c9/REPORT.md) ·
[Metryki i przedziały](../results/quality_audit_20261128_4c28c9/analysis/subgroup_metrics.csv)
