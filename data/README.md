# Data

Nothing in this folder is versioned except this file. Set `BATTERY_DATA_DIR` to keep the data elsewhere.

```bash
python scripts/download_data.py                  # small, cleanly licensed sets (about 0.7 GB)
python scripts/download_data.py --only matr      # 4.9 GB, needed to reproduce the reported prior
python scripts/prepare_data.py                   # unified schema + splits
```

Wheeler et al. is a manual step: put `extractedData.mat` from [DOI 10.57745/OLBXKT](https://doi.org/10.57745/OLBXKT)
in `data/raw/wheeler/`.

## Datasets used

"Cycles" is the range of the last recorded cycle after cleaning. C-rate is the discharge rate during ageing.

| key | cells | chemistry, format | T (°C) | C-rate | cycles | role | licence | source |
|---|---:|---|---|---|---|---|---|---|
| `snl` | 61 | LFP (18), NCA, NMC; 18650 | 15, 25, 35 | 0.5–3 | 385–4565 | pool | CC BY 4.0 | [Zenodo][bl], original on [Battery Archive][ba] [1] |
| `wheeler` | 20 | LFP; 18650 | 50 | not in the summary file | 3100–6800 | pool | CC BY 4.0 | [Recherche Data Gouv][wh] [2] |
| `matr` | 169 | LFP; 18650 | 30 | 4 (81 fast-charge protocols) | 169–2235 | pool | CC BY 4.0 | [Zenodo][bl], original on [data.matr.io][ma] [3, 4] |
| `hnei` | 14 | NMC+LCO; 18650 | 25 | 1.5 | 1092–1123 | pool | CC BY 4.0 | [Zenodo][bl], original on [Battery Archive][ba] [5] |
| `mich` | 40 | NMC111; pouch 2.36 Ah | 25, 45 | 1 | 423–589 | pool | CC BY 4.0 | [Zenodo][bl], original on [Battery Archive][ba] [6] |
| `calce` | 13 | LCO; prismatic | 25 | 0.5, 1 | 632–1577 | **OOD** | CC BY 4.0 (repackaged) | [Zenodo][bl], original at [CALCE][ca] [7] |
| `mich_exp` | 12 of 18 | NMC111; pouch 5 Ah | −5, 25, 45 | 0.2–2 | 103–573 | **OOD** | CC BY 4.0 | [Zenodo][bl], original on [Battery Archive][ba] [6] |
| `oxford` | 8 | LCO/NCO; pouch 0.74 Ah | 40 | drive cycle, 1C checks | 5001–8201 | **OOD** | ODbL 1.0 | [Oxford ORA][ox] [8] |
| `target` | 6 | LFP; prismatic 102 Ah | 25–55 | 0.5, 1 | 1375–5356 | **OOD** | **private** | not redistributable, optional |

*Pool* datasets are split by cell. *OOD* datasets are held out entirely.

The Zenodo record is [BatteryLife](https://zenodo.org/records/19688272) (Tan et al., KDD 2025, CC BY 4.0), which
repackages public datasets in one format. For CALCE, the original site states no licence and asks for citation; the CC BY
label is the one of the repackaged record.

## Evaluated but not used for modelling

| key | why | how to get it |
|---|---|---|
| `ul_pur` (10 NCA, 23 °C, 164–309 cycles) | protocol-induced capacity steps dominate the fade | downloaded by default, parsed, excluded |
| `calb` (27 NMC, 0–45 °C, 58 Ah) | about 100 cycles per cell, almost no fade | downloaded by default, parsed, excluded |

## Scripted only (large, or no direct access)

The parser covers the four BatteryLife sets below, but **they have not been downloaded or run here**. They are
registered as OOD, so adding one never changes the prior.

| dataset | coverage | size | licence | command or reason |
|---|---|---|---|---|
| Tongji [9] | 108 cells, NCA / NMC / blend, 25–45 °C | 1.4 GB | CC BY 4.0 | `download_data.py --only tongji` |
| RWTH [10] | 48 NMC cells, 25 °C, identical protocol | 1.1 GB | CC BY 4.0 (repackaged) | `download_data.py --only rwth` |
| HUST [11] | 77 LFP cells, 30 °C, 77 discharge protocols | 1.4 GB | CC BY 4.0 | `download_data.py --only hust` |
| XJTU [12] | 23 NMC cells, 20 °C | 0.4 GB | CC BY 4.0 | `download_data.py --only xjtu` |
| NASA PCoE [13] | 18650 cells (B0005 series), 4–44 °C | 0.2 GB | not specified on data.nasa.gov | the public S3 link returned HTTP 403 when tested on 2026-12-28; no parser |

NASA PCoE is the most cited of all, but its licence field is blank, its link was unavailable and its few cells
have fewer than 200 cycles. CALCE and Oxford fill the same role here with clearer terms.

## Preprocessing

Implemented in `src/data/multi.py` and `src/data/schema.py`, identical for every dataset:

1. **Safe reading.** Third-party pickles go through an unpickler that only accepts plain containers and numpy arrays.
   Archives are checked against the MD5 published by Zenodo.
2. **Capacity per cycle.** Maximum discharge capacity. Cycles below 10 % of nominal capacity are failures and are dropped.
3. **Ageing cycles only.** Several protocols insert slow-rate capacity checks. Mixing both rates draws a staircase, so only
   the dominant discharge C-rate is kept. For Oxford and Wheeler the periodic characterisation tests are the record.
4. **Causal outlier filter.** A cycle more than 10 % away from the median of the *previous* 15 is dropped. No future value is
   used. The filter is off for records with one point per ~100 cycles.
5. **SOH** is capacity divided by the median capacity of the first 10 cycles of the same cell.
6. **End of record.** Trajectories are cut at the first value below 60 % SOH.

Schema, one row per cycle:

| column | meaning |
|---|---|
| `cell_id` | unique identifier |
| `cycle` | cycle number |
| `SOH` | fraction of the cell's initial capacity |
| `capacity` | discharge capacity (Ah) |
| `temperature` | chamber temperature (°C) |
| `C_rate` | discharge C-rate, missing for Wheeler |
| `chemistry` | cathode family |
| `dataset_source` | key of the tables above |

## Splits and leakage control

* The unit is the **cell**: 50 % calibration, 20 % conformal, 30 % test, stratified by dataset × chemistry, fixed seed.
* `calibrate()` raises an error if any cell is not in the calibration split, and each saved prior lists the cells it used.
  The benchmark checks that list against the evaluated cells before running.
* Calibration cells contribute their whole life. Test cells contribute only what precedes the forecast origin.
* The assignment of every cell is in `results/data/cells_and_splits.csv`.

One caveat: the first-generation prior in `src/pfn/prior.py`, on which the network was *pretrained*, took its parameter
ranges from all six `target` cells and from SNL-LFP and Wheeler, with no split. The benchmark therefore excludes `target`
from its headline numbers. For SNL-LFP and Wheeler the pretrained weights carry this weak, range-level information.

## References

1. Preger et al. (2020), *J. Electrochem. Soc.* 167, 120532.
2. Wheeler et al. (2025), *Scientific Data* 12, 392.
3. Severson et al. (2019), *Nature Energy* 4, 383–391.
4. Attia et al. (2020), *Nature* 578, 397–402.
5. Devie, Baure & Dubarry (2018), *Energies* 11, 1031.
6. Weng et al. (2021), *Joule* 5, 2971–2992 (attribution given by BatteryLife for both sets).
7. Xing et al. (2013), *Microelectronics Reliability* 53, 811–820.
8. Birkl (2017), *Oxford Battery Degradation Dataset 1*, University of Oxford, and PhD thesis, same author.
9. Zhu et al. (2022), *Nature Communications* 13, 2261.
10. Li et al. (2021), *J. Power Sources* 506, 230024.
11. Ma et al. (2022), *Energy & Environmental Science* 15, 4083–4094.
12. Wang et al. (2024), *Nature Communications* 15, 4332.
13. Saha & Goebel (2007), *Battery Data Set*, NASA Ames Prognostics Data Repository.

[bl]: https://zenodo.org/records/19688272
[ba]: https://www.batteryarchive.org/list.html
[wh]: https://doi.org/10.57745/OLBXKT
[ma]: https://data.matr.io/1/
[ca]: https://calce.umd.edu/battery-data
[ox]: https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac
