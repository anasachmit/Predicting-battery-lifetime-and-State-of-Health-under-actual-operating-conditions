# Forecasting battery degradation from early life

A transformer trained **only on synthetic batteries** forecasts how a real lithium-ion cell will lose capacity, with
an uncertainty band. It adapts to a new laboratory by reading a few of its cells as context, **without retraining**.

![Forecast error with 1 to 4 young cells from a new lab](results/figures/few_cells.png)

## The question

A new cell chemistry or test bench usually means only a handful of cells, none of them aged very far. Can a
prior-data fitted network (PFN) do better there than models that have to be trained on that handful?

## The answer

Three laboratories that neither the network's prior nor any model had seen, 33 test cells. Each forecast starts when
the test cell reaches 95 % state of health (SOH). "Young cells" are context or training cells aged to 90 % only.

| Method | Data from the new lab | CRPS (lower is better) | 80 % band holds |
|---|---|---:|---:|
| XGBoost, also trained on 151 cells of other labs | 1 young cell | 2.52 | 62 % |
| sqrt(n) degradation law | none | 3.56 | 76 % |
| **PFN (this project)** | 1 young cell, in context | **3.68** | **69 %** |
| Exponential law | none | 4.27 | 73 % |
| Straight line | none | 4.87 | 69 % |
| XGBoost | the same young cell only | 5.51 | 14 % |

* **The PFN beats XGBoost trained on the same cells**, with 1, 2 or 4 cells: 3.68 to 3.89 against 5.02 to 5.51.
  XGBoost's settings were even picked on the test cells, in its favour.
* **It ties with the best degradation law**, sqrt(n), which was the best of six laws on these test cells.
* **It loses to XGBoost when plenty of data from other labs exists**, and when the few cells are aged to 80 or 70 %.
  With complete training lives, tree models are more accurate by a wide margin ([details](docs/METHOD.md)).

Full numbers with confidence intervals: [`results/uq/few_cells/summary.csv`](results/uq/few_cells/summary.csv).

## Try it

No GPU and no download needed.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[baselines,dev]"
python scripts/demo.py                                 # writes results/figures/demo.png
```

![Demo: forecast of a synthetic cell](results/figures/demo.png)

*This synthetic cell comes from the same prior the network learned from, so it shows how the demo works, not how well
the model does on real cells. Use `--lab calce` for a real one, after downloading the data.*

## How it works

1. **A prior over batteries.** A decay law with a "knee" (the point where ageing accelerates), with parameter
   distributions fitted on 151 public cells: [`src/priors/`](src/priors/hierarchical.py).
2. **A network trained on samples from it.** A 3.3 M parameter transformer predicts seven SOH quantiles. It was
   pretrained on 300 000 synthetic laboratories, then fine-tuned to read a cell's own early cycles and up to four
   reference cells: [`src/pfn/`](src/pfn/conditional.py).
3. **Uncertainty.** Martingale posteriors, conformal prediction and bootstrap are compared:
   [`src/uq/`](src/uq/martingale_posterior.py).
4. **Honest comparison.** Splits are by cell, three labs are held out entirely, and the code refuses to run if an
   evaluated cell helped calibrate the prior.

## Repository

| Folder | Contents |
|---|---|
| [`src/data/`](src/data/) | dataset downloads, parsers, one schema, leakage-safe splits |
| [`src/priors/`](src/priors/), [`src/pfn/`](src/pfn/) | synthetic prior and network |
| [`src/uq/`](src/uq/), [`src/baselines/`](src/baselines/) | uncertainty methods; XGBoost, random forest, ridge, degradation laws |
| [`scripts/`](scripts/) | one entry point per experiment |
| [`tests/`](tests/) | unit tests |
| [`results/`](results/) | saved tables, figures and weights |

## Reproduce

```bash
pytest                                        # unit tests
python scripts/smoke_test.py                  # whole pipeline on synthetic data

python scripts/download_data.py               # about 0.7 GB
python scripts/download_data.py --only matr   # 4.9 GB
python scripts/prepare_data.py                # Wheeler et al. is a manual download, see data/README.md
python scripts/calibrate_prior.py
python scripts/finetune_pfn.py --steps 1500   # about 15 min on a laptop CPU
python scripts/run_few_cells.py --draws 6     # the table above, about 1 h
python scripts/run_uq.py                      # uncertainty benchmark
python scripts/run_baselines.py               # classical models on complete lives
```

The pretrained weights are included; the pretraining code is not.

## References

* E. Fong, C. Holmes, S. G. Walker (2023). Martingale posterior distributions. *JRSS-B* 85(5), 1357–1391. [doi](https://doi.org/10.1093/jrsssb/qkad005)
* S. Müller et al. (2022). Transformers can do Bayesian inference. *ICLR*. [arXiv:2112.10510](https://arxiv.org/abs/2112.10510)
* T. Nagler, D. Rügamer (2025). Uncertainty quantification for prior-data fitted networks using martingale posteriors. [arXiv:2505.11325](https://arxiv.org/abs/2505.11325)
* K. Ng, E. Fong, D. T. Frazier, J. Knoblauch, S. Wei (2026). TabMGP: Martingale posterior with TabPFN. *ICML*, PMLR 306. [arXiv:2510.25154](https://arxiv.org/abs/2510.25154)
* R. Tan et al. (2025). BatteryLife: a comprehensive dataset and benchmark for battery life prediction. *KDD*. [Zenodo](https://zenodo.org/records/19688272)

Datasets: Preger et al. (2020), Severson et al. (2019), Attia et al. (2020), Devie et al. (2018), Weng et al. (2021), Wheeler et al. (2025),
Xing et al. (2013), Birkl (2017). Full citations are in [`data/README.md`](data/README.md#references).

## License

Code under the [MIT License](LICENSE), Copyright (c) 2026 Achmit Anas. Datasets keep their own licences; see [`data/README.md`](data/README.md).
