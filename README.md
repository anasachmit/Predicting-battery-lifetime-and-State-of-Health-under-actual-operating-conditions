# BatteryPFN: battery state of health from a synthetic prior, with martingale posterior uncertainty

Predicting how a battery will age from its first cycles is a small-data problem: public ageing datasets hold tens of
cells each, and protocols differ between laboratories. This project trains a transformer **only on synthetic batteries**
drawn from a physically motivated prior, then transfers it to real cells it has never seen. It also asks how far the
resulting uncertainty can be trusted, using **martingale posteriors** (Fong, Holmes & Walker, 2023).

![Forecasts of two martingale posteriors on held-out cells](results/figures/uq_fan_plots.png)

*Forecasts from the first cycles only (dashed line: forecast origin). One cell per population, taken by a seeded draw, not selected.*

## Main findings

Measured on 83 held-out cells: 51 from datasets seen in calibration, 32 from three datasets never used. Classical models are tuned
on the same calibration cells.

1. **With complete training lives, tree models are more accurate.** CRPS is 1.4 to 1.5 for random forest and XGBoost against 3.3 for the network
   on known datasets, and 2.6 to 2.8 against 5.1 on unseen ones.
2. **When no training cell has aged far, tree models cannot see what comes next.** Below the lowest SOH in their training data, 80 % intervals of
   XGBoost cover 1 to 7 % of measurements on known datasets. The network covers 68 to 99 %.
3. **On known datasets, the network is the calibrated end of the Pareto front** between error and calibration with early data. On unseen datasets it
   is not on the front: a straight line does better.
4. **A broader prior is what makes the intervals usable.** Going from 19 to 151 calibration cells raises 80 % coverage from about 30 % to about 80 %
   on known datasets (two seeds each).
5. **The fade rate can be read early, the knee mostly cannot.**
6. **A copula martingale posterior is safe, a naive roll-out is not.** The copula rule reproduces the network's quantiles and adds coherent trajectories.
   The roll-out drifts by 2 to 21 SOH points.

![Error against calibration with early data](results/figures/tradeoff.png)

The full write-up is in [`report/main.pdf`](report/main.pdf).

## Method

### Synthetic prior

A cell follows a power-law fade with a knee anchored in SOH:

$$
\mathrm{SOH}(n) = s_0 - L\left(\tfrac{n}{1000}\right)^{p} - g\,\tau\left(e^{(n-n_k)/\tau}-1\right)_+
$$

where the knee starts at cycle $n_k$, when the power law reaches $\mathrm{SOH}_k$. The six parameters are transformed to
be unconstrained and given a hierarchical Gaussian prior: cells vary around their population (dataset × chemistry), and
populations vary around a global mean. The prior is fitted by Laplace-EM on calibration cells only.

Going from the 2 original calibration populations (19 cells) to 7 (151 cells) widens the prior and moves it towards faster
fade and earlier knees. Its 90 % prior-predictive band goes from containing 44 % to 69 % of the points of the unseen datasets.
It fits the long-lived Oxford cells less well.

![Prior before and after expanding the calibration data](results/figures/prior_shift.png)

![Prior-predictive bands against unseen datasets](results/figures/prior_predictive.png)

### Network and transfer

* **Pretraining.** BatteryPFN is a prior-data fitted network (Müller et al., 2022): 4 transformer layers, 3.3 M parameters,
  7 monotone quantiles, pinball loss. It saw 300 000 synthetic laboratories, each a set of cells sharing a chemistry.
* **Transfer.** The pretrained network learnt to predict a cell from *other* cells and barely uses the cell's own history.
  A fine-tune of 1500 steps, still purely synthetic, teaches it to condition on the observed prefix and on 0 to 4
  reference cells. **No real curve is ever used as a training example**; real calibration cells only shape the prior.

### Martingale posterior

Uncertainty about a quantity is uncertainty about the observations still missing. For a battery these are concrete: the
SOH at future cycles. Starting from a one-step-ahead predictive $P_n$, *predictive resampling* repeats $B$ times

$$
y_{i+1}\sim P_i(\cdot\mid x_{i+1}),\qquad P_{i+1}=\mathrm{update}(P_i, x_{i+1}, y_{i+1}),\qquad i=n,\dots,n+M-1
$$

and reads the quantity of interest (parameters, SOH curve, end of life) from each $P_{n+M}$. The $B$ values are draws from the
martingale posterior if the predictive is a martingale. Three rules are implemented in
[`src/uq/martingale_posterior.py`](src/uq/martingale_posterior.py):

| rule | predictive | martingale? | approximations |
|---|---|---|---|
| **Parametric** | decay law with Gaussian parameters | exact in the parameters | Laplace approximation at the prefix; linearised variance; Gaussian noise; likelihood discounted for autocorrelated residuals |
| **Copula** | network quantiles, then the copula update of Fong et al. (eqs 4.13–4.14) | exact in $P(y\mid x)$ | network quantiles as $P_n$; Gaussian kernel in ln(cycle); bandwidths set to 0.8, not fitted; one common quantile level per trajectory |
| **PFN roll-out** | the network, fed its own samples | **no** | the network is not a coherent predictive; $M$ is limited to the 24 grid points |

If the decay law were linear, the parametric rule would return the conjugate Bayesian posterior exactly. This is a unit test.
Nagler & Rügamer (2025) also build martingale posteriors for PFNs from a copula update rather than from a roll-out.

**Convergence** (one Wheeler cell). With $M=300$, the end-of-life interval is stable for both rules, and 7 % of the parameter variance
of the parametric rule is unresolved. With $B=200$, the Monte Carlo error of the 90 % end-of-life quantile is 36 to 48 cycles, for
an 80 % interval about 430 to 580 cycles wide.

![Convergence in M and B](results/figures/uq_convergence.png)

## Results

The forecast starts when the trailing 5-point median first falls to 95 % SOH. Everything after it is hidden. "Unseen ages" are
cycles beyond twice the observed age. Coverage is in %, width and CRPS in SOH points, averaged per cell, against raw
measurements. $B=200$, $M=300$.

### Against classical models

CRPS on all future cycles, by how far the training cells had aged (60 %: complete lives). Everything is refitted on the cut records.

| method | known: 60 % | 70 % | 80 % | 90 % | unseen: 60 % | 70 % | 80 % | 90 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PFN (ours) | 3.26 | 3.34 | 3.93 | 6.49 | 5.10 | 4.55 | 5.82 | 6.50 |
| Random forest | 1.38 | 1.53 | 2.68 | 6.05 | 2.76 | 2.70 | 3.11 | 6.34 |
| XGBoost | 1.49 | 1.71 | 2.79 | 6.08 | 2.57 | 2.69 | 3.27 | 6.31 |
| Ridge | 2.90 | 2.95 | 3.55 | 5.70 | 5.30 | 4.15 | 3.45 | 4.84 |
| Straight line | 4.08 | 4.08 | 4.21 | 4.95 | 4.66 | 4.49 | 4.24 | 4.16 |

![Error and coverage against training depth](results/figures/early_stage.png)

The lower panels select cycles by their measured SOH, which favours pessimistic methods. They show behaviour outside the training range, not a ranking.

### Uncertainty methods

**Held-out cells of calibration datasets** (51 cells)

| method | 50 % | 80 % | 90 % | width 80 % | CRPS ± s.e. | NLL |
|---|---:|---:|---:|---:|---:|---:|
| MP, copula on PFN | 48 | 75 | 87 | 15.0 | 3.28 ± 0.44 | 2.84 |
| MP, parametric | 39 | 68 | 78 | 20.2 | 4.49 ± 0.98 | 3.22 |
| MP, PFN roll-out | 29 | 44 | 53 | 17.2 | 10.47 ± 1.13 | 198 |
| PFN direct quantiles | 50 | 76 | 86 | 15.1 | 3.26 ± 0.44 | 2.89 |
| Split conformal | 34 | 62 | 82 | 16.4 | 5.52 ± 1.31 | 131 |
| Residual bootstrap | 17 | 32 | 39 | 3.7 | 3.96 ± 0.72 | 50 |

**Unseen datasets** (CALCE, MICH_EXP, Oxford; 32 cells). In brackets: unseen ages only (31 cells).

| method | 50 % | 80 % | 90 % | width 80 % | CRPS ± s.e. | NLL |
|---|---:|---:|---:|---:|---:|---:|
| MP, copula on PFN | 37 (33) | 63 (60) | 68 (64) | 16.7 (21.1) | 5.14 ± 0.66 (6.48) | 8.1 (11.8) |
| MP, parametric | 39 (37) | 63 (62) | 73 (72) | 32.2 (40.8) | 5.84 ± 0.91 (7.28) | 3.4 (4.2) |
| MP, PFN roll-out | 10 (4) | 18 (8) | 26 (15) | 13.9 (15.1) | 19.67 ± 1.97 (24.59) | 1609 (2083) |
| PFN direct quantiles | 39 (37) | 62 (59) | 68 (64) | 16.7 (21.1) | 5.10 ± 0.59 (6.43) | 8.7 (12.8) |
| Split conformal | 38 (28) | 64 (57) | 92 (91) | 22.4 (25.5) | 6.01 ± 0.95 (7.23) | 3.6 (4.2) |
| Residual bootstrap | 16 (12) | 28 (22) | 33 (26) | 4.8 (5.8) | 4.74 ± 0.62 (6.00) | 64 (96) |

**End of life at 80 % SOH**, on cells whose crossing was observed (36 / 30 cells)

| method | in-distribution: 80 % / 90 % coverage | median error | unseen datasets: 80 % / 90 % coverage | median error |
|---|---:|---:|---:|---:|
| MP, copula on PFN | 72 / 81 | 13 % | 53 / 57 | 40 % |
| MP, parametric | 69 / 81 | 12 % | 63 / 73 | 28 % |
| MP, PFN roll-out | 28 / 42 | 19 % | 7 / 10 | 58 % |
| PFN direct quantiles | 75 / 81 | 15 % | 53 / 60 | 43 % |
| Residual bootstrap | 22 / 31 | 12 % | 13 / 20 | 30 % |

![Reliability diagram](results/figures/uq_reliability.png)

**How to read this.** Apart from the roll-out, most CRPS differences between methods are within sampling error. In paired comparisons over cells, the
copula rule is not significantly better than the parametric rule (−1.2 points, 95 % interval −3.6 to 0.7 in-distribution). The bootstrap has good
point forecasts and unusable intervals. NLL is a kernel estimate and is dominated by a few cells for overconfident methods.

All numbers were computed on a 16-thread CPU and are saved in [`results/uq/`](results/uq/).
Pretraining was not repeated for this benchmark; the shipped weights were used.

## Quickstart

No GPU is required. Times are for a 16-thread laptop CPU.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                                 # unit tests
python scripts/smoke_test.py                           # whole pipeline on synthetic cells, no download
```

Full pipeline:

```bash
# 1. data (see data/README.md; Wheeler et al. is a manual download)
python scripts/download_data.py
python scripts/download_data.py --only matr            # 4.9 GB
python scripts/prepare_data.py
python scripts/calibrate_prior.py

# 2. pretraining: optional, weights are shipped in results/checkpoints/pfn_pretrained.pt
python scripts/make_pool.py
python scripts/train_pfn.py --labos 300000             # about 2 h 15

# 3. transfer: condition on the cell's own history
python scripts/finetune_pfn.py --steps 1500 --threads 6    # about 15 min

# 4. uncertainty: check on a small run first, then the full benchmark
python scripts/run_uq.py --split conformal --B 100 --limit 3 --tag dev_smoke   # about 3 min
python scripts/run_uq.py --workers 6                                           # about 15 min

# 5. classical baselines, early-stage setting, parameters (pip install -e ".[baselines]")
python scripts/run_baselines.py --threads 8                                    # about 15 min
for c in 90 80 70; do python scripts/run_early_stage.py --cut $c --threads 8; done    # network and baselines refitted for each cut
python scripts/run_early_stage.py --collect
python scripts/interpretability.py

# 6. figures
python scripts/make_figures.py
python scripts/make_tradeoff.py
python scripts/make_figures.py drift                   # martingale check of the roll-out
```

`finetune_pfn.py` starts from the shipped weights. Settings of the benchmark are in
[`configs/uq_benchmark.json`](configs/uq_benchmark.json).

## Data

Eight public datasets are used, plus six private cells. Five calibrate the prior (HNEI, MATR, MICH, SNL, Wheeler) and three
are held out entirely (CALCE, MICH_EXP, Oxford). The split is by cell, and the benchmark refuses to run if an evaluated cell
appears in the provenance of the prior. Sources, licences, protocols and preprocessing are in [`data/README.md`](data/README.md).

## Repository

```
src/data/        loaders, unified schema, splits          src/priors/   hierarchical prior
src/pfn/         synthetic generator, network, transfer   src/uq/       martingale posteriors, scores
src/baselines/   XGBoost, forest, ridge, curve fits
src/models/      decay laws, parametric reference model   src/evaluation/, src/analysis/   earlier studies
scripts/         command-line entry points                tests/        unit tests
configs/         benchmark settings                       results/      tables, figures, pretrained weights
```

## Limitations

* **Few independent populations.** Seven calibrate the prior and three test transfer. The standard errors resample cells, so they
  understate the uncertainty about a *new* dataset.
* **Pretraining leakage.** The first-generation prior used for pretraining took parameter ranges from the private cells, SNL-LFP and
  Wheeler. The private cells are therefore reported apart, in `summary.csv`, and never above. A weak, range-level
  leak remains for the other two.
* **Averages hide populations.** At nominal 80 %, the copula rule covers 96 % on MATR but 30 % on HNEI.
* **Early-stage runs** use one trained network per cut, and their starting weights keep the weak leak described above.
* **Conformal guarantees do not carry over.** With 29 conformal cells and unseen datasets, exchangeability is violated.
* **One forecast origin** (95 % SOH) and constant-condition cycling. Calendar ageing and varying loads are out of scope.
* **Legacy code** in `src/analysis/`, `src/evaluation/`, `src/models/` and most of `src/pfn/` keeps its French comments.

## References

* E. Fong, C. Holmes, S. G. Walker (2023). Martingale posterior distributions. *JRSS-B* 85(5), 1357–1391. [doi](https://doi.org/10.1093/jrsssb/qkad005)
* S. Müller et al. (2022). Transformers can do Bayesian inference. *ICLR*. [arXiv:2112.10510](https://arxiv.org/abs/2112.10510)
* T. Nagler, D. Rügamer (2025). Uncertainty quantification for prior-data fitted networks using martingale posteriors. [arXiv:2505.11325](https://arxiv.org/abs/2505.11325)
* K. Ng, E. Fong, D. T. Frazier, J. Knoblauch, S. Wei (2026). TabMGP: Martingale posterior with TabPFN. *ICML*, PMLR 306. [arXiv:2510.25154](https://arxiv.org/abs/2510.25154)
* R. Tan et al. (2025). BatteryLife: a comprehensive dataset and benchmark for battery life prediction. *KDD*. [Zenodo](https://zenodo.org/records/19688272)

Datasets: Preger et al. (2020), Severson et al. (2019), Attia et al. (2020), Devie et al. (2018), Weng et al. (2021), Wheeler et al. (2025),
Xing et al. (2013), Birkl (2017). Full citations are in [`data/README.md`](data/README.md#references).

## License

The code is released under the [MIT License](LICENSE), Copyright (c) 2026 Achmit Anas. Datasets keep their own licences.
