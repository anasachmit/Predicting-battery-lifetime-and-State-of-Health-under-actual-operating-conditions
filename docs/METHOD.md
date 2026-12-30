# Method and full results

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

![Prior before and after expanding the calibration data](../results/figures/prior_shift.png)

![Prior-predictive bands against unseen datasets](../results/figures/prior_predictive.png)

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
[`src/uq/martingale_posterior.py`](../src/uq/martingale_posterior.py):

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

![Convergence in M and B](../results/figures/uq_convergence.png)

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

![Error and coverage against training depth](../results/figures/early_stage.png)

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

![Reliability diagram](../results/figures/uq_reliability.png)

**How to read this.** Apart from the roll-out, most CRPS differences between methods are within sampling error. In paired comparisons over cells, the
copula rule is not significantly better than the parametric rule (−1.2 points, 95 % interval −3.6 to 0.7 in-distribution). The bootstrap has good
point forecasts and unusable intervals. NLL is a kernel estimate and is dominated by a few cells for overconfident methods.

All numbers were computed on a 16-thread CPU and are saved in [`results/uq/`](../results/uq/).
Pretraining was not repeated for this benchmark; the shipped weights were used. The pretraining code is not part of this repository.

## Limitations

* **Few independent populations.** Seven calibrate the prior and three test transfer. The standard errors resample cells, so they
  understate the uncertainty about a *new* dataset.
* **Pretraining leakage.** The first prior, used for pretraining only, took parameter ranges from SNL-LFP, Wheeler and a
  few private cells that are not in this repository. It is a weak, range-level leak.
* **Averages hide populations.** At nominal 80 %, the copula rule covers 96 % on MATR but 30 % on HNEI.
* **Early-stage runs** use one trained network per cut, and their starting weights keep that leak.
* **Conformal guarantees do not carry over.** With 29 conformal cells and unseen datasets, exchangeability is violated.
* **One forecast origin** (95 % SOH) and constant-condition cycling. Calendar ageing and varying loads are out of scope.
