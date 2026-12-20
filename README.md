# Decision-Centric Predictive Maintenance for Aero-Engines

This repository contains the code used in the study **"Beyond Prediction
Accuracy: A Decision-Centric and Cost-Aware Framework for Remaining
Useful Life-Based Predictive Maintenance."**

The project examines how RUL prediction models can be evaluated not only
by prediction error, but also by the maintenance decisions and costs
they produce. It combines three sequence models (LSTM, GRU and
CNN-LSTM), a Weighted MSE training objective, Monte Carlo Dropout for
uncertainty estimation, and cost-based maintenance policies.

## Experimental pipeline

The numbered scripts correspond to the main stages of the experiments:

  -----------------------------------------------------------------------
  Script                              Purpose
  ----------------------------------- -----------------------------------
  `01_target_formulation.py`          RUL target formulation and
                                      preliminary analysis

  `02_baseline_screening.py`          Baseline experiments with MSE and
                                      Huber losses

  `03_weighted_mse_search.py`         Search and selection of Weighted
                                      MSE configurations

  `04_final_validation.py`            Multi-seed evaluation of the
                                      selected models

  `05_statistical_analysis.py`        Statistical comparison of model
                                      results

  `06_policy_comparison.py`           Comparison of maintenance decision
                                      policies

  `07_cost_sensitivity.py`            Sensitivity analysis under
                                      alternative cost settings

  `08_fd004_generalization.py`        Evaluation on the FD004 dataset

  `09_uncertainty_calibration.py`     Uncertainty calibration and
                                      calibration analysis

  `10_sequential_evaluation.py`       Sequential maintenance evaluation
  -----------------------------------------------------------------------

The shared modules are in `src/`. They provide data loading,
preprocessing, sensor selection, sequence construction, model
definitions, training, evaluation, decision rules and cost simulation.

## Data

The experiments use the NASA C-MAPSS turbofan engine degradation
dataset, primarily FD001, with FD004 used for the multi-condition and
multi-fault generalization study.

The dataset files are not included in this repository. Place the
required C-MAPSS files in the `data/` directory, following the file
names and paths expected by `src/data_loader.py`.

## Requirements

Use Python 3.10 or later. Install the packages with:

``` bash
pip install -r requirements.txt
```

PyTorch should be installed for the compute environment in use (CPU or
CUDA).

## Running the experiments

Run the numbered scripts from the repository root, in order, after
placing the datasets in the expected location:

``` bash
python 01_target_formulation.py
python 02_baseline_screening.py
python 03_weighted_mse_search.py
python 04_final_validation.py
python 05_statistical_analysis.py
python 06_policy_comparison.py
python 07_cost_sensitivity.py
python 08_fd004_generalization.py
python 09_uncertainty_calibration.py
python 10_sequential_evaluation.py
```

Some later stages use results and model checkpoints produced by earlier
stages. The scripts save their outputs under `outputs/` by default.
Check each script's command-line options before running an individual
analysis or resuming an experiment.

## Reproducibility

Experiment settings, random seeds, model configurations and cost
assumptions are defined in the scripts and shared configuration module.
Results may vary slightly with the software versions and hardware
environment. For a reproducible run, retain the generated configuration
snapshots and record the Python, PyTorch and CUDA versions.

## Citation

If you use this code, please cite the associated manuscript:

*Beyond Prediction Accuracy: A Decision-Centric and Cost-Aware Framework
for Remaining Useful Life-Based Predictive Maintenance.*

The full bibliographic information will be added when the publication
details are available.
