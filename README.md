# MLDS 490 — Assignment 3: Federated Learning and Differential Privacy

## Project overview

This project implements Federated Averaging (FedAvg) on Federated EMNIST, compares sequential and Ray-based parallel client training, and investigates the effect of Laplace input perturbation on model utility and robustness.

## Environment and dependencies

Experiments were performed on Northwestern's DeepDish environment using Python, PyTorch 2.14.1+cu130 and Ray 2.60.1. CUDA was available for PyTorch; the Ray client workers used CPU resources.

Install the core dependencies in a Python virtual environment:

```bash
python -m venv rl_env
source rl_env/bin/activate
python -m pip install torch torchvision numpy matplotlib ray==2.60.1 notebook ipykernel
```

Use a CUDA-compatible PyTorch installation if running on a GPU. Follow the dataset-loading instructions in the notebook and make the assignment's Federated EMNIST data available before execution. Additional dependencies, if any, are identified by the notebook imports.

## How to run

```bash
git clone https://github.com/Liumirandaxy26/MLDS-490-FedAvg-Assignment3.git
cd MLDS-490-FedAvg-Assignment3
jupyter notebook
```

1. Open `Assignment3_FedAvg_DP.ipynb`.
2. Select the Python kernel associated with the installed environment.
3. Run the cells from top to bottom using **Run All**.
4. Review the printed training metrics, generated figures and validation results. The edge-case and behavioral validation cells are included in the notebook and can be rerun after their prerequisite cells.

## Dataset and model

- 100 federated clients; 31,825 original training samples and 3,621 test samples.
- Client-level split: 25,418 training and 6,407 validation samples.
- Input: flattened 28 × 28 images (784 features).
- Model: Linear(784, 128), ReLU, Linear(128, 62).
- Trainable parameters: 108,478.
- Training: 100 communication rounds per configuration, sample-weighted FedAvg aggregation.

## Part 1: Federated Averaging

C is the fraction of participating clients per round; E is the number of local epochs.

| Configuration | Training accuracy | Validation accuracy |
|---|---:|---:|
| C=10%, E=5 | 55.18% | 55.36% |
| C=5%, E=5 | 54.58% | 55.50% |
| C=10%, E=1 | 37.30% | 37.99% |
| C=10%, E=10 | 60.12% | 60.40% |

The best configuration by final validation accuracy was C=10%, E=10, achieving 61.14% test accuracy and 1.5239 test loss.

Ray-based parallel FedAvg achieved 55.56% training accuracy, 55.22% validation accuracy and 55.21% test accuracy. Total training time was 279.47 seconds. Parallel execution did not demonstrate a speedup in these runs; scheduling and communication overhead and execution-resource differences may contribute.

## Part 2: Laplace noise experiments

| Noise scale b | Clean training accuracy | Validation accuracy | Test accuracy |
|---|---:|---:|---:|
| 0.00 | 60.12% | 60.40% | 61.14% |
| 0.05 | 59.38% | 59.75% | 59.35% |
| 0.10 | 59.79% | 59.40% | 59.79% |
| 0.20 | 59.57% | 59.09% | 59.43% |
| 0.50 | 49.34% | 49.41% | 48.58% |
| 1.00 | 38.11% | 38.26% | 37.37% |

Moderate perturbation preserved much of the model utility, while larger noise substantially reduced accuracy. These experiments measure the noise–utility relationship; noise scale alone does not establish a formal differential privacy guarantee without a defined adjacency relation, sensitivity and privacy accounting.

## Validation and behavioral experiments

All 10 edge-case tests passed: zero noise, negative noise rejection, label preservation, shape preservation, extreme noise stability, single-client aggregation, weighted aggregation, empty aggregation rejection, zero-sample rejection and unusual input stability.

Client-level analysis found accuracy declines for 49 of 100 clients at b=0.2 and 98 of 100 clients at b=1.0. The robustness experiment evaluated models under unseen Laplace noise and visualized accuracy across training and evaluation noise levels. Moderate training noise improved accuracy under some noisy evaluation conditions in this run.

## Generated figures

- `overall_class_distribution.png`
- `five_clients_distribution.png`
- `fedavg_baseline_curves.png`
- `fedavg_hyperparameter_comparison.png`
- `fedavg_parallel_curves.png`
- `laplace_noise_visualization.png`
- `laplace_training_comparison.png`
- `laplace_utility_tradeoff.png`
- `client_level_noise_impact.png`
- `noise_robustness_heatmap.png`

## Limitations and future work

Results are from the reported experimental runs and may vary with random seeds and hardware. Future work could repeat experiments across multiple seeds, explore additional client participation rates and local epochs, benchmark parallel execution under matched resource conditions, and establish formal privacy guarantees with calibrated noise and privacy accounting.

## Author

Xiangyi (Miranda) Liu — Northwestern University, MLDS 490

GitHub: [Liumirandaxy26](https://github.com/Liumirandaxy26)
