# OpenMythos: A Recurrent AI Model and a Simulation-Based Wi-Fi IDS

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Implemented-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Application](https://img.shields.io/badge/Application-Wi--Fi%20IDS-blueviolet?style=for-the-badge)

> **Disclaimer:** This is an independent academic project that adapts the open-source OpenMythos implementation to a simulation-based wireless intrusion detection application. It is not affiliated with, endorsed by, or connected to Anthropic or any of its proprietary systems.

## Overview

This project adapts the **OpenMythos Recurrent-Depth Transformer (RDT)** architecture to a wireless network security application: a simulation-based Wi-Fi Intrusion Detection System (IDS).

The original OpenMythos architecture is built around three main stages:

- **Prelude:** Initial transformer processing.
- **Recurrent Block:** A shared transformer block executed through multiple iterations.
- **Coda:** Final processing stage.

In this project, the original text-oriented model is adapted to process numerical wireless activity features and classify simulated Wi-Fi network behavior.

The system classifies wireless activity into three categories:

| Class | Description |
|---|---|
| Normal | Normal simulated wireless activity |
| Deauth Flood | Simulated deauthentication flooding behavior |
| Rogue AP | Simulated rogue access point activity |

The objective is to explore how recurrent transformer architectures can be applied to wireless intrusion detection and compare their performance with other detection approaches.

## Original OpenMythos Project

This project is based on the original **OpenMythos** repository developed by **Kye Gomez**.

- Original repository: https://github.com/kyegomez/OpenMythos
- Original author: Kye Gomez
- Original license: MIT

The original repository provides the underlying Recurrent-Depth Transformer architecture and its components.

This project retains and adapts parts of that implementation for wireless intrusion detection. The Wi-Fi data generation pipeline, classification application, experiments, and project-specific modifications were developed as part of this academic project.

Please refer to the original repository for the original implementation and its documentation.

## Wi-Fi IDS Architecture

The original text-processing input and output configuration was adapted for numerical wireless traffic classification.

The adapted model follows these stages:

```text
Wi-Fi Activity Features
          |
          v
    Input Projection
          |
          v
        Prelude
          |
          v
   Recurrent Block
     (4 Loops)
          |
          v
         Coda
          |
          v
  Classification Head
          |
          v
   Predicted Wi-Fi Class
```

### Model Components

| Component | Purpose |
|---|---|
| Input Projection | Maps numerical wireless features into the model hidden dimension |
| Prelude | Processes the input representation |
| Recurrent Block | Reuses shared transformer layers across multiple iterations |
| GQA | Provides Grouped Query Attention |
| MoE | Uses routed and shared experts |
| LoRA | Provides loop-specific parameter adaptation |
| LTI Injection | Supports stable recurrent-state updates |
| ACT | Supports adaptive computation during recurrent processing |
| Coda | Processes the final recurrent representation |
| Classification Head | Predicts one of the three Wi-Fi activity classes |

The Wi-Fi IDS experiment uses **Grouped Query Attention (GQA)**. Although the original OpenMythos repository also supports Multi-Latent Attention (MLA), MLA is not used in this classification experiment.

The adapted Wi-Fi model does not use a text tokenizer or language-model vocabulary.

### Model Configuration

The Wi-Fi IDS model uses a compact configuration suitable for the classification task:

- Input features: 9
- Hidden dimension: 64
- Query heads: 4
- Key/value heads: 2
- Recurrent loops during training: 4
- Routed experts: 4
- Shared experts: 1
- Selected experts per token: 2
- Output classes: 3

The OpenMythos model contains approximately 135,381 parameters in this experiment.

## Dataset

The experiments use a synthetically generated Wi-Fi dataset.

Each sample represents a sequence of **32 time steps**, with **9 numerical features** at each time step.

### Input Features

| Feature | Description |
|---|---|
| `beacon` | Number of beacon frames |
| `probe_req` | Number of probe request frames |
| `probe_resp` | Number of probe response frames |
| `auth` | Number of authentication frames |
| `assoc` | Number of association frames |
| `deauth` | Number of deauthentication frames |
| `data` | Number of data frames |
| `rssi_max` | Maximum received signal strength indicator |
| `rogue_beacon` | Rogue beacon indicator |

### Dataset Splits

| Dataset | Samples |
|---|---:|
| Training | 3,000 |
| Validation | 800 |
| Standard Test | 3,000 |
| Stealth Test | 1,500 |

The stealth test dataset contains less obvious simulated attack patterns. It is used to evaluate detection performance under more challenging conditions.

**Dataset Disclaimer:** All Wi-Fi samples are generated programmatically using simulation scenarios and predefined assumptions. The dataset was not collected from real wireless networks, and no real wireless attacks were performed.

## Training and Experimental Setup

The experiments compare three detection approaches:

1. **OpenMythos:** The adapted recurrent-depth model.
2. **Transformer:** A standard Transformer baseline with a comparable parameter budget.
3. **Rule-Based Detector:** A detection system based on predefined rules.

The main experiment uses:

- 10 training epochs.
- 3 independent random seeds.
- 3,000 training samples.
- 800 validation samples.
- 3,000 standard test samples.
- 1,500 stealth test samples.
- Batch size of 64.
- Learning rate of 0.002.
- 4 OpenMythos recurrent loops during training.

The evaluation examines classification performance, false alarms, attack detection, and the effect of changing the number of recurrent loops.

## Experimental Results

The following results are obtained from the saved experimental runs.

### Standard Test Results

| Model | Macro-F1 |
|---|---:|
| Rule-Based Detector | 94.5 ± 0.0% |
| Transformer | 99.6 ± 0.0% |
| **OpenMythos** | **99.9 ± 0.1%** |

### Stealth Test Results

| Model | Macro-F1 |
|---|---:|
| Rule-Based Detector | 47.1 ± 0.0% |
| Transformer | 83.3 ± 10.2% |
| **OpenMythos** | **90.1 ± 1.9%** |

### False Alarm Rate

| Model | False Alarm Rate |
|---|---:|
| Rule-Based Detector | 8.9 ± 0.0% |
| Transformer | 0.3 ± 0.2% |
| **OpenMythos** | **0.1 ± 0.0%** |

The OpenMythos and Transformer models have similar parameter counts:

- OpenMythos: 135,381 parameters.
- Transformer: 134,851 parameters.

OpenMythos achieved the highest Macro-F1 in both evaluation settings within the generated dataset.

The stealth evaluation is particularly important because it examines less obvious simulated attack patterns rather than only the standard scenarios.

These results demonstrate the behavior of the models under the project's simulation assumptions. They do not establish equivalent performance on real-world wireless networks.

## Recurrent Loop Experiment

An additional experiment examined the effect of changing the requested number of recurrent loops during inference.

| Requested Loops | Standard Macro-F1 | Stealth Macro-F1 |
|---:|---:|---:|
| 1 | 99.9 ± 0.1% | 89.7 ± 2.7% |
| 2 | 99.9 ± 0.1% | 89.9 ± 2.0% |
| 3 | 99.9 ± 0.1% | 90.0 ± 2.0% |
| 4 | 99.9 ± 0.1% | 90.1 ± 1.9% |
| 6 | 99.9 ± 0.1% | 90.1 ± 1.9% |
| 8 | 99.9 ± 0.1% | 90.1 ± 1.9% |
| 12 | 99.9 ± 0.1% | 90.1 ± 1.9% |

The results show small improvements in stealth detection as the number of recurrent loops increases, with performance approaching a plateau at higher loop counts.

Adaptive Computation Time (ACT) also allows the model to stop before reaching the requested maximum loop count. For example, requests for 6, 8, and 12 loops resulted in average effective loop counts of approximately 5.4, 6.5, and 6.8, respectively.

## Repository Structure

```text
OpenMythos-WiFi-IDS/
│
├── analysis/
│   ├── b1_cache_table.py
│   ├── b2_stability.py
│   ├── b3_benchmark_repeat.py
│   └── results/
│
├── docs/
│   ├── datasets.md
│   └── open_mythos.md
│
├── examples/
│   ├── moda_example.py
│   └── variants_example.py
│
├── open_mythos/
│   ├── __init__.py
│   ├── main.py
│   ├── moda.py
│   ├── tokenizer.py
│   └── variants.py
│
├── report_assets/
│   └── Project screenshots and evidence
│
├── tests/
│   ├── bench_vs_transformer.py
│   ├── small_benchmark.py
│   ├── test_main.py
│   ├── test_rope_debug.py
│   └── test_tokenizer.py
│
├── training/
│   ├── 3b_fine_web_edu.py
│   └── requirements.txt
│
├── wifi_ids/
│   ├── data.py
│   ├── models.py
│   ├── train_eval.py
│   └── results/
│       ├── results.json
│       ├── summary.txt
│       ├── results_table.tex
│       └── Experimental graphs
│
├── example.py
├── requirements.txt
├── pyproject.toml
├── LICENSE
├── README.md
└── OpenMythos_wireless_LaTex_pdf.pdf
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/AhmadSliqa/OpenMythos-WiFi-IDS.git
cd OpenMythos-WiFi-IDS
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
.venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install numpy matplotlib
```

NumPy is used by the Wi-Fi data pipeline, while Matplotlib is used for generating previews and experimental graphs.

## Running the Project

### 1. Run the OpenMythos Example

```bash
python example.py
```

This runs a small OpenMythos model example and displays its parameter count, output shapes, and recurrent stability information.

The example uses MLA by default. The Wi-Fi IDS experiment itself uses GQA.

### 2. Generate a Wi-Fi Dataset Preview

Run:

```bash
python wifi_ids/data.py
```

This generates a sample dataset and prints its shape and class counts.

To generate a visualization of example Wi-Fi traffic windows:

```bash
python wifi_ids/data.py --preview
```

The visualization is saved to:

```text
wifi_ids/results/fig_traffic_examples.png
```

### 3. Run a Quick Wi-Fi IDS Experiment

```bash
python wifi_ids/train_eval.py --quick
```

The quick option runs a smaller experiment to check that the training and evaluation pipeline works.

It uses fewer samples, fewer epochs, and one seed compared with the full experiment.

**Important:** Quick and full runs write to the same files in `wifi_ids/results/`. Running the quick experiment will replace the previously saved result files. Back up the full results before running it if you need to preserve them.

### 4. Run the Full Wi-Fi IDS Experiment

```bash
python wifi_ids/train_eval.py
```

This runs the complete experiment using the default configuration:

- 3 independent seeds.
- 10 epochs.
- 3,000 training samples.
- 800 validation samples.
- 3,000 standard test samples.
- 1,500 stealth test samples.
- Batch size of 64.
- Learning rate of 0.002.
- 4 training loops for OpenMythos.

### 5. Run with Custom Parameters

The training script also supports custom experiment settings.

Example:

```bash
python wifi_ids/train_eval.py --se
