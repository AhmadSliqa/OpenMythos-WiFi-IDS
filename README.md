# OpenMythos: A Recurrent AI Model and a Simulation-Based Wi-Fi IDS

![Python](https://img.shields.io/badge/Python-3.14-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Implemented-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Application](https://img.shields.io/badge/Application-Wi--Fi%20IDS-blueviolet?style=for-the-badge)

> **Disclaimer:** This project is an independent academic application built upon the open-source OpenMythos project. OpenMythos is a theoretical reconstruction based on publicly available research and speculation. It is not affiliated with, endorsed by, or connected to Anthropic or any of its proprietary systems.

## Overview

This project adapts the **OpenMythos Recurrent-Depth Transformer (RDT)** architecture to a wireless network security application: a simulation-based Wi-Fi Intrusion Detection System (IDS).

The original OpenMythos architecture uses three main stages:

- **Prelude:** Initial transformer processing.
- **Recurrent Block:** A shared transformer block executed through multiple iterations.
- **Coda:** Final processing stage.

In this project, the original text-oriented model is adapted to process numerical wireless activity features and classify simulated Wi-Fi network behavior.

The system identifies three categories:

| Class | Description |
|---|---|
| Normal | Normal wireless network activity |
| Deauth Flood | Simulated deauthentication flooding behavior |
| Rogue AP | Simulated rogue access point activity |

The main objective is to explore how recurrent transformer architectures can be applied to wireless intrusion detection and compare their performance with other detection approaches.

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

The Wi-Fi classification model uses the following components:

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

The Wi-Fi IDS experiment uses **GQA attention**. Although the original OpenMythos repository also supports MLA, MLA is not used in this classification experiment.

The adapted Wi-Fi model does not use a text tokenizer or language-model vocabulary.

## Dataset

The experiments use a synthetically generated Wi-Fi dataset.

Each sample represents a sequence of **32 time steps**, with **9 numerical features** at each time step.

### Input Features

| Feature | Description |
|---|---|
| beacon | Number of beacon frames |
| probe_req | Number of probe request frames |
| probe_resp | Number of probe response frames |
| auth | Number of authentication frames |
| assoc | Number of association frames |
| deauth | Number of deauthentication frames |
| data | Number of data frames |
| rssi_max | Maximum received signal strength indicator |
| rogue_beacon | Rogue beacon indicator |

### Dataset Splits

| Dataset | Samples |
|---|---:|
| Training | 3,000 |
| Validation | 800 |
| Standard Test | 3,000 |
| Stealth Test | 1,500 |

The stealth test dataset contains less obvious simulated attack patterns and is used to evaluate detection performance under more challenging conditions.

**Dataset Disclaimer:** All Wi-Fi samples are generated programmatically using simulation scenarios and predefined assumptions. The dataset was not collected from real wireless networks, and no real wireless attacks were performed.

## Training and Experimental Setup

The experiments compare three detection approaches:

1. **OpenMythos:** The adapted recurrent-depth model.
2. **Transformer:** A standard Transformer baseline with a comparable parameter budget.
3. **Rule-Based Detector:** A detection system based on predefined rules.

The neural models were trained using:

- 10 training epochs.
- 3 independent random seeds.
- Training and validation datasets.
- Standard and stealth evaluation datasets.

The evaluation examines classification performance, false alarms, attack detection, and the effect of changing the number of recurrent loops.

## Experimental Results

### Standard Test Results

| Model | Macro-F1 |
|---|---:|
| Rule-Based Detector | 94.5% |
| Transformer | 99.6% |
| **OpenMythos** | **99.9%** |

### Stealth Test Results

| Model | Macro-F1 |
|---|---:|
| Rule-Based Detector | 47.1% |
| Transformer | 83.3% |
| **OpenMythos** | **90.1%** |

OpenMythos achieved the highest Macro-F1 in both evaluation settings within the generated dataset.

The stealth evaluation is particularly important because it examines less obvious simulated attack patterns rather than only the standard scenarios.

These results demonstrate the behavior of the models under the project's simulation assumptions. They do not establish equivalent performance on real-world wireless networks.

## Recurrent Loop Experiment

An additional experiment examined the effect of changing the requested number of recurrent loops during inference.

| Requested Loops | Standard Macro-F1 | Stealth Macro-F1 |
|---:|---:|---:|
| 1 | 99.9% | 89.7% |
| 2 | 99.9% | 89.9% |
| 3 | 99.9% | 90.0% |
| 4 | 99.9% | 90.1% |
| 6 | 99.9% | 90.1% |
| 8 | 99.9% | 90.1% |
| 12 | 99.9% | 90.1% |

The results show that increasing the number of recurrent loops produced small improvements in stealth detection, with performance approaching a plateau at higher loop counts.

## Repository Structure

```text
OpenMythos-WiFi-IDS/
│
├── open_mythos/
│   └── Original OpenMythos implementation
│
├── wifi_ids/
│   └── Wi-Fi IDS application and experiments
│
├── tests/
│   └── Project tests
│
├── report_assets/
│   └── Project screenshots and evidence
│
├── example.py
├── requirements.txt
├── README.md
├── LICENSE
│
├── Report/
│   └── Project report
│
└── Presentation/
    └── Project presentation
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/OpenMythos-WiFi-IDS.git
cd OpenMythos-WiFi-IDS
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the example:

```bash
python example.py
```

The Wi-Fi IDS training and evaluation scripts are located in the `wifi_ids/` directory.

The project tests can be executed using:

```bash
pytest tests/test_main.py -q
```

Refer to the individual scripts in `wifi_ids/` for the corresponding training, evaluation, and experiment procedures.

## Limitations and Future Work

- The dataset is synthetic and does not represent actual captured Wi-Fi traffic.
- Attack scenarios are simulated using predefined generation assumptions.
- The reported results are limited to the generated dataset and experimental setup.
- Further evaluation using real wireless traffic in a controlled environment is required.
- Additional attack scenarios and more diverse wireless conditions could be explored in future work.

## References

### Original Project

Kye Gomez, **OpenMythos: A Theoretical Reconstruction of the Claude Mythos Architecture**.

Repository: https://github.com/kyegomez/OpenMythos

### Related Research

- Universal Transformers: https://arxiv.org/abs/1807.03819
- Reasoning with Latent Thoughts: https://arxiv.org/abs/2502.17416
- Relaxed Recursive Transformers: https://arxiv.org/abs/2410.20672

## Citation

If you use the original OpenMythos implementation, please acknowledge its original author and repository:

```bibtex
@software{gomez2026openmythos,
  author = {Kye Gomez},
  title = {OpenMythos: A Theoretical Reconstruction of the Claude Mythos Architecture},
  year = {2026},
  url = {https://github.com/kyegomez/OpenMythos}
}
```

## License

The original OpenMythos project is distributed under the **MIT License**.

Copyright (c) 2026 Kye Gomez.

The original MIT license and copyright notices are retained. See the `LICENSE` file for the complete license text.

The Wi-Fi IDS application, synthetic data generation, experiments, and project-specific modifications are additional work developed for this project.

## Acknowledgments

Special thanks to **Kye Gomez** for developing the original OpenMythos project, which provided the architectural foundation for this wireless security application.
