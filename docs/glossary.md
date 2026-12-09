# Glossary & Acronyms

## Glossary of terms

| Term | Definition |
|---|---|
| Edge AI Devices (Model) | AI models deployed directly on resource-constrained hardware to enable safe, rapid, real-time decision-making, such as predicting aircraft engine faults at the sensor source. |
| MA1DCNN | Multi-Head Attention 1-Dimensional Convolutional Neural Network — combines 1D convolution layers (local pattern extraction from time-series sensor data) with attention. **Correction (confirmed against `src/edge_fault_dx/models/ma1dcnn.py`):** this project's real implementation uses a Channel Attention Module (CAM, squeeze-and-excitation style) and an Elementwise Attention Module (EAM, 1×1-conv + sigmoid gate), not transformer-style multi-head self-attention — "multi-head" in the architecture's name refers to the two attention heads/modules (channel + elementwise), not multiple self-attention heads. |
| ROC-AUC | Receiver Operating Characteristic – Area Under the Curve. Evaluates a model's overall effectiveness and discrimination — its ability to distinguish engine fault conditions from healthy conditions. |
| NASA CMAPSS (N-CMAPSS) | New Commercial Modular Aero-Propulsion System Simulation — NASA's benchmark dataset simulating a large turbofan engine's run-to-failure and degradation process under realistic flight conditions. |
| Macro-Precision | Measures a model's ability to identify true fault events while minimizing false alarms, evaluating all fault classes equally so majority classes don't overshadow minority classes. |
| Optuna | Hyperparameter-tuning engine (learning rate, dropout, batch size, weights) that balances diagnostic accuracy against efficient operation on resource-constrained edge hardware. |
| Mixed-Precision Training | Optimization technique that preserves accuracy on resource-constrained edge hardware while reducing memory footprint and increasing data-processing throughput. |
| W (Flight-Condition Descriptors) | N-CMAPSS's variable group for aircraft operating conditions during flight: altitude, flight Mach number, throttle-resolver angle (TRA), fan-inlet temperature (T2). |
| Xs (Sensor Measurements) | N-CMAPSS's variable group for physical sensor readings: fan/core speed (Nf, Nc), station temperatures (T24, T30, P40). |
| EDA (Exploratory Data Analysis) | Initial analysis of a dataset to summarize its main characteristics, find hidden patterns, and spot anomalies using visual tools and summary statistics before formal modeling. |
| CAM (Channel Attention Module) | MA1DCNN's first attention mechanism — a squeeze-and-excitation-style block (Hu, Shen, & Sun, 2018) that learns one scalar weight per channel, applied back multiplicatively. |
| EAM (Elementwise Attention Module) | MA1DCNN's second attention mechanism — a 1×1 convolution collapsing all channels to one scalar weight per timestep, via a sigmoid gate, applied back multiplicatively. |
| Retention bar | The minimum macro-F1 a compressed/quantized checkpoint must clear to be accepted: confirmed baseline macro-F1 − 0.05 (5 percentage points absolute). |
| PTQ (Post-Training Quantization) | Static INT8 quantization that calibrates scale/zero-point from a calibration pass over real batches, without updating any model weights. |
| QAT (Quantization-Aware Training) | INT8 quantization that fine-tunes model weights through fake-quantization nodes for several epochs, so the weights themselves adapt to INT8 rounding — used in this project whenever PTQ alone misses the retention bar. |
| NSGA-II | Non-dominated Sorting Genetic Algorithm II (Deb, Pratap, Agarwal, & Meyarivan, 2002) — the multi-objective evolutionary search algorithm Optuna uses by default for a multi-objective study (2+ objectives) when no sampler is explicitly set; this project's real 30-trial hyperparameter search used this default, not the single-objective TPE sampler. |
| Pareto front / knee point | In a multi-objective search, the set of trials where no other trial is at least as good on every objective and strictly better on one (the Pareto front); the "knee point" is the front point past which buying more of one objective costs disproportionately more of the other. |
| Structured pruning | Removing whole output channels (ranked by L1 norm of each channel's filter weights) rather than individual weights, so the resulting model is smaller and faster without needing sparse-kernel support. |
| Paired t-test (Student's t-test) | A statistical test (Student [Gosset], 1908) comparing two sets of matched measurements by their mean difference in units of its own standard error — used in this project to compare MA1DCNN's and a standard CNN's noise-induced accuracy drop under identical (seed-matched) noise conditions. |
| SNR (Signal-to-Noise Ratio, dB) | A decibel measure of signal power relative to noise power; this project injects Gaussian noise at fixed target SNR levels (training: −6 dB; evaluation: 0/10/20 dB) to measure noise robustness. |
| Macro-F1 | The F1 score (harmonic mean of precision and recall) computed per label and then averaged unweighted across labels, so rare fault classes count equally with common ones — this project's primary reported accuracy metric. |
| fbgemm | PyTorch's x86 CPU backend for quantized INT8 kernels — the backend this project's real PTQ/QAT runs use, since eager-mode quantized ops only have CPU kernels. |
| StandardCNN | The ablation baseline used to test H1's comparative claim — MA1DCNN with its CAM and EAM attention modules removed and nothing else changed, run through the identical compression pipeline, for an architecture-only comparison. |

## Acronyms

| Acronym | Definition |
|---|---|
| AI | Artificial Intelligence |
| CNN | Convolutional Neural Network |
| MA1DCNN | Multi-Head Attention One-Dimensional Convolution Neural Network |
| E-O MA1DCNN | Edge-Optimized Multi-Head Attention One-Dimensional Convolution Neural Network |
| ADCNN | Attention-Based Convolutional Neural Network |
| ROC-AUC | Receiver Operating Characteristic Area Under the Curve |
| NASA | National Aeronautics and Space Administration |
| CMAPSS | Commercial Modular Aero-Propulsion System Simulation |
| ReMAP | Real-time condition-based Maintenance for Adaptive Aircraft maintenance Planning |
