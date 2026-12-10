# CyLinear: A Linear Model with Multi-Cycle Decomposition for Time Series Forecasting

## Updates

🚩 **News**: The official code of CyLinear is released.

## Abstract

Accurate long-term time series forecasting is essential for reliable planning and decision-making in real-world
systems. Capturing multiple periodic structures and their variations across channels and local windows is crucial for
modeling long-range dependencies and improving forecasting performance. However, existing explicit cycle-template
methods typically model only a single selected period and use the future cyclic component solely for forecast
composition, overlooking multiple periodic patterns and phase-dependent residual variation after cycle removal. To
address these limitations, we propose **CyLinear**, a linear-based forecaster built on **Multi-Cycle Decomposition**
with **Cycle-Guided Residual Prediction** at each stage. Specifically, Multi-Cycle Decomposition learns
channel-specific cycle templates at multiple candidate periods and successively removes their phase-aligned
historical cyclic components, extending explicit cycle modeling beyond a single period. Cycle-Guided Residual
Prediction uses each phase-aligned future cyclic component to guide the prediction of phase-dependent variation
remaining after cycle removal. Across eight benchmarks, CyLinear achieves state-of-the-art forecasting performance,
ranking first in 63 of 80 metric entries, while maintaining favorable computational efficiency. Further analyses
support the proposed designs, and an Electricity case study shows that the learned cycle templates capture distinct
channel-specific daily and weekly patterns consistent with typical human activity routines.

<p align="center">
<img src="./figures/architecture.png" width="900" alt="Overall architecture of CyLinear">
</p>

## Main Results

We evaluate CyLinear on eight real-world benchmarks: ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity (ECL),
Traffic and Solar-Energy. The look-back length is `L = 96` and the horizons are `H ∈ {96, 192, 336, 720}`.
CyLinear ranks first in **63 of the 80** reported results: 26 of 40 for MSE and 37 of 40 for MAE. The results are
averaged over ten independent runs.

<p align="center">
<img src="./figures/main_results.png" width="900" alt="Long-term forecasting results">
</p>

## Learned Cycle Templates

To examine the channel-specific periodic structure learned by CyLinear, we visualize the calendar-aligned composite
cycle patterns of two Electricity channels (`L = 96`, `H = 720`). The benchmark contains 321 anonymous client-level
electricity load series with timestamps in Portuguese local time.

<p align="center">
<img src="./figures/learned_cycles.png" width="600" alt="Learned composite cycle patterns on Electricity">
</p>

- **Channel 9.**
  - On weekdays, it peaks at about 13:00–14:00 and 16:00–19:00, with troughs near midnight.
  - On weekends, the amplitude is much smaller and the peaks shift toward early morning or noon.
  - This profile broadly matches daytime work, lunch and late-afternoon activity. It may reflect electricity use in
    commercial, office or food-service settings.
- **Channel 16.**
  - On weekdays, it peaks at about 08:00 and 19:00–21:00.
  - On weekends, the peaks shift toward noon and the peak-to-trough variation is larger.
  - This pattern is consistent with activity before and after work hours. It may come from residential consumers or
    other users who use more electricity at weekends.

The clients are anonymous, so the channels cannot be attributed with certainty. Still, the two channels differ in
peak timing and amplitude throughout the week. This shows that the learned templates capture distinct
channel-specific daily and weekly structures.

## Getting Started

### Environment Requirements

The code was tested with Python 3.9 and PyTorch 2.6.0 (CUDA 12.4).

```
conda create -n CyLinear python=3.9
conda activate CyLinear
pip install -r requirements.txt
```

### Data Preparation

The datasets can be obtained from the [Google Drive](https://drive.google.com/file/d/1l51QsKvQPcqILT3DwfjCgx8Dsg2rpjot/view?usp=drive_link)
provided by [iTransformer](https://github.com/thuml/iTransformer), or from
[Time-Series-Library](https://github.com/thuml/Time-Series-Library). Create a folder named `./dataset` and put the
data files directly in it:

```
dataset/
├── ETTh1.csv
├── ETTh2.csv
├── ETTm1.csv
├── ETTm2.csv
├── weather.csv
├── electricity.csv
├── traffic.csv
└── solar_AL.txt
```

### Training and Evaluation

We provide one script per dataset under `./scripts/CyLinear/`. Each script runs the four horizons with
`L = 96` and that dataset's hyper-parameters. The argument is the GPU index:

```
bash scripts/CyLinear/etth1.sh 0
bash scripts/CyLinear/etth2.sh 0
bash scripts/CyLinear/ettm1.sh 0
bash scripts/CyLinear/ettm2.sh 0
bash scripts/CyLinear/weather.sh 0
bash scripts/CyLinear/electricity.sh 0
bash scripts/CyLinear/traffic.sh 0
bash scripts/CyLinear/solar.sh 0
```

The test MSE and MAE are printed and appended to `result_long_term_forecast.txt`. Each script runs one seed
(`--random_seed`, default 2026). The main results in the paper are averaged over ten runs with different seeds.

## Citation

If you find this repo useful, please cite our paper.

```
@misc{yang2027cylinear,
  title  = {CyLinear: A Linear Model with Multi-Cycle Decomposition for Time Series Forecasting},
  author = {Yang, Guangyu and Jiang, Renhe and Li, Dongyuan and Zhang, Boyuan and Song, Xuan},
  year   = {2027}
}
```

## Acknowledgement

We appreciate the following GitHub repositories for their valuable code bases and datasets:

- Time-Series-Library (https://github.com/thuml/Time-Series-Library)
- CycleNet (https://github.com/ACAT-SCUT/CycleNet)
- iTransformer (https://github.com/thuml/iTransformer)
- RevIN (https://github.com/ts-kim/RevIN)

## Contact

If you have any questions or suggestions, please open an issue or contact Guangyu Yang (yanggy24@mails.jlu.edu.cn).
