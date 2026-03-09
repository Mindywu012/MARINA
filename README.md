# MARINA

This repository contains the implementation of **MARINA**, A Lightweight Physics-Aware Framework for Multi-Scale Marine Heatwaves Forecasting :

![MARINA model architecture](figures/Picture%201.jpg)


1. **Stage1: Factor Mining** (`factors_mining/`)
2. **Stage2: Forecasting** (`forecasting/`)

## Repository Layout

```text
MARINA-V2/
  README.md
  requirements.txt
  factors_mining/
    train_weather_ppo_gp_daily.py
    train_weather_ppo_gp_hourly.py
    train_weather_ppo_gp_weekly.py
    scripts/
      daily/pool20/run.sh
      hourly/pool20/run.sh
      weekly/pool20/run.sh
    dataset/
  forecasting/
    run_nas_train.py
    script/run_nas_daily.sh
    models/
    exp/
    data_provider/
    datasets/
```

## Environment

Recommended:
- Linux
- CUDA-capable GPU
- Python 3.8+ (3.8/3.9 recommended)

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Stage 1: Factor Mining

### Data

Place factor-mining data under:

```text
factors_mining/dataset/qilb_data/
```

The current repository already contains a `factors_mining/dataset/` tree. If you use your own data, keep the same folder format.

Download the dataset from [google driver](https://drive.google.com/drive/folders/1K0O1v7xa1XHOmV79OJKYWnWPCG8ZoMbc?usp=sharing), and place them in `./factors_mining/dataset/qilb_data` folder.

### Run

```bash
cd factors_mining
```

Daily:

```bash
bash scripts/daily/pool20/run.sh
```

Hourly:

```bash
bash scripts/hourly/pool20/run.sh
```

Weekly:

```bash
bash scripts/weekly/pool20/run.sh
```

Notes:
- Different pool sizes are available in `scripts/*/pool40`, `pool100`, `pool150`, `pool200`.
- Some scripts may contain hardcoded GPU IDs; adjust `CUDA_VISIBLE_DEVICES` if needed.

## Stage 2: Forecasting

### Data

Forecasting data should be under:

```text
forecasting/datasets/
```
Download the dataset from [google driver](https://drive.google.com/drive/folders/1aViUmRjiH-HX0lK3Tg5inRXKmWdvj7CO?usp=sharing), and place them in `./forecasting/datasets` folder.

### Run with script

```bash
cd forecasting
bash script/run_nas_daily.sh
```

### Run with CLI

```bash
cd forecasting
export OPENAI_API_KEY=your_api_key
CUDA_VISIBLE_DEVICES=0 python run_nas_train.py \
  --search_strategy llm \
  --llm_model gpt-4-1106-preview \
  --nas_trials 10
```

## Key Forecasting Arguments

- `--freq`: time granularity (`d`, `h`, `w`)
- `--station`: station name (for example `ARN`)
- `--root_path`, `--data_path`: forecasting dataset path
- `--seq_len`, `--pred_len`, `--label_len`: sequence setup
- `--batch_size`, `--train_epochs`, `--learning_rate`: training setup
- `--nas_trials`, `--llm_model`, `--llm_temperature`: NAS/LLM setup
- `--nas_save_dir`, `--history_dir`: output locations

## Outputs

Typical forecasting outputs:
- `forecasting/nas/.../nas_results.json`
- `forecasting/nas/.../nas_results.csv`
- `forecasting/history/nas_marina_<freq>.json`
- `forecasting/history/nas_marina_performance_<freq>.json`
