# OutageVLM

**Multimodal Fusion for Power Outage Prediction.**

OutageVLM is a vision-language model for state-level power outage forecasting.
It extends [Time-VLM](https://github.com/ChengsenWang/ICML25-TimeVLM) with three components:

- **SRS** (Selective Representation Spaces) — replaces the standard patch embedding so the model focuses on the most informative segments.
- **ConFu** (Contrastive Fusion) — pairwise + higher-order InfoNCE losses across the time-series, vision, and text modalities.
- **AFF** (Adaptive Frequency Fusion) — fuses RAL and VLM predictions in the frequency domain via learnable low/mid/high-band weights.

Probabilistic forecasts are produced with a Gaussian uncertainty head trained by NLL; we report MSE, MAE, and CRPS.

## Repository layout

```
OutageVLM/
├── src/TimeVLM/          # model definition (SRS + ConFu + AFF + UQ)
├── data_provider/        # dataset / dataloader (incl. Dataset_Outage)
├── exp/                  # training & evaluation loop
├── layers/               # building blocks (AFF, attention, etc.)
├── models/               # baseline model code (kept for compatibility)
├── scripts/              # bash entrypoints for each experiment
├── utils/                # misc utilities
└── run.py                # command-line entrypoint
```

Data preprocessing helper (in the parent directory in our setup, copy in if needed):

- `make_states.py` — aggregates EAGLE-I raw county-level data into per-state 15-minute series.

## Data

We use the [EAGLE-I 2025 outage dataset](https://eagle-i.doe.gov/) from Oak Ridge National Lab.
The raw file (`eaglei_outages_2025.csv`, ~30M rows) is **not** included.

To regenerate the per-state series:

```bash
python make_states.py
```

This produces `{state}_outages_2025_15min.csv` for each state (timestamp + total `customers_out`).
We evaluate on six states: **TX, NY, FL, NC, GA, LA**.

## Setup

```bash
pip install torch>=2.0 transformers scikit-learn pandas numpy scipy matplotlib
```

CLIP weights (`openai/clip-vit-base-patch32`) are downloaded automatically on first run.

## Quick start

Train all six states with the configurations reported in the paper:

```bash
bash scripts/run_outage.sh /path/to/data_root 0     # data root, GPU index
```

Single-state example (Texas, three horizons):

```bash
python run.py \
  --task_name long_term_forecast --is_training 1 \
  --model_id outage_texas_pl24 --model TimeVLM --data outage \
  --root_path /path/to/data --data_path texas_outages_2025_15min.csv \
  --features S --target customers_out --freq t \
  --seq_len 96 --label_len 48 --pred_len 24 \
  --enc_in 1 --dec_in 1 --c_out 1 \
  --d_model 128 --patch_len 16 --stride 8 --padding 8 \
  --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
  --train_epochs 20 --patience 5 \
  --vlm_type CLIP --image_size 224 --periodicity 96 \
  --use_spatial False --use_topology False --use_uq True \
  --confu_lambda 0.1 --confu_embed_dim 128 \
  --srs_hidden_size 64 --srs_alpha 2.0 \
  --aff_low_ratio 0.1 --aff_high_ratio 0.3 \
  --scaler_type robust --clip_percentile 100.0
```

## Hyperparameters (per state)

| State | seq_len | label_len | lr     | epochs/patience | confu_lambda | srs_alpha | aff (low/high) |
|-------|---------|-----------|--------|------------------|--------------|-----------|----------------|
| TX    | 96      | 48        | 1e-3   | 20 / 5           | 0.1          | 2.0       | 0.1 / 0.3      |
| NY    | 192     | 96        | 5e-4   | 30 / 8           | 0.05         | 2.0       | 0.1 / 0.3      |
| FL    | 96      | 48        | 1e-3   | 20 / 5           | 0.1          | 2.0       | 0.1 / 0.3      |
| NC    | 192     | 96        | 5e-4   | 30 / 8           | 0.05         | 2.0       | 0.1 / 0.3      |
| GA    | 192     | 96        | 5e-4   | 30 / 8           | 0.05         | 2.0       | 0.1 / 0.3      |
| LA    | 192     | 96        | 5e-4   | 30 / 8           | 0.01         | 1.0       | 0.2 / 0.2      |

Shared: batch 32, d_model 128, patch 16/stride 8, dropout 0.1, CLIP-ViT-B/32, image 224, periodicity 96, log1p + RobustScaler.

## Ablations

```bash
bash scripts/run_ablation.sh           # full per-state ablation
bash scripts/run_ablation_unified.sh   # unified-config ablation
```

Each removes one component at a time: `--use_uq False`, `--confu_lambda 0.0`, or `--use_aff False`.

## Acknowledgments

The base implementation extends Time-VLM (ICML 2025). EAGLE-I data is courtesy of Oak Ridge National Laboratory.
