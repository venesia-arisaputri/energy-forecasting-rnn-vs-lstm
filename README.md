# Household Energy Consumption Forecasting: RNN vs LSTM

## 1. Introduction

Forecasting household electricity demand supports grid balancing, demand-response programs, and smarter energy use at home. Consumption follows daily and weekly routines but also contains sudden, hard-to-predict peaks, which makes it a good test case for sequence models.

This project builds a complete forecasting pipeline in a single Google Colab notebook (`energy_forecasting_rnn_vs_lstm.ipynb`) and compares two recurrent neural networks, a **SimpleRNN** and an **LSTM**, on the same data and training setup. The pipeline covers:

1. Downloading the dataset from the UCI repository
2. Handling missing values
3. Preparing the data for training
4. Splitting the data chronologically
5. Training with early stopping based on validation loss
6. Evaluating both models on the test set
7. Explaining and summarizing the results

## 2. Case Description

The task is a supervised time-series regression problem: given the previous **24 hours** of electrical measurements, predict the household's **global active power (kW) for the next hour**.

| Setting | Value |
|---|---|
| Target | `Global_active_power` (kW) |
| Input window | 24 hours, all features |
| Forecast horizon | 1 hour ahead |
| Split | 70% train / 15% validation / 15% test (chronological) |
| Scaling | MinMaxScaler fitted on the training set only |
| Optimizer / loss | Adam (learning rate 1e-3) / MSE |
| Batch size | 64 |
| Max epochs | 50 |
| Early stopping | Monitor `val_loss`, patience 5, best weights restored |

Both models share the same architecture, so the recurrent layer is the only difference:

```
Input (24 x features) -> SimpleRNN(64) or LSTM(64) -> Dropout(0.2) -> Dense(32, ReLU) -> Dense(1)
```

The SimpleRNN is lightweight but can struggle to keep information over long sequences. The LSTM uses gated memory cells designed to capture longer temporal dependencies. The experiment checks whether that extra complexity pays off for this forecasting task.

## 3. Data Description

The project uses the [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) dataset. It contains measurements from a single household in Sceaux, near Paris, France, recorded every minute from December 2006 to November 2010, about 2.07 million readings in total.

| Variable | Description | Unit |
|---|---|---|
| `Global_active_power` | Household active power (target) | kW |
| `Global_reactive_power` | Household reactive power | kVAR |
| `Voltage` | Average voltage | V |
| `Global_intensity` | Average current intensity | A |
| `Sub_metering_1` | Kitchen (dishwasher, oven, microwave) | Wh |
| `Sub_metering_2` | Laundry room (washing machine, dryer, refrigerator, light) | Wh |
| `Sub_metering_3` | Electric water heater and air conditioner | Wh |

**Preprocessing**

- About 1.25% of the readings are missing, mostly in a few long gaps. Missing timestamps are restored, the data is averaged to hourly values (ignoring missing minutes), and hours that remain empty are filled by time-based interpolation.
- The hourly series has about 34,500 samples.
- Extra features are added: `Sub_metering_4` (energy not covered by the three sub-meters) and sine/cosine encodings of the hour of day and day of week.

## 4. Performance Analysis

Both models are evaluated on the held-out test set, which is the chronologically latest 15% of the data. Predictions are converted back to kW before computing the metrics.

| Metric | Meaning |
|---|---|
| MAE | Average absolute error in kW (lower is better) |
| MSE | Average squared error (penalizes large errors) |
| RMSE | Square root of MSE, in kW (lower is better) |
| R² | Share of the variance in consumption explained by the model (higher is better) |

### Results

| Model | MAE (kW) | MSE* | RMSE (kW) | R² | Parameters | Epochs run | Best epoch | Train time (s) |
|---|---|---|---|---|---|---|---|---|
| SimpleRNN | 0.3303 | 0.2193 | 0.4683 | 0.5532 | 7,041 | 13 | 8 | 72 |
| **LSTM** | **0.3206** | **0.2092** | **0.4574** | **0.5737** | 21,825 | 29 | 24 | 168 |

\*MSE is the squared RMSE (kW²), rounded.

### Analysis

- **Accuracy:** The LSTM scored better than the SimpleRNN on every metric. Its MAE is 2.9% lower (0.3206 vs 0.3303 kW) and its RMSE is 2.3% lower (0.4574 vs 0.4683 kW).
- **Fit:** The LSTM explains 57.4% of the variance in test-set consumption (R² = 0.5737) versus 55.3% for the SimpleRNN. Both models leave a large share unexplained. This is typical for single-household data, where appliance use and occupancy create irregular, hard-to-predict changes that the previous 24 hours of measurements and calendar features cannot fully capture.
- **Training behavior:** The SimpleRNN's validation loss stopped improving early (best epoch 8, stopped after 13 epochs). The LSTM kept improving much longer (best epoch 24, stopped after 29 epochs). The LSTM has about 3.1 times as many parameters (21,825 vs 7,041) and took about 2.3 times as long to train (168 s vs 72 s).
- **Practical significance:** The gain from the LSTM is small, roughly 2-3% on the error metrics, and it comes at a higher computational cost. The results come from one run with one random seed, so a gap this small should be confirmed over several seeds before drawing firm conclusions.

### Conclusion

The LSTM is the better model in this experiment, with lower error and higher R² than the SimpleRNN. The margin is modest, however, and the SimpleRNN remains a reasonable lightweight alternative when training speed and model size matter. Since both models leave about 43-45% of the variance unexplained, larger gains are more likely to come from changing the setup than from the architecture alone, for example a longer lookback window (such as 168 hours), additional features such as weather or holidays, or a deeper or bidirectional model.
