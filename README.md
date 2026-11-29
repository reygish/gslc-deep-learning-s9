# ETH Price Prediction using RNN and LSTM

Deep Learning assignment: learning the basics of RNN and LSTM by using them to predict the price of Ethereum (ETH).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/reygish/gslc-deep-learning-s9/blob/main/eth_rnn_lstm.ipynb)

## 1. Introduction

A normal neural network looks at each input on its own, but a lot of data comes as a sequence where the order matters, like text, sensor readings or prices. A **Recurrent Neural Network (RNN)** handles this by keeping a hidden state that is passed from one time step to the next, so it "remembers" what it has seen before.

The problem with a simple RNN is the **vanishing gradient**: during training the gradient gets multiplied again and again through time, so it becomes very small and the network forgets things from far back.

**LSTM (Long Short-Term Memory)** fixes this with a cell state and three gates:
- **Forget gate:** decides what to remove from memory
- **Input gate:** decides what new information to store
- **Output gate:** decides what to output

Because of this, an LSTM can remember longer patterns than a SimpleRNN, but it has about 4x more parameters.

In this project I train a SimpleRNN and an LSTM on the same data and compare them.

## 2. Case Description

**Goal:** predict the **next day closing price of ETH (in USD)** using the closing prices of the last **60 days**.

```
[price day 1, price day 2, ..., price day 60]  ->  RNN / LSTM  ->  price day 61
```

I chose ETH because:
- price data is a time series, which is what RNNs are made for
- crypto trades every day (no weekends or holidays), so there are no gaps in the data
- ETH is very volatile, so it is a hard test for the models

To check if the models are actually useful, I compare them with a **Naive baseline**: tomorrow's price = today's price. If a model can't beat this, it didn't really learn anything useful.

## 3. Data Description

| | |
|---|---|
| Source | Yahoo Finance (`ETH-USD`), downloaded with the `yfinance` library |
| Period | 9 Nov 2017 to 28 Nov 2026 (daily) |
| Rows | 3,307 days, no missing values |
| Columns | Date, Open, High, Low, Close, Volume |
| Used for the model | Close only |
| File | [`eth_daily.csv`](eth_daily.csv) |

Close price summary: min **$84.31**, max **$4,831.35**, mean **$1,737.12**.

![ETH price](images/price.png)

**Preprocessing**
1. Take the log of the Close price, because the price goes from under $100 to almost $5,000.
2. Split by time (not random): **70% train, 15% validation, 15% test**.
3. Scale to 0 to 1 with MinMaxScaler, fitted on the training data only so there is no data leakage.
4. Make sliding windows of 60 days, so the input shape is `(samples, 60, 1)`.

| Set | Windows | Period of the predicted days |
|---|---|---|
| Train | 2,254 | Jan 2018 to Mar 2024 |
| Validation | 496 | Mar 2024 to Jul 2025 |
| Test | 497 | 20 Jul 2025 to 28 Nov 2026 |

> If `yfinance` doesn't work (it sometimes fails in Google Colab), download [`eth_daily.csv`](eth_daily.csv), upload it in Colab with the folder icon on the left, and run the cell again. The notebook will load the CSV instead.

## 4. Performance Analysis

Both models use the same layers: 2 recurrent layers (64 and 32 units), dropout 0.2, and 1 output neuron. They also use the same Adam optimizer, MSE loss and early stopping (patience 10). The only difference is SimpleRNN vs LSTM. Training was done on CPU.

**Results on the test set** (prices converted back to USD):

| Model | RMSE | MAE | MAPE | R² | Direction accuracy | Epochs | Params |
|---|---|---|---|---|---|---|---|
| Naive (today = tomorrow) | $98.81 | $63.93 | 2.29% | 0.9874 | - | - | - |
| SimpleRNN | $124.53 | $86.28 | 3.08% | 0.9800 | 50.7% | 49 | 7,361 |
| LSTM | $214.16 | $152.51 | 5.64% | 0.9410 | 50.5% | 12 | 29,345 |

![Test predictions](images/test_predictions.png)

![Last 60 days](images/last_60_days.png)

![Loss curves](images/loss.png)

**What I found**
- **Naive beat both models.** Just copying yesterday's price gives the lowest error.
- **SimpleRNN** follows the price closely, but in the last 60 days plot its line is basically the real price shifted 1 day to the right. So it mostly learned to copy the last value.
- **LSTM** gives a smooth line, like a moving average. It reacts slowly to big jumps and drops, so its error is higher. Its validation loss was noisy and early stopping stopped it after 12 epochs, so it is probably undertrained.
- **Direction accuracy** is around 50% for both, which is the same as flipping a coin. With 497 test days, anything between roughly 46% and 54% can happen just by chance.
- **R²** looks very high for every model (even Naive gets 0.987) because the price has a big trend, so R² is not a good way to compare models here.
- LSTM has 4x more parameters than SimpleRNN, but that didn't help, because the next day price depends mostly on the last few days and not on long-term memory.

**Conclusion:** daily crypto prices behave close to a random walk, so using only past prices is not enough to predict tomorrow's price. Things I could try next: predict returns (% change) instead of the price, add more features (volume, BTC price, technical indicators), or train the LSTM longer with more patience and a lower learning rate.

**Note about the Mac GPU:** on my MacBook, training on the GPU (tensorflow-metal) was extremely slow for RNN/LSTM, and no epoch finished even after several minutes. RNNs process time steps one by one, so the GPU can't do much in parallel, and tensorflow-metal doesn't have an optimized LSTM kernel. Training on the CPU only took a few seconds per epoch, so the notebook turns the GPU off.

## 5. Coding

All the code is in [`eth_rnn_lstm.ipynb`](eth_rnn_lstm.ipynb).

**Steps in the notebook**
1. Import libraries and turn off the GPU
2. Download data with yfinance (or load `eth_daily.csv`)
3. Plot the price
4. Preprocessing: log, split, scale, sliding windows
5. Build and train the SimpleRNN, then the LSTM
6. Plot the loss curves
7. Evaluate with RMSE, MAE, MAPE, R² and direction accuracy, and compare with Naive
8. Plot actual vs predicted prices

**Model code**
```python
def build_model(cell):
    model = keras.Sequential([
        layers.Input(shape=(WINDOW, 1)),
        cell(64, return_sequences=True),
        layers.Dropout(0.2),
        cell(32),
        layers.Dropout(0.2),
        layers.Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

rnn = build_model(layers.SimpleRNN)
lstm = build_model(layers.LSTM)
```

**How to run**

*Google Colab:* click the "Open in Colab" badge at the top, then `Runtime > Run all`.

*Locally:*
```bash
pip install tensorflow yfinance scikit-learn pandas matplotlib jupyter
jupyter notebook eth_rnn_lstm.ipynb
```

**Libraries:** TensorFlow / Keras, yfinance, pandas, NumPy, scikit-learn, Matplotlib

> This project is only for learning about RNN and LSTM. It is not financial advice.
