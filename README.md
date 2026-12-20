# My Binary Text Classification

A learning project about **classifying text with neural networks**: how to turn raw emails into sequences a model can train on, and how different architectures read them. Each email is classified as spam or not spam.

The same problem is approached with four TensorFlow models:

| Model | How it reads an email |
|---|---|
| `dense` | Averages the word embeddings, ignoring word order |
| `conv1d` | Slides filters over short groups of neighboring words |
| `lstm` | Reads the words in order, in both directions |
| `gru` | Same as the LSTM, with a simpler recurrent cell |

## From text to numbers

1. `TextVectorization` lowercases the text, strips punctuation and maps each word to an integer, keeping the 20,000 most common tokens.
2. Every email is cut or padded to 200 tokens.
3. An `Embedding` layer turns each integer into a learned vector of 64 values.
4. The model reads those vectors and ends in one sigmoid unit named `spam`. A probability of 0.50 or more counts as spam.

The vocabulary is built from the training split only. The vectorizer is part of each model, so saved models accept raw strings directly.

## Data

`emails.csv` has 5,728 emails with the columns `text` and `spam` (1 for spam, 0 for not spam). Removing 33 duplicates leaves 5,695, split 80/10/10:

| Split | Emails | Spam | Spam share |
|---|---|---|---|
| Train | 4,556 | 1,078 | 23.7% |
| Validation | 569 | 154 | 27.1% |
| Test | 570 | 136 | 23.9% |

## Results

| Model | Validation F1 | Test accuracy | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|
| `dense` | **0.994** | 0.986 | 0.971 | 0.971 | 0.971 |
| `conv1d` | 0.968 | 0.982 | 0.950 | 0.978 | 0.964 |
| `lstm` | 0.981 | 0.984 | 0.950 | 0.985 | 0.968 |
| `gru` | 0.990 | **0.991** | 0.971 | **0.993** | **0.982** |
| TF-IDF + logistic regression | 0.950 | 0.988 | **0.992** | 0.956 | 0.974 |
| Always predict not spam | 0.000 | 0.761 | - | 0.000 | 0.000 |

The four neural models come from `runs/results.csv`. The last two rows are reference points that were calculated separately on the same splits.

**What this shows**

- **The models are very close.** The test split has only 136 spam emails, so one missed email moves recall by about 0.7 points. On test, `gru` makes 5 mistakes out of 570 emails and `dense` makes 8, using a single seed.
- **Validation and test disagree on the winner.** `dense` has the best validation F1 and `gru` has the best test F1. Models should be chosen on validation, so `dense` is the default in `predict.py`.
- **A simple baseline matters.** Logistic regression beats every neural model except `gru` on test F1, so extra complexity buys little here.

### Limitations

- **Non-spam emails have giveaway words.** "vince" appears in 65% of non-spam emails and 2% of spam, and "enron" appears in 60% of non-spam emails and no spam. The models can lean on these names, so expect weaker results on other inboxes.
- **Long emails are cut.** About 53% of emails have more than 200 words, and everything past the limit is ignored.

## Project structure

```text
.
├── emails.csv
├── requirements.txt
├── data_correction.py
├── data_court.py
├── vectorization.py
├── common.py
├── train.py
├── diagnostics.py
├── sandbox.py
├── predict.py
├── initial.py
├── custom_models/
│   ├── dense.py
│   ├── conv1d.py
│   ├── lstm.py
│   └── gru.py
└── runs/
```

| File | Purpose |
|---|---|
| `data_correction.py` | Cleans, shuffles and splits the emails, then saves `numpy_arrays.npz` |
| `data_court.py` | Builds the batched `tf.data` datasets |
| `vectorization.py` | Creates the text vectorizer and adapts it to the training split |
| `common.py` | Shared settings |
| `custom_models/` | One function per architecture |
| `train.py` | Compiles and trains a model with early stopping and checkpointing |
| `diagnostics.py` | Calculates metrics and saves confusion matrices |
| `sandbox.py` | Trains and evaluates all four models |
| `predict.py` | Classifies new text with a saved model |
| `initial.py` | Early notes on pre-trained models, not part of the pipeline |

`initial.py` also needs `transformers` and a separate `helpers` package that is **not included in this repository**. Nothing else depends on them.

## Setup

Developed with Python 3.11.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run everything from the project root. Prepare the data first:

```bash
python data_correction.py
```

Then train and evaluate all four models, which took about 20 minutes on an Apple M4 that was busy with other work:

```bash
python sandbox.py
```

Each model gets a folder in `runs/` with `best.keras`, `history.csv` and its confusion matrices. The combined metrics are saved to `runs/results.csv`. The seed is fixed, so repeated runs on the same machine should give the same results.

To classify new text:

```bash
python predict.py "Subject: claim your free prize now click here to win cash"
python predict.py "Subject: meeting moved to friday" --model gru
```

## Roadmap

- [x] Clean and split the data
- [x] Build the vectorizer and datasets
- [x] Train Dense, Conv1D, LSTM and GRU baselines
- [x] Evaluate on the test split
- [ ] Repeat training with several seeds
- [ ] Compare longer sequence lengths
- [ ] Tune the models
- [ ] Fine-tune BERT, DistilBERT, RoBERTa and DeBERTa in PyTorch
