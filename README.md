# TAR UMT AI Chatbot

A desktop assistant that answers questions about TAR UMT facilities, places and student services. It runs offline: a small neural network picks the topic of a question, then the app replies with a prepared answer.

An academic project by a team of three. Each of us trained a different algorithm; my neural network scored best, so the app uses it. It is not an official TAR UMT service, and its answers may be out of date.

## How it works

1. Words that look misspelled are matched to known words with `difflib`.
2. TF-IDF turns the question into numbers.
3. A Keras network (256, 128 and 64 units) chooses one of 50 topics.
4. The app shows an answer for that topic from `intents.json`.

The window is built with Tkinter. The model loads and predicts in background threads, so the window stays responsive.

## Results

Five-fold cross-validation of the best settings, from [`cv_tuning_report.txt`](code/model%20graph/cv_tuning_report.txt):

| Accuracy | F1 score | Precision | Recall |
|---:|---:|---:|---:|
| 93.10% ± 0.59 | 93.03% ± 0.62 | 93.44% ± 0.59 | 93.10% ± 0.59 |

This is measured on the project's own example questions (about 5,000 across 50 topics). Real questions worded differently can score lower. The other two algorithms in the comparison were SVM and Naive Bayes:

![Model comparison](code/model%20graph/model_comparison_v2.png)

## Run it

Needs a Python version supported by TensorFlow, with Tkinter included.

```bash
git clone https://github.com/chunjie0213-ai/tarumt-ai-chatbot.git
cd tarumt-ai-chatbot
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install tensorflow numpy scikit-learn
python code/tarumtAiBot.py
```

The trained model is included. To retrain it after editing `code/intents.json` (this replaces the saved model files):

```bash
pip install matplotlib seaborn
cd code
python DNN_model_train.py
```

The `.pickle` files can run code when loaded, so only use the ones from this repository or ones you made yourself.

## Files in `code/`

| File | Purpose |
|---|---|
| `tarumtAiBot.py` | The desktop app |
| `intents.json` | Topics, example questions and answers |
| `DNN_model_train.py` | Trains the network |
| `SVM_and_NB_model_train.py` | Trains the two comparison models |
| `cv_tuning.py` | Cross-validation and tuning |
| `UAT.py` | User acceptance test script |
| `model graph/` | Charts and the tuning report |

The full write-up is in [`Chatbot Report.pdf`](Chatbot%20Report.pdf).
