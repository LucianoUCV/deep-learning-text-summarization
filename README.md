# News summarization with BART and T5

Gligorascu Florin-Lucian

BART-base and T5-base each receive exactly 1,179,648 trainable weights in the decoder. I fine-tuned both models for one pass over the same 20,000 CNN/DailyMail articles. The two retained checkpoints use the lowest validation loss within their model family.

## Local summarizer

The app loads the [T5 adapter](model/) selected on 1,000 validation articles. T5 scored 40.83 ROUGE-Lsum and BART scored 37.82. Only locally trained adapters were eligible. [Validation results](results/study/validation/means.csv) and [selection record](model/selection.json).

Run these commands from the repository root with Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export HF_HUB_DISABLE_XET=1
python -m app
```

Open [the local app](http://127.0.0.1:8765). The first run downloads T5-base, about 900 MB. The model reads up to 512 tokens, including the task prefix. The app flags truncation and numerals absent from the source. Always compare the summary against the article. The Redwick example is fictional. Stop the server with Ctrl+C.

## Training

The [training code](src/train.py) adapts the query and value projections in decoder self-attention and cross-attention. BART has six decoder layers and uses rank 32. T5 has twelve and uses rank 16. The [training logs](results/study/) include every loss and the update chosen for each model.

To rerun the comparison from scratch in a new directory, start from the project root using the environment above.

```sh
python -m src.reproduce cache/retraining
```

The [pilot study](https://github.com/LucianoUCV/deep-learning-text-summarization/tree/pilot-bart) compares two BART adapter ranks. Its data and notebook are separate from the BART/T5 comparison in `src/`.
