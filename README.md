# News summarization with BART and LoRA

Gligorascu Florin-Lucian

[Notebook](summarization.ipynb) · [Open in Colab](https://colab.research.google.com/github/LucianoUCV/deep-learning-text-summarization/blob/main/summarization.ipynb)

Does a larger LoRA adapter help BART write better news highlights? I compare ranks 8 and 32 with the same 4,096 CNN/DailyMail training articles, three training seeds and 512 held-out articles. Rank 32 updates four times as many parameters. Lead-3, a word-count control and the original BART checkpoint show how far simple copying goes.

## Results

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum | Mean words |
|---|---:|---:|---:|---:|---:|
| Lead-3 | 40.06 | 17.31 | 25.17 | 36.49 | 76.4 |
| Length-matched prefix | 39.65 | 16.77 | 24.76 | 36.14 | 70.0 |
| BART-base | 40.08 | 17.03 | 24.89 | 36.62 | 75.5 |
| BART + LoRA, rank 8 | 37.65 | 15.17 | 24.66 | 35.33 | 70.0 |
| BART + LoRA, rank 32 | 37.82 | 15.11 | 24.69 | 35.46 | 69.7 |

Rank 32 lowered validation loss in all three runs. Its mean advantage over rank 8 was 0.13 ROUGE-Lsum points, with a paired 95% bootstrap interval from −0.25 to +0.51. This sample gives little evidence of a benefit from the extra parameters. The frozen model copied heavily. Only 1.8% of its word pairs were absent from the source.

![Training and validation loss for the two LoRA ranks](results/figures/loss.png)

The quality of individual claims can differ from the overlap score. In story 113, the highest-scoring adapted summary gave a footballer the wrong club and scoring record. The full article fit in BART's input window.

## Reproduce the results

Use Python 3.12. All commands below run from the project root. The recorded experiment used PyTorch 2.8.0 on an Apple M4 with 24 GB of unified memory. The code selects CUDA, then MPS, then CPU. Cross-device training can change predictions even with identical seeds.

1. Clone the repository and install the pinned experiment dependencies.

   ```sh
   git clone https://github.com/LucianoUCV/deep-learning-text-summarization.git
   cd deep-learning-text-summarization
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   export HF_HUB_DISABLE_XET=1
   ```

2. Choose a notebook or the command line. In Colab, run all cells from a fresh runtime. Locally, install JupyterLab with `python -m pip install jupyterlab ipywidgets` and run `python -m jupyter lab summarization.ipynb`. The notebook includes all experiment functions. The default `RETRAIN = False` recomputes scores from the archived predictions, redraws the figures and runs the supplied adapter on a fictional news story. Set it to `True` for the six training runs. Work in a fresh clone to preserve the original results.

3. For the command-line route, download the pinned inputs, reconstruct the samples and check the preprocessing.

   ```sh
   python data.py
   python describe.py
   python -m unittest -v
   ```

   The initial download includes about 1.4 GB of data and weights. Check the ID manifest against the committed version with `git diff -- results/ids.json`. The sample must be identical. Working copies of the inputs and checkpoints stay in `cache/`.

4. To reproduce the archived scores, skip directly to step 5. To train from scratch, run the following first. Each training command uses one epoch. Generation reloads the original backbone for every checkpoint.

   ```sh
   for seed in 42 43 44; do
     python train.py --rank 8 --seed "$seed"
     python train.py --rank 32 --seed "$seed"
   done
   python generate.py
   ```

5. Recompute the per-story scores, paired intervals and figures.

   ```sh
   python evaluate.py
   python figures.py
   ```

   Run `git diff -- results/*.csv` to check for changes. Inspect the [overall means](results/summary.csv), [per-seed results](results/by_seed.csv) and [paired intervals](results/intervals.csv). The reported ROUGE values are macro F1 on a 0–100 scale. The [case review](results/case_review.csv) covers the first ten rank 8 outputs flagged for unmatched numerals at seed 42. The review used AI assistance. It cannot estimate a general hallucination rate. Check those cases again if the generated text changes.

## Inspect a story or write a new summary

After step 3, run `python demo.py` and open [the local viewer](http://127.0.0.1:8765). Stop it with Ctrl+C. It opens at story 113, where a transfer rumour changes into a claim about a player's performance. Switch seeds or models, compare the reference, or restrict the visible source to the model's input. **New article** runs the released rank 8 adapter locally. Verify its claims against the source before reusing them.

## Reading the files

- [Training parameters](train.py) and [decoding settings](generate.py) are shared across ranks. [data.py](data.py) pins the model and dataset commits.
- In `results/`, `base.json` is the frozen model and `early.json` is rank 8 after 64 updates. The final rank 8 and rank 32 files use `tuned` and `wide` respectively. An omitted seed suffix denotes 42. A seed of 0 in a score table denotes a deterministic baseline with no training.
- [scores.csv](results/scores.csv) contains one row per story and configuration. The paired bootstrap averages seeds within each story before drawing 5,000 samples. The early comparison uses seed 42 on both sides. [trimmed.csv](results/trimmed.csv) reports a separate check on incomplete sentence endings.
- [adapter/](adapter/) contains the final rank 8 weights for seed 42. The full pretrained weights and news articles are downloaded from their original sources.
- [coverage.csv](results/coverage.csv) records the mean fraction of reference word pairs in prefixes of different lengths. Only the 384-token input was used for training and generation.

## Sources

The [Hugging Face summarization tutorial](https://huggingface.co/docs/transformers/tasks/summarization) supplied the starting workflow. The implementation uses [BART-base](https://huggingface.co/facebook/bart-base), [LoRA](https://arxiv.org/abs/2106.09685) through [PEFT](https://github.com/huggingface/peft), [CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail), English [Punkt](https://github.com/nltk/nltk_data) and [ROUGE](https://github.com/google-research/google-research/tree/master/rouge).
