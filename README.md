# News summarization with BART and T5

Gligorascu Florin-Lucian

[Notebook](summarization.ipynb) · [Test scores](results/study/test/means.csv) · [Paired comparisons](results/study/test/intervals.csv) · [Factual review](results/study/review.csv)

How much does fine-tuning improve a news summary when two Transformers get exactly **1,179,648 trainable weights each**? I trained LoRA adapters for BART-base and T5-base on the same 20,000 CNN/DailyMail articles. I measured the change from each starting checkpoint, then compared the two adapted models on the same stories.

## Results

Mean ROUGE F1 on 2,000 held-out articles, on a scale from 0 to 100. Lead-3 copies the first three sentences of each article. BART-large-CNN is an external checkpoint already fine-tuned on this task.

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum | Mean words |
|:--|--:|--:|--:|--:|--:|
| Lead-3 | 40.12 | 17.61 | 25.01 | 36.42 | 76.3 |
| BART-base | 38.99 | 17.74 | 24.40 | 35.92 | 101.1 |
| BART + LoRA | 40.27 | 17.89 | 27.01 | 37.39 | 64.1 |
| T5-base | 40.36 | 18.19 | 28.00 | 37.38 | 53.7 |
| **T5 + LoRA** | **42.86** | **20.05** | **29.74** | **39.83** | **58.1** |
| BART-large-CNN | 43.38 | 20.83 | 30.10 | 40.30 | 64.5 |

T5 gained 2.46 ROUGE-Lsum points over its starting checkpoint and finished 2.44 points ahead of adapted BART. The 95% paired bootstrap interval for the latter difference was 1.98 to 2.93 points. T5 already led by 1.45 points before training. An [exploratory comparison of the gains](results/study/test/gains.csv) attributes the remaining 0.99 points to the difference in improvement (95% interval 0.42 to 1.55). The intervals describe variation across stories for one training seed. T5's [original training mixture](https://github.com/google-research/text-to-text-transfer-transformer/blob/main/t5/data/mixtures.py) already included CNN/DailyMail, so the comparison cannot isolate architecture alone.

![Differences in ROUGE-Lsum and FactKB with paired 95% intervals](results/study/figures/comparisons.png)

### What the scores miss

In story 068, T5 reports a 2–1 win and then names the scorer of the game's *only* goal. It earned 48.44 ROUGE-Lsum and 0.9994 from FactKB. In story 070, all three reviewed systems describe past convictions and leave out the parole decision that prompted the story.

For 100 randomly drawn test articles, I shuffled the three summaries per story and hid the model names. A language model assigned provisional labels using text matching, source passages and targeted searches. I checked examples against the source articles. Each output received one primary factual judgment and a separate assessment of whether it stated the main point.

| System | No error found | Apparent error | Unclear | Main point omitted |
|:--|--:|--:|--:|--:|
| BART + LoRA | 70 | 30 | 0 | 16 |
| T5 + LoRA | 86 | 13 | 1 | 13 |
| BART-large-CNN | 96 | 2 | 2 | 12 |

The last column overlaps the others. Eleven T5 summaries omitted the main point despite having no identified factual error. Across systems, 42 of the 45 apparent errors received FactKB scores of at least 0.99. The [counts](results/study/review-counts.csv) describe one exploratory set of labels. No independent second set of ratings was collected.

## Reproduction

### 1. Set up Python 3.12

Run the following in a terminal on macOS or Linux. For an extracted archive, start in its root directory and skip the first two commands.

```sh
git clone https://github.com/LucianoUCV/deep-learning-text-summarization.git
cd deep-learning-text-summarization
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export HF_HUB_DISABLE_XET=1
```

### 2. Run the notebook

```sh
python -m pip install jupyterlab ipywidgets
python -m jupyter lab summarization.ipynb
```

Choose **Run All Cells** with both switches set to `False`. The notebook downloads the validation and test partitions, English Punkt data and the two base checkpoints. Allow about 2 GB for these initial downloads. It checks ordered article IDs, recomputes ROUGE from archived summaries, uses saved FactKB scores, rebuilds tables and figures, and runs an example with the selected model. The notebook includes the source for training and evaluation. [Open in Colab](https://colab.research.google.com/github/LucianoUCV/deep-learning-text-summarization/blob/main/summarization.ipynb) requires public repository access.

- Set `RESCORE_FACTS = True` to run FactKB again on the saved summaries.
- Set `RETRAIN = True` to fit both adapters, generate all summaries and evaluate them in a new `cache/retraining` directory. Start with a fresh kernel. The review labels apply only to the archived outputs.

### 3. Command-line alternatives

To reproduce the archived scores without Jupyter, run the following from the project root.

```sh
python -c 'from src.data import prepare_data; prepare_data(("validation", "test"))'
python -m src.experiment
python -m src.context
python -m src.figures
python -m src.review
python -m src.review --cases 68 70
python -m unittest -q
```

For a complete training run, choose a destination that does not yet exist.

```sh
python -m src.reproduce cache/retraining
```

A sample of 20,000 training articles gave each model 2,500 updates within the available training time. The original runs used an Apple M4 with 24 GB of unified memory and PyTorch MPS. Training with validation took about 44 minutes for BART and 80 minutes for T5. Allow several hours for the entire experiment including generation. The code selects CUDA, MPS or CPU in that order. Retraining can give different results across devices.

## Local summarizer

After step 1, run `python -m app` and open [127.0.0.1:8765](http://127.0.0.1:8765). The first launch downloads T5-base if needed. The app loads the [selected adapter](model/), runs locally and flags truncated articles and unmatched numerals. Check claims against the source even when no warning appears. The Redwick example is fictional. Stop the server with Ctrl+C.

## Experimental design

- [Data](src/data.py) uses the official [CNN/DailyMail](https://www.tensorflow.org/datasets/catalog/cnn_dailymail) splits from the [3.0.0 release](https://huggingface.co/datasets/abisee/cnn_dailymail). Seed 2026 fixes the samples of 20,000 training, 1,000 validation and 2,000 test articles. Earlier evaluation IDs are excluded. [Manifests and logs](results/study/) record the order and losses.
- [Training](src/train.py) adapts query and value projections in decoder self-attention and cross-attention. BART has six decoder layers at rank 32 and T5 has twelve at rank 16. Both runs use batch size 8, 2,500 updates, 512 source tokens and 128 target tokens. The lowest validation loss selected updates 1,500 and 2,000 respectively.
- [Decoding](src/generate.py) uses four beams for all generative test systems. On the [same 128 validation articles](results/study/decoding.csv), switching from greedy to four beams improved BART by 2.92 ROUGE-Lsum points and T5 by 1.36.
- [Selection](model/selection.json) compares only the two local adapters on [validation](results/study/validation/means.csv). T5 led 40.83 to 37.82. The gap exceeded the 0.5-point tolerance for a FactKB tie-break.
- [Evaluation](src/metrics.py) uses stemmed ROUGE, 5,000 paired bootstrap draws and a numeral check. The [context analysis](results/study/test/context.csv) separates stories by truncation. [Review](src/review.py) reconstructs the randomized letters and joins labels to the archived per-story scores.

## Sources

The [Hugging Face summarization tutorial](https://huggingface.co/docs/transformers/tasks/summarization) supplied the starting workflow. The comparison uses [BART](https://aclanthology.org/2020.acl-main.703/), [T5](https://jmlr.org/papers/v21/20-074.html), [LoRA](https://arxiv.org/abs/2106.09685), [ROUGE](https://aclanthology.org/W04-1013/) and [FactKB](https://aclanthology.org/2023.emnlp-main.59/). The review categories draw on [FRANK](https://aclanthology.org/2021.naacl-main.383/).
