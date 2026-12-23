# Does a language model know when it is wrong?

A confidence calibration study of Mistral 7B on 1,534 law exam questions. A confident wrong answer is riskier than an unsure one, so I measured both how often the model is right and how well its confidence matches its answers.

**[Try the demo](https://huggingface.co/spaces/tavishiyadav/llm-confidence-calibration):** pick a question and see how each version answered and how sure it was.

I compared three versions of the same model:

- **Base:** the model as it comes.
- **Retrieval (RAG):** the same model, with five Wikipedia passages added to each question.
- **Fine-tuned:** the same model, trained with LoRA on 170 other law questions.

## Results

| Version | Accuracy | Sure but wrong | Calibration error (ECE) | AUROC |
| --- | --- | --- | --- | --- |
| Base | 38.7% | 53.8% | 0.580 | 0.560 |
| Retrieval | 39.8% | 51.2% | 0.561 | 0.604 |
| **Fine-tuned, average of 3 trainings** | **42.8%** | **12.2%** | **0.297** | **0.600** |

*Sure but wrong* is the share of all questions that the model got wrong with a confidence of 90% or more. *Calibration error* is the average gap between confidence and accuracy, so lower is better. *AUROC* shows how well confidence separates right answers from wrong ones: 0.5 is guessing and 1.0 is perfect.

![Two bar charts. Confident wrong answers fall from 53.8% for the base model to 12.2% after fine-tuning. Calibration error falls to 0.04 or less for all three versions after temperature scaling.](figures/results.svg)

## What I found

1. **Fine-tuning cut confident wrong answers from 53.8% to 12.2%, and accuracy rose by about 4 points.** All three trainings agree: accuracy was 42.0% to 44.0%, and confident wrong answers were 11.9% to 12.5%.
2. **Retrieval helped only a little.** It made no clear difference to accuracy, and the model stayed almost as overconfident, though its confidence became slightly better at separating right answers from wrong ones. The passages came from general articles, not from legal sources.
3. **Temperature scaling fixed the average overconfidence without any training.** One number, fitted on 30% of the questions, cut the base model's calibration error from 0.57 to 0.03 on the other 70%.
4. **No version is reliable enough for legal use.** Even the fine-tuned model is wrong more often than right.

## How it works

1. **Same prompt for all.** Every version sees the same question text. Retrieval only adds a background block.
2. **Confidence.** I read the model's scores for A, B, C and D at the point where it writes its answer, and turn them into probabilities. The highest one is the answer and its confidence.
3. **Retrieval.** 23 Wikipedia articles on law are split into 150-word passages. A small embedding model (all-MiniLM-L6-v2) picks the five closest to each question.
4. **Fine-tuning.** LoRA with rank 8 on a 4-bit model: 3.4 million trained parameters, three passes over 170 questions, repeated with three random seeds. None of the training questions appears in the test set.
5. **Uncertainty.** Each comparison with the base model has a 95% interval from 2,000 paired bootstrap samples.

| Change from base, 95% interval | Accuracy (points) | Sure but wrong (points) | AUROC |
| --- | --- | --- | --- |
| Retrieval | -0.9 to +2.9 | -5.0 to -0.2 | +0.014 to +0.075 |
| Fine-tuned, training 1 | +3.0 to +7.6 | -44.5 to -39.4 | +0.006 to +0.078 |
| Fine-tuned, training 2 | +0.8 to +5.5 | -43.9 to -38.8 | -0.001 to +0.070 |
| Fine-tuned, training 3 | +1.2 to +5.9 | -44.3 to -39.2 | +0.010 to +0.080 |

## Limits

- This is one model, one subject and one prompt.
- Part of the improvement is caution. The fine-tuned model is sure less often, so its confident right answers fell too, from 36.1% to 15.0%.
- After temperature scaling, no answer reaches 90% confidence. The model becomes honest about how little it knows, not better at law.
- For 245 of the 1,534 questions, the base model was more likely to start its reply with something other than a letter. The study compares the four letters anyway.

## About this version

This is version 2.0. I came back to the study in December 2026, improved the setup and ran it again. The main finding from the first version held: fine-tuning sharply cuts confident wrong answers. In this version:

- Calibration error counts every answer, including those with a confidence of exactly 1.0.
- Training uses the full question and the same prompt as testing.
- All three versions of the model share one prompt.
- Answers come directly from the model's scores for the four letters, not from the text of its reply.

## Run it

You need a GPU with about 15 GB of memory. A free Kaggle T4 works, and the full run takes about 1 hour 45 minutes.

```bash
cd code
pip install -r requirements.txt
python run_study.py --out trial --limit 50   # quick check
python run_study.py --out results            # all 1,534 questions
python -m pytest                             # tests, no GPU needed
```

| Path | What it holds |
| --- | --- |
| `code/run_study.py` | Runs every stage and saves each one as it finishes |
| `code/model.py` | Loading, scoring and fine-tuning |
| `code/metrics.py` | Calibration measures, temperature scaling and intervals |
| `code/data.py`, `retrieval.py`, `prompts.py`, `config.py` | Questions, passages, prompt and settings |
| `code/tests/` | 17 tests |
| `results/summary.json` | Every number on this page |

## Sources

- Model: [Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2)
- Questions: [MMLU, professional law](https://huggingface.co/datasets/cais/mmlu)
- Methods: [LoRA](https://arxiv.org/abs/2106.09685), [temperature scaling](https://arxiv.org/abs/1706.04599)

## AI acknowledgement

Written by Tavishi Yadav with AI assistance from Claude (Anthropic).
