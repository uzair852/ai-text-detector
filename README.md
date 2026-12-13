\# Can Small Models Spot AI Content?



Training and stress-testing two lightweight detectors of AI-generated text: a \*\*TF-IDF + logistic regression\*\* baseline and a fine-tuned \*\*DistilBERT\*\*. The project goes beyond a single accuracy number and asks \*\*which kinds of text fool them\*\*: short texts, paraphrased AI text, an AI model never seen in training, and unfamiliar writing domains.



\## Key findings



\- \*\*DistilBERT is far stronger than TF-IDF\*\* on familiar data: AUROC \*\*0.955 vs 0.790\*\*, accuracy \*\*84% vs 71%\*\*.

\- \*\*Both detectors wrongly flag about 28% of human texts as AI\*\*, even in-distribution. DistilBERT's advantage comes from catching more AI text (recall 96% vs 71%), not from fewer false alarms.

\- \*\*On unseen domains, DistilBERT's false alarms nearly double (27% → 52%).\*\* It flags \*\*96% of human dialogues\*\* and \*\*70% of human news articles\*\* as AI. Its ranking ability holds up better (AUROC 0.844), so the cause is mostly that unfamiliar writing gets pushed towards "AI", which a fixed 0.5 threshold can't absorb.

\- \*\*An unseen model (GPT-4) is still caught 97% of the time\*\* by DistilBERT, but at the cost of those false alarms.

\- \*\*LLM paraphrasing barely helps AI text evade detection\*\* (DistilBERT AUROC 0.844 → 0.817). In some domains, paraphrasing with GPT-3.5 made AI text \*easier\* to catch for TF-IDF.

\- \*\*Short texts are the weak spot for TF-IDF:\*\* under 50 words it is close to chance (AUROC 0.54–0.61). DistilBERT stays usable (AUROC \~0.88).

\- \*\*The TF-IDF model partly learns where a text came from, not who wrote it.\*\* Its strongest "human" features include dataset artefacts such as `url0`, `cmv`, `edit`, `citation needed` and `substeps`.



\## Results



Positive class = \*\*AI-generated\*\*. FPR = share of human texts wrongly flagged as AI.



| Evaluation set | Model | Accuracy | Precision | Recall | F1 | FPR | AUROC |

|---|---|---|---|---|---|---|---|

| In-distribution test (56,819 texts) | TF-IDF + LR | 0.712 | 0.709 | 0.708 | 0.709 | 0.284 | 0.790 |

| | DistilBERT | \*\*0.841\*\* | \*\*0.773\*\* | \*\*0.960\*\* | \*\*0.857\*\* | \*\*0.275\*\* | \*\*0.955\*\* |

| Unseen model: human vs GPT-4 | TF-IDF + LR | 0.675 | \*\*0.681\*\* | 0.689 | 0.685 | \*\*0.339\*\* | 0.747 |

| | DistilBERT | \*\*0.729\*\* | 0.661 | \*\*0.968\*\* | \*\*0.785\*\* | 0.521 | \*\*0.844\*\* |

| Paraphrase attack: human vs paraphrased GPT-4 | TF-IDF + LR | 0.670 | \*\*0.678\*\* | 0.679 | 0.678 | \*\*0.339\*\* | 0.731 |

| | DistilBERT | \*\*0.722\*\* | 0.658 | \*\*0.954\*\* | \*\*0.779\*\* | 0.521 | \*\*0.817\*\* |

| Human text paraphrased by an AI | TF-IDF + LR | 0.612 | \*\*0.637\*\* | 0.565 | 0.599 | \*\*0.339\*\* | 0.650 |

| | DistilBERT | \*\*0.643\*\* | 0.617 | \*\*0.800\*\* | \*\*0.697\*\* | 0.521 | \*\*0.675\*\* |



All three OOD sets use the same 762 original human texts as negatives, which is why the FPR is identical across them. Full metrics: \[`results/metrics.csv`](results/metrics.csv).



!\[Overall results](results/figures/fig1\_overall.png)



\## Error analysis: what fools the detectors?



\### 1. Short texts



!\[Performance by text length](results/figures/fig2\_length.png)



\- TF-IDF is close to chance below 50 words, and wrongly flags about half of short human texts as AI.

\- DistilBERT holds an AUROC of about 0.88 on short texts, but still misses a quarter of AI texts under 25 words.

\- Above 200 words, TF-IDF catches up on balanced accuracy (0.85 vs 0.86). DistilBERT only reads the first 256 tokens (about 190 words), so extra length gives it no new information.



\### 2. Unfamiliar domains



!\[False positives by unseen domain](results/figures/fig4\_ood\_false\_positives.png)



On IMDb reviews and PubMed answers, false alarms stay at in-distribution levels. The jump comes from \*\*dialogues\*\* (a transcript format never seen in training) and \*\*news\*\*. The same pattern shows up in-distribution, where DistilBERT flags 48% of human BBC news summaries (XSum) as AI, its worst domain. Clean, edited prose appears to look "AI-like" to these models.



\### 3. Different AI generators



!\[Detection rate by generator](results/figures/fig3\_generator.png)



\- \*\*Flan-T5 is the hardest family for both models.\*\* Its texts are short (median \~40 words vs 115 for human text). That explains TF-IDF's misses, but not DistilBERT's: it catches T0's equally short texts 96% of the time and Flan-T5's only 88–90%.

\- \*\*Model size barely matters.\*\* OPT-125M and OPT-30B are detected at almost the same rate.

\- \*\*Newer is not harder.\*\* GPT-3.5-turbo is among the easiest generators to catch (98%).



\### 4. Paraphrasing and continuation



\- \*\*Paraphrased GPT-4 text\*\* (rewritten by GPT-3.5) is caught almost as often as the original. An LLM rewording LLM text still reads like LLM text.

\- \*\*Human text paraphrased by an AI\*\* is the hardest case for both models (AUROC 0.65–0.68). The ideas and structure are human; only the wording is machine-made. MAGE labels these as AI, but whether they \*should\* count as AI is debatable.

\- \*\*Continuation-style AI text\*\*, which starts with a real human opening and then continues, is the hardest generation method for TF-IDF (68% caught vs 89% for topical prompts). DistilBERT is unaffected (96%).



The 10 most confident mistakes per model and error type are in \[`results/error\_examples.csv`](results/error\_examples.csv). All breakdowns are in `results/error\_\*.csv`.



\## Dataset



\[\*\*MAGE\*\*](https://huggingface.co/datasets/yaful/MAGE) (Li et al., 2023; Apache-2.0): about 447k human and machine-generated texts from 10 domains (Reddit CMV, ELI5, Yelp, SQuAD, XSum, WritingPrompts, ROCStories, HellaSwag, SciGen, TLDR) and 27 LLMs (OpenAI GPT-3.5/davinci, LLaMA, OPT, Flan-T5, T0, BLOOM, GLM-130B, GPT-J, GPT-NeoX).



| Split | Texts | Notes |

|---|---|---|

| Train | 40,000 | Balanced 20k human / 20k AI sample from MAGE train (which is 71% AI) |

| Validation | 5,000 | Balanced sample, used for model selection |

| Test | 56,819 | Full MAGE in-distribution test set |

| OOD | 3,162 | 4 unseen domains (CNN, DialogSum, IMDb, PubMed), AI text by GPT-4 (unseen model), plus paraphrased versions |



Note that MAGE's own `label` column uses \*\*1 = human, 0 = AI\*\*. This project adds an `is\_ai` column with the conventional orientation. Duplicate texts and any train/test overlap were removed.



\## Models



| | TF-IDF + Logistic Regression | DistilBERT |

|---|---|---|

| Input | Word 1–2 grams, 200k features, sublinear TF | `distilbert-base-uncased`, first 256 tokens |

| Training | `C` tuned on validation (best `C = 8`, plateau up to 128) | 2 epochs, lr 3e-5, batch 32, fp16; best epoch by validation F1 |

| Hardware | Laptop CPU, \~1 min | Google Colab T4 GPU, \~11 min |



\## Limitations



\- \*\*The unseen-model set changes two things at once.\*\* GPT-4 and the four domains are both new, so the drop can't be attributed to either alone.

\- \*\*Paraphrasing was done by an LLM (GPT-3.5).\*\* Human paraphrasing, or dedicated paraphrasing tools, may be far more effective at evading detection.

\- \*\*DistilBERT truncates at 256 tokens\*\*, so it never sees the rest of long texts.

\- \*\*A fixed 0.5 threshold\*\* is used throughout. Calibrating a threshold for a target false positive rate would change the precision/recall trade-off, but it would need labelled data from the target domain.

\- \*\*The generators date from 2022–2023.\*\* Detection of current frontier models is not tested here.

\- \*\*Single run, single seed (42).\*\* No confidence intervals.



\## Reproduce



```bash

conda create -n aidetect python=3.11 -y

conda activate aidetect

pip install -r requirements.txt



python src/download\_data.py      # \~550 MB from Hugging Face into data/

python src/prepare\_data.py       # balanced samples + OOD set into data/processed/

python src/train\_tfidf.py        # model 1 + predictions

\# Model 2: upload data/processed/\*.csv to Google Drive, run notebooks/train\_distilbert.ipynb

\#          on a T4 GPU (see requirements-colab.txt), copy distilbert\_\*.csv into results/predictions/

python src/evaluate.py           # results/metrics.csv

python src/error\_analysis.py     # results/error\_\*.csv

python src/make\_charts.py        # results/figures/

```



Prediction files for both models are included in `results/predictions/`, so the evaluation, error analysis and charts can be rerun without retraining.



\## Project structure



```

├── notebooks/

│   └── train\_distilbert.ipynb    # DistilBERT fine-tuning (Colab)

├── src/

│   ├── download\_data.py          # fetch MAGE from Hugging Face

│   ├── explore\_data.py           # dataset overview

│   ├── prepare\_data.py           # cleaning, label flip, balanced sampling, OOD set

│   ├── train\_tfidf.py            # TF-IDF + logistic regression

│   ├── evaluate.py               # shared metrics for all models

│   ├── error\_analysis.py         # breakdowns by length, generator, method, domain

│   └── make\_charts.py            # README figures

├── results/

│   ├── predictions/              # per-model predictions (valid / test / ood)

│   ├── figures/                  # charts

│   ├── metrics.csv

│   ├── error\_\*.csv

│   └── tfidf\_top\_features.csv

├── requirements.txt              # local pipeline

└── requirements-colab.txt        # DistilBERT training

```



\## Reference



Yafu Li, Qintong Li, Leyang Cui, Wei Bi, Zhilin Wang, Longyue Wang, Linyi Yang, Shuming Shi, Yue Zhang. \*MAGE: Machine-generated Text Detection in the Wild.\* arXiv:2305.13242, 2023.

