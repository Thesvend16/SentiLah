# SentiLah

KD04403 Natural Language Processing · Semester 1, 2026/2027

How does showing labelled examples change sentiment classification for Malay-English social media posts? We plan to compare Qwen3-0.6B and Qwen3-1.7B under zero-shot and few-shot prompting, measuring Macro F1, accuracy, latency and peak GPU memory.

## Phase 1 · Verify the dataset

1. Open [Google Colab](https://colab.research.google.com/) and upload `01_SentiLah_Dataset_Audit.ipynb`. The default CPU runtime is sufficient. Colab includes Python, Git and pandas.
2. Run the notebook in order. It reads CSV candidates from [MESocSentiment](https://github.com/afifahms/MESocSentiment) and records the source commit. If needed, choose a file and columns in the configuration cells.
3. Check the counts against the source documentation. Verify label meanings before mapping numeric codes. Retain the generated audit CSV and source revision for reproducibility. The audit leaves the source data unchanged.
4. Keep raw social media text, credentials and personal identifiers out of commits. Review outputs before sharing.

## Planned experiments

| Run | Model | Prompt |
| --- | --- | --- |
| E1 | Qwen3-0.6B | Zero-shot |
| E2 | Qwen3-0.6B | Few-shot |
| E3 | Qwen3-1.7B | Zero-shot |
| E4 | Qwen3-1.7B | Few-shot |

Use disjoint prompt examples, development data and held-out test records. All four runs will use the same test IDs. Model evaluation and the Gradio app are pending.
