# SentiLah

**Malay–English sentiment analysis · KD04403 Natural Language Processing · Group 5 · Semester 1, 2026/2027**

SentiLah classifies Malay–English social media posts as **negative**, **neutral** or **positive**. The Gradio app lets you compare two Qwen3 models on the same post and see how their predictions change when you add six labelled examples.

[Watch the narrated demo on YouTube](https://www.youtube.com/watch?v=3wx2-gseUfQ) · [View the evaluation dashboard](screenshots/06_Evaluation_Dashboard.png) · [Explore the results](results/)

![SentiLah comparing four predictions for the same post](screenshots/05_Model_Comparison.png)

## Did the examples help?

On 2,000 manually labelled test posts, the six examples raised macro F1 by **1.84 percentage points** for Qwen3-4B and lowered it by **1.38 points** for Qwen3-1.7B. Both paired 95% bootstrap intervals include zero, so the effect of these examples remains uncertain.

| Run | Model or baseline | Prompt | Accuracy | Macro F1 | Mean ms/post | Peak GPU GiB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Baseline | Always neutral | — | 69.30% | 27.29% | — | — |
| Baseline | MESocSentiment annotations | — | 66.15% | 41.28% | — | — |
| E1 | Qwen3-1.7B | Zero-shot | 61.95% | 52.81% | 91.1 | 3.24 |
| E2 | Qwen3-1.7B | Six-shot | 67.75% | 51.43% | 114.0 | 3.27 |
| E3 | Qwen3-4B | Zero-shot | 73.55% | 58.78% | 142.3 | 7.59 |
| E4 | Qwen3-4B | Six-shot | **73.65%** | **60.62%** | 263.6 | 7.62 |

**Why macro F1 matters.** The test set contains 388 negative, 1,386 neutral and 226 positive posts. Always predicting neutral achieves 69.30% accuracy while missing every positive and negative post. Macro F1 gives each class equal weight.

**Speed and accuracy.** E4 corrected 114 E3 errors and introduced 112 new ones, a net gain of two correct predictions. Positive-class F1 rose from 36.26% to 42.52%. E3 was faster on the Tesla T4. Times exclude model loading. Memory figures show peak allocated GPU memory.

**Where the models struggled.** Of E4’s 527 errors, 512 (97.15%) involved neutral as the reference or prediction. E4 labelled 136 of 226 positive posts as neutral. All four configurations missed the same 246 posts. A separate review of 30 E4 errors sampled five per error direction. Possible explanations such as sarcasm, mixed sentiment and missing context require human review. This sample cannot establish how common each issue is.

[Final metrics](results/final_evaluation/final_metrics.csv) · [Confusion matrices](results/final_evaluation/final_confusion_matrices.png) · [Pilot results](results/pilot_evaluation/)

## Run the demo in Google Colab

For the quickest route, use **Notebook 02 and Notebook 06** with the saved evaluation results. The interactive app needs an active CUDA runtime and internet access for model downloads. You can watch the video above without a GPU.

1. Open [Notebook 02](https://colab.research.google.com/github/Thesvend16/SentiLah/blob/main/notebooks/02_Data_Preprocessing_EDA%20%281%29.ipynb) in Colab. A CPU runtime is sufficient. Run through Section 2 until the three groups pass the distinct-text check.
2. In that same session, add a code cell after Section 2 and run the following code. It downloads two ZIPs. Allow both downloads and keep them compressed. The separate EDA archive contains charts and tables.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
from google.colab import files

def pack(target, sources):
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for source in sources:
            archive.write(source, arcname=source.name)
    with ZipFile(target) as archive:
        assert archive.testzip() is None

private = root / "SentiLah_Private_Datasets.zip"
pack(private, [root / f"{s}.csv" for s in ("prompt_pool", "development", "test")])
final = root / "SentiLah_04_Final_Results.zip"
with TemporaryDirectory() as tmp:
    project = Path(tmp) / "SentiLah"
    subprocess.run(["git", "clone", "--quiet", "--depth", "1",
                    "https://github.com/Thesvend16/SentiLah.git", str(project)], check=True)
    results = project / "results" / "final_evaluation"
    names = [f"E{i}_{suffix}" for i in range(1, 5) for suffix in
             ("class_report.csv", "matrix.csv", "metrics.json", "predictions.csv")]
    names += ["settings.json", "final_metrics.csv", "final_confusion_matrices.png"]
    pack(final, [results / name for name in names])
files.download(str(private))
files.download(str(final))
```

3. Open [Notebook 06](https://colab.research.google.com/github/Thesvend16/SentiLah/blob/main/notebooks/06_SentiLah_App_v2.ipynb). Select a fresh T4 GPU runtime. Run Sections 1–3, then upload both ZIPs together in Section 4. The app reads only the prompt pool, model settings and aggregate metrics.
4. Run Section 5 to preview the dashboard. Section 6 creates a temporary password-protected Gradio link. Choose a new password of at least 12 characters and sign in as `demo`. Keep the password and link private. Section 7 closes the app.
5. Enter an invented post, choose a configuration and click **Analyse sentiment**. Select **Compare all four configurations** to see E1–E4 together. The first request can take several minutes. Live inputs leave the saved dashboard unchanged.

| Example input | Observed E4 output |
| --- | --- |
| Service kat sini memang best, staff pun friendly! | [Positive](screenshots/02_Positive_Prediction.png) |
| Dah tunggu sejam, still tak sampai. Kecewa betul. | [Negative](screenshots/03_Negative_Prediction.png) |
| Meeting esok starts at 10 pagi. | [Neutral](screenshots/04_Neutral_Prediction.png) |

[Application interface](screenshots/01_Application_Interface.png) · [Empty input warning](screenshots/07_Empty_Input_Validation.png) · [500-character limit](screenshots/08_Length_Validation.png)

## Run the Python app locally

Use Python 3.13, Git and a CUDA-capable NVIDIA GPU. Prepare the same two ZIPs as above and keep them outside the repository. The Windows PowerShell example assumes both archives are in Downloads.

```powershell
git clone https://github.com/Thesvend16/SentiLah.git
Set-Location SentiLah
py -3.13 -m venv .venv
```

Install a compatible CUDA build of PyTorch in the virtual environment using the [PyTorch installation selector](https://pytorch.org/get-started/locally/). Use `.\.venv\Scripts\python.exe -m pip` for installation. Then run the following commands from the repository root.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU required'"
.\.venv\Scripts\python.exe "app/app (1).py" "$HOME\Downloads\SentiLah_Private_Datasets.zip" "$HOME\Downloads\SentiLah_04_Final_Results.zip"
```

Open the local address printed in the terminal. Press Ctrl+C to stop. The reported experiments ran in Colab. The local setup has not been independently benchmarked.

## Reproduce the experiments

The [MESocSentiment dataset](https://github.com/afifahms/MESocSentiment/tree/14cb8d9c5cbfbe6ff2b5041722bb4baaea10c4c1) provides the corpus (19,714 rows), training file (10,863 rows) and test file (2,000 rows). We used the manual test annotations as references and the supplied MESocSentiment annotations as a baseline.

| Notebook | Purpose and inputs |
| --- | --- |
| [01 · Dataset audit](notebooks/01_SentiLah_Dataset_Audit.ipynb) | Check label distributions, duplicates, overlap, annotation agreement and baselines. |
| [02 · Preprocessing and EDA](notebooks/02_Data_Preprocessing_EDA%20%281%29.ipynb) | Retrieve the pinned source, reconstruct splits and export figures. Use the private ZIP step above for later notebooks. |
| [03 · Pilot](notebooks/03_SentiLah_Qwen_Pilot%20%281%29.ipynb) | Use the private ZIP on a GPU. Run all four configurations on 90 development posts. Save the full pilot ZIP. |
| [04 · Final evaluation](notebooks/04_Final_Model_Evaluation%20%281%29.ipynb) | Upload the private ZIP and `SentiLah_03_Pilot_Results.zip` together. Run E1–E4 on a GPU and export the full final ZIP. |
| [05 · Comparative error analysis](notebooks/05_Comparative_Error_Analysis%20%281%29.ipynb) | On CPU, load the final ZIP to verify predictions, calculate paired intervals and plot results. The optional private review also needs the private ZIP. |
| [06 · Interactive application](notebooks/06_SentiLah_App_v2.ipynb) | Use the two ZIPs described above to run the Gradio interface. |

**Split construction.** We normalised Unicode, case and whitespace for exact matching. Removing 957 repeated training rows left 9,906 unique texts. Of these, 4,957 matched corpus texts with consistent labels. Deterministic ordering with seed 42 produced a balanced 30-post prompt pool and a separate balanced 90-post development set. Neither group shared normalised exact texts with the test set. This check does not rule out paraphrases or near duplicates.

**Inference.** [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) ran sequentially with FP16, batch size one, greedy decoding, thinking disabled and a maximum of eight new tokens. The six-shot prompts used two demonstrations per class in the fixed order `R04048, R02848, R04613, R05422, R04343, R05718`. No weights were fine-tuned. All 8,000 final predictions returned valid labels.

**Uncertainty.** Notebook 05 resampled matched test posts 2,000 times with seed 42. The exploratory 95% intervals for six-shot minus zero-shot macro F1 were −3.96 to +1.18 points for 1.7B and −0.56 to +4.43 points for 4B. They capture test-sample variation for the fixed prompts. They do not measure variation across different demonstration sets.

**Privacy.** Keep raw posts, private archives, individual error-review text, credentials and temporary Gradio links out of public commits. Follow the source dataset’s terms. Use invented examples without personal details in the live app.
