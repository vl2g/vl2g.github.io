<div align="center">

# HExAD: Hindi Handwritten Exam Answersheet Dataset

**A real-world Hindi question-cum-answer sheet benchmark for handwritten text recognition**

**📄 Paper companion** · **📊 Research benchmark** · **💻 Open-source code**

Indian Institute of Technology Jodhpur

This repository accompanies our HExAD paper. The paper link and final citation will be added when publicly available. Dataset access will be provided by request; a Google Form link will be added here when ready.

</div>

---

## Contents

- 🔍 [Overview](#overview)
- 📊 [Dataset at a glance](#dataset-at-a-glance)
- 🖼️ [Example answer sheets](#example-answer-sheets)
- 📈 [Dataset statistics](#dataset-statistics)
- ✍️ [Handwriting and layout challenges](#handwriting-and-layout-challenges)
- 🎯 [Task and evaluation](#task-and-evaluation)
- 🏅 [Benchmark results](#benchmark-results)
- 🔎 [Qualitative transcription errors](#qualitative-transcription-errors)
- 💻 [Code](#code)
- 📦 [Model weights](#model-weights)
- 🗓️ [Timeline](#timeline)
- 📄 [Citation](#citation)
- 🙏 [Acknowledgment](#acknowledgment)
- 👥 [Authors](#authors)
- ✉️ [Contact](#contact)

## Overview

HExAD (*Hindi Handwritten Exam Answersheet Dataset*) is a dataset of scanned Hindi examination answer sheets collected from students in rural schools in Chhattisgarh. Each sheet preserves the question-cum-answer format: printed Hindi questions appear alongside students' handwritten responses, which range from single words and numbers to longer text and mathematical expressions.

HExAD supports **answer-sheet transcription**: given both sides of a sheet, a model transcribes the printed questions and handwritten responses. This setting captures document layout and reading-order challenges that isolated-word datasets do not represent.

## Dataset at a glance

| Attribute | Value |
| :--- | ---: |
| Questionnaire sets | 4 |
| Questions per set | 10–12 |
| Completed answer sheets | 2,706 |
| Page-level images | 5,412 (Side A and Side B) |
| Distinct writer names | 2,556 |
| Manually transcribed handwritten words | 165,318 |

### Data splits

| Split | Answer sheets | Images |
| :--- | ---: | ---: |
| Train | 1,894 | 3,788 |
| Validation | 542 | 1,084 |
| Test | 270 | 540 |
| **Total** | **2,706** | **5,412** |

The split is approximately 70:20:10 and stratified by questionnaire set; both sides of a sheet remain in the same partition. The partitions are **not guaranteed to be writer-disjoint**. Some normalized participant names appear in more than one split, and participant identities have not been independently verified.

The full dataset and annotations are not included in this repository.

## Example answer sheets

The images below show representative Side A/Side B scans. Personal information on Side A is cropped to protect participant privacy.

<table>
  <tr>
    <td align="center"><img src="assets/dataset_samples/M983_sideA_sideB.png" width="100%" alt="HExAD answer-sheet sample 1, both sides"></td>
    <td align="center"><img src="assets/dataset_samples/M987_sideA_sideB.png" width="100%" alt="HExAD answer-sheet sample 2, both sides"></td>
  </tr>
  <tr>
    <td align="center" valign="bottom"><b>Sample-1</b></td>
    <td align="center" valign="bottom"><b>Sample-2</b></td>
  </tr>
</table>

## Dataset statistics

Age and class distributions include records with missing participant information. The text plots describe both total words per answer sheet and the lengths of individual handwritten responses.

<table>
  <tr>
    <td align="center"><b>Age distribution</b><br><img src="assets/dataset_statistics/Age.png" width="100%" alt="Age distribution of answer-sheet participants"></td>
    <td align="center"><b>Class distribution</b><br><img src="assets/dataset_statistics/Class.png" width="100%" alt="School-class distribution of answer-sheet participants"></td>
  </tr>
  <tr>
    <td align="center"><b>Words per answer sheet</b><br><img src="assets/dataset_statistics/a1_dist_of_num_words_per_answer_sheet.png" width="100%" alt="Word-count distribution per answer sheet"></td>
    <td align="center"><b>Handwritten response lengths</b><br><img src="assets/dataset_statistics/answer_response_length_histogram.png" width="100%" alt="Distribution of handwritten response lengths"></td>
  </tr>
</table>

## Handwriting and layout challenges

The answer sheets include vertical separation and mixed writing directions, cancellations and strikethroughs, and handwritten calculations.

<table>
  <tr>
    <td align="center"><b>Vertical answer separation</b><br><img src="assets/challenges/Vertical_Seg.png" width="100%" alt="Answers separated vertically"></td>
    <td align="center"><b>Mixed writing directions</b><br><img src="assets/challenges/both_vertical_and_horizontal_answers.png" width="100%" alt="Vertical and horizontal handwritten answers"></td>
    <td align="center"><b>Crossed-out words</b><br><img src="assets/challenges/Strikethrough.png" width="100%" alt="Handwritten words crossed out"></td>
  </tr>
  <tr>
    <td align="center"><b>Multiple cancellations</b><br><img src="assets/challenges/Strikethrough_2.png" width="100%" alt="Multiple words cancelled"></td>
    <td align="center"><b>Entire answer crossed out</b><br><img src="assets/challenges/striked_out_answer.png" width="100%" alt="Entire handwritten answer crossed out"></td>
    <td align="center"><b>Handwritten calculations</b><br><img src="assets/challenges/Maths.png" width="100%" alt="Handwritten mathematical calculations"></td>
  </tr>
</table>

## Task and evaluation

For each answer sheet, the input is its two page images (Side A and Side B). The goal is to transcribe **both the printed questions and handwritten student responses**, preserving their content rather than correcting student answers. Recognition is measured with Character Recognition Rate (CRR) and Word Recognition Rate (WRR), reported at both macro (per-sheet average) and corpus levels.

## Benchmark results

Results on the 270-sheet test split; all scores are percentages, and higher is better.

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Macro CRR (%)</th>
      <th>Macro WRR (%)</th>
      <th>Corpus CRR (%)</th>
      <th>Corpus WRR (%)</th>
    </tr>
  </thead>
  <tbody>
    <tr><th colspan="5" align="center">Zero-shot — commercial</th></tr>
    <tr>
      <td>Gemini-4 Argon</td>
      <td><b>95.38</b></td>
      <td><b>83.92</b></td>
      <td><b>95.50</b></td>
      <td><b>84.65</b></td>
    </tr>
    <tr><th colspan="5" align="center">Zero-shot — open-source</th></tr>
    <tr>
      <td>Qwen3-VL-8B-Instruct</td>
      <td><b>87.21</b></td>
      <td><b>75.94</b></td>
      <td><b>87.31</b></td>
      <td><b>76.14</b></td>
    </tr>
    <tr><th colspan="5" align="center">Fine-tuned</th></tr>
    <tr>
      <td>Qwen3-VL-8B-Instruct</td>
      <td><b>92.32</b></td>
      <td><b>86.32</b></td>
      <td><b>92.30</b></td>
      <td><b>86.19</b></td>
    </tr>
  </tbody>
</table>

<small><em>Only the best-performing model in each category is shown; see the paper for the complete results across all 16 zero-shot variants and the fine-tuned model. Fine-tuning raises Qwen3-VL-8B-Instruct's corpus WRR by <b>10.05 percentage points</b>, from 76.14% to 86.19%.</em></small>

## Qualitative transcription errors

One example from Qwen3-VL-8B-Instruct is shown for each of the four error categories discussed in the paper.

<table>
  <tr>
    <td align="center" width="50%"><img src="assets/error_analysis/error_type1_a.png" width="100%" height="150" style="object-fit:contain" alt="Hallucinated answer example from Qwen3-VL-8B-Instruct"><br><b>Hallucinated answer</b></td>
    <td align="center" width="50%"><img src="assets/error_analysis/error_type3_a.png" width="100%" height="150" style="object-fit:contain" alt="Context-driven substitution example from Qwen3-VL-8B-Instruct"><br><b>Context-driven substitution</b></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="assets/error_analysis/error_type2_a.png" width="100%" height="150" style="object-fit:contain" alt="Mathematical substitution example from Qwen3-VL-8B-Instruct"><br><b>Mathematical substitution</b></td>
    <td align="center" width="50%"><img src="assets/error_analysis/error_type4_a.png" width="100%" height="150" style="object-fit:contain" alt="Transcription error example from Qwen3-VL-8B-Instruct"><br><b>Transcription error</b></td>
  </tr>
</table>

## Code

The OCR baselines and evaluation pipeline are organized as a Python project:

- `src/hexad_ocr/` — inference, preprocessing, training, and evaluation package.
- `configs/` and `prompts/` — experiment settings and the shared transcription prompt.
- `scripts/` — supplementary evaluation tools.
- `tests/` — automated tests.

On a Linux host with four supported CUDA GPUs, install the pinned dependencies and the local package:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Set the local dataset paths in [`configs/config.yaml`](configs/config.yaml), then inspect the available commands:

```bash
hexad-ocr --help
python -m pytest -q
```

The default experiment configuration expects four CUDA GPUs. Test-split operations have explicit safeguards and require `--final`. Generated outputs, model weights, and local dataset files are excluded from Git. The code in this repository is licensed under the [MIT License](LICENSE); that license does not apply to the dataset or participant images.

## Model weights

> 🚧 **Status:** Public model weights are planned but are not available yet.

To keep large binary files out of Git, the recommended release path is a versioned model repository on [Hugging Face Hub](https://huggingface.co/), linked here when the first checkpoint is ready. Each release should include a model card, the base-model revision, training configuration, evaluation summary, file checksums, and explicit license and usage terms.

Before publishing weights, we will verify participant-consent and privacy requirements, assess memorization risks, and check the base model's redistribution terms. The code's MIT license does not automatically apply to model weights.

## Timeline

| Status | Update |
| :--- | :--- |
| 🟢 Current release | The accompanying repository provides the HExAD overview, benchmark summary, OCR baselines, and evaluation code. |

## Citation

The final citation and a link to the paper will be added here when they are available.

## Acknowledgment

We thank the students who participated in the data collection process and contributed their time and effort to creating HExAD.

## Authors

<table>
  <tr>
    <td align="center" width="33%">
      <img src="assets/authors/gyan-prabhat.jpg" width="130" alt="Gyan Prabhat">
      <br><strong>Gyan Prabhat</strong>
      <br><a href="mailto:prabhat.1@iitj.ac.in">prabhat.1@iitj.ac.in</a>
    </td>
    <td align="center" width="33%">
      <img src="assets/authors/gautam-k-kushwaha.webp" width="130" alt="Gautam K. Kushwaha">
      <br><strong>Gautam K. Kushwaha</strong>
      <br><a href="mailto:m25csa037@iitj.ac.in">m25csa037@iitj.ac.in</a>
    </td>
    <td align="center" width="33%">
      <img src="assets/authors/anand-mishra.png" width="130" alt="Anand Mishra">
      <br><strong>Anand Mishra</strong>
      <br><a href="mailto:mishra@iitj.ac.in">mishra@iitj.ac.in</a>
    </td>
  </tr>
</table>

## Contact

For project or dataset-access queries, contact **Gyan Prabhat** at [prabhat.1@iitj.ac.in](mailto:prabhat.1@iitj.ac.in).
