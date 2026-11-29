<div align="center">

<img src="docs/figures/banner.svg" alt="Extracting Data From Historical Newspaper Scans" width="100%">

<br>

**Two research layout detectors, fused, inspected and put to work on a 1946 Bengali newspaper:<br>detect every region, read it with Gemini OCR, translate it into English, export it.**

<br>

[![Presentation](https://img.shields.io/badge/%F0%9F%8E%9E%EF%B8%8F_Presentation-live_slides-1d3557?style=for-the-badge)](https://rajdipdhar2007.github.io/IndicDLP-Live-Layout-Studio/)
[![Report](https://img.shields.io/badge/%F0%9F%93%84_Report-PDF,_25_pages-a8323f?style=for-the-badge)](https://rajdipdhar2007.github.io/IndicDLP-Live-Layout-Studio/report.pdf)
[![Technical report](https://img.shields.io/badge/%F0%9F%93%9A_Technical_report-Markdown-23785e?style=for-the-badge)](docs/TECHNICAL_REPORT.md)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Ultralytics](https://img.shields.io/badge/YOLOv10x-Ultralytics-111F68)
![DocLayout-YOLO](https://img.shields.io/badge/DocLayout--YOLO-detector-ffb703)
![Gemini](https://img.shields.io/badge/Gemini-OCR%20%2B%20translation-8E75B2?logo=googlegemini&logoColor=white)
![Dataset](https://img.shields.io/badge/IndicDLP-119%2C806_pages-4cc9f0)

**[Presentation](https://rajdipdhar2007.github.io/IndicDLP-Live-Layout-Studio/)** &nbsp;·&nbsp; **[Report (PDF)](https://rajdipdhar2007.github.io/IndicDLP-Live-Layout-Studio/report.pdf)** &nbsp;·&nbsp; **[Quick start](#-quick-start)** &nbsp;·&nbsp; **[Results](#-results)** &nbsp;·&nbsp; **[Repository map](#-repository-map)**

<sub>ISI IDEAS · TIH · Autumn Internship 2026 &nbsp;|&nbsp; Rajdip Dhar, Heritage Institute of Technology &nbsp;|&nbsp; Mentor: Dr. Sujoy Kumar Biswas</sub>

</div>

---

## 📑 Contents

1. [At a glance](#-at-a-glance)
2. [The problem](#-the-problem)
3. [What the application does](#-what-the-application-does)
4. [How it works](#-how-it-works)
5. [Quick start](#-quick-start)
6. [Results](#-results)
7. [Fine-tuning experiment](#-fine-tuning-experiment)
8. [Text reference](#-text-reference-for-batch-06)
9. [Scope and boundaries](#-scope-and-boundaries)
10. [Future work](#-future-work)
11. [Repository map](#-repository-map)
12. [Team and acknowledgements](#-team-and-acknowledgements)
13. [References and citation](#-references-and-citation)


---

## 🎯 At a glance

<div align="center">

| 🗞️ **100** | 🔲 **10,193** | ⚡ **0.37 s** | 🎯 **97.9** | 🔤 **8,074** |
|:---:|:---:|:---:|:---:|:---:|
| annotated *Jugantar* pages | regions found by the ensemble (vs 7,966 and 8,222 for the single models) | per page for the full ensemble on a GPU | mAP[50:95] on 50 held-out pages | human-checked Bengali transcriptions |

</div>

> [!NOTE]
> **Title.** The project is called *Extracting Data From Historical Newspaper Scans*. The application built for it is the **IndicDLP Live Layout Studio**.

The public **IndicDLP** dataset (119,806 pages, 42 region classes) and the detectors trained on it solve the modelling side of document layout analysis, but they ship as research checkpoints with no interface. This project puts two of them, **YOLOv10x** and **DocLayout-YOLO**, behind one Streamlit screen, merges their predictions with multi-scale inference and **Weighted Boxes Fusion**, and then goes further: Gemini reads the text of every region, a second Gemini call translates it into English, and the result exports as PNG, JSON, COCO JSON, PAGE-XML, HTML and reading-order text.

It was tested on **100 pages of the Bengali newspaper *Jugantar*** (11 to 26 March 1946, National Digital Library of India), annotated by the author as **Batch 06** of an eight-intern group project on 800 pages.

---

## 🧩 The problem

To a computer, a scanned newspaper page is only a picture. Layout analysis turns it into a list of **boxes**, each a rectangle `(x1, y1, x2, y2)` with a class such as *headline* or *paragraph* and a confidence score. Text cannot be read, searched or indexed until that list exists.

Most layout models were trained on English scientific papers. A Bengali front page has narrow columns, a banner headline, dozens of advertisements and faded print, and those models do not transfer to it well. IndicDLP closes the data gap; this project closes the usability gap.

---

## 🖥️ What the application does

<div align="center">
<img src="docs/figures/page4_overlay.jpg" alt="Page 4 of Jugantar, 23 March 1946: the scan and the ensemble's detected regions" width="92%">

<sub><b>Page 4 of <i>Jugantar</i>, 23 March 1946.</b> Left: the scan. Right: the ensemble's 157 regions at confidence ≥ 0.5.</sub>
</div>

<br>

| | Feature |
|---|---|
| 🎞️ | **Live reveal.** Detection animates region by region over the page. |
| 🖱️ | **Clickable boxes.** Click a region for its coordinates and cutout; edit its text, re-read it (*Redo OCR*) or re-translate it. |
| 🌐 | **English and Bengali.** The interface and all 42 class names switch without re-running a model. |
| 🔤 | **Gemini OCR + translation.** One request per region, four in parallel, with a green ✅ appearing over each box as its text returns. |
| 📚 | **PDF and batch.** Multi-page PDFs are rendered page by page and processed as a batch, with one ZIP out. |
| 📤 | **Six exports.** PNG, JSON, COCO JSON, PAGE-XML, self-contained HTML and plain text, all in reading order. |
| 🧭 | **Reading order.** A recursive XY-cut: full-width headlines first, then columns left to right. |

---

## 🔍 Close-up of one band of the same page

<div align="center">
<img src="docs/figures/page4_crop.jpg" alt="Close-up of one band, original and detected regions" width="70%">
</div>
Red marks headlines, orange sub-headlines and advertisements, blue paragraphs, green figures.


---

## ⚙️ How it works

---

## 🔄 Project flow

```mermaid
flowchart LR
    A["📖 Study IndicDLP,<br/>YOLOv10, DocLayout-YOLO, WBF"] --> B["⬇️ Released checkpoints<br/>(Zenodo)"]
    B --> C["🧱 Unified wrapper<br/>box · conf · class · label"]
    C --> D["🔎 Multi-scale boost<br/>1024 px + 1280 px"]
    D --> E["🧬 WBF per model<br/>IoU 0.60"]
    E --> F["🧬 Ensemble WBF<br/>across models, IoU 0.55"]
    F --> G["🧭 XY-cut<br/>reading order"]
    G --> H["🖥️ Streamlit studio"]
    H --> I["🔤 Gemini OCR<br/>+ English translation"]
    I --> J["📤 Exports"]
    J --> K["📊 Benchmark and<br/>human evaluation"]
    style A fill:#1d3557,color:#fff,stroke:#1d3557
    style H fill:#1d6fa5,color:#fff,stroke:#1d6fa5
    style I fill:#23785e,color:#fff,stroke:#23785e
    style K fill:#a8323f,color:#fff,stroke:#a8323f
```

---

## 🏗️ Architecture

```mermaid
flowchart TB
    IN(["📄 Image or PDF<br/>PyMuPDF, 150 dpi"])
    subgraph DET["Detection (two scales each)"]
        Y["YOLOv10x<br/>1024 + 1280 px"]
        D["DocLayout-YOLO<br/>1024 + 1280 px"]
    end
    WBF{{"Weighted Boxes Fusion<br/>scales → models"}}
    XY["XY-cut reading order"]
    subgraph TXT["Text"]
        OCR["Gemini OCR<br/>one call per region"]
        TR["Gemini translation<br/>Bengali → English"]
    end
    OUT(["📤 PNG · JSON · COCO · PAGE-XML · HTML · TXT"])
    IN --> Y & D --> WBF --> XY --> OCR --> TR --> OUT
    style WBF fill:#23785e,color:#fff
    style OUT fill:#1d3557,color:#fff
```

---

## 🧬 Weighted Boxes Fusion in one line

Non-maximum suppression keeps the single best box and drops the rest. **WBF averages** the coordinates of overlapping same-class boxes, weighted by confidence, so the fused box uses information from both detectors. Boxes cluster when IoU exceeds **0.60** across scales and **0.55** across models, and a fused box scores the maximum of its cluster.

---

## 📋 Technology stack

| Area | Technology |
|---|---|
| Detectors | YOLOv10x (Ultralytics) and DocLayout-YOLO, using the IndicDLP-fine-tuned checkpoints |
| Fusion | Weighted Boxes Fusion (`ensemble-boxes`) |
| Text reading | Google Gemini, one request per region |
| Translation | Google Gemini, Bengali to English, with its own API key |
| Super-resolution | ESPCN ×2 (OpenCV) for small cutouts |
| PDF input | PyMuPDF |
| Reading order, exports | Recursive XY-cut; COCO JSON, PAGE-XML and HTML writers; per-class AP in `evaluation/detmetrics.py` |
| Interface | Streamlit with a small JavaScript component for clickable boxes |
| Runtime | Python, PyTorch (CUDA or CPU), Pillow, NumPy, OpenCV |


---

## 🚀 Quick start

```powershell
git clone https://github.com/RajdipDhar2007/IndicDLP-Live-Layout-Studio.git
cd IndicDLP-Live-Layout-Studio
python -m venv .venv
.\.venv\Scripts\Activate.ps1                       # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # CPU only: pip install torch torchvision
pip install -r requirements.txt
python -m streamlit run studio/app.py                     # opens http://localhost:8501
```

1. On first launch the sidebar offers a **Download weights** button for each missing checkpoint (about 225 MB, [Zenodo record 15881917](https://zenodo.org/records/15881917)).
2. Add pages in the **File manager** (or use the **Sample gallery** if you have the local `batch_06/` folder), press **Scan & detect**, and watch the reveal.
3. Switch **Language / ভাষা** at the top of the sidebar for the Bengali interface.

> [!TIP]
> Gemini OCR needs an API key in the sidebar or in `GEMINI_API_KEY`; the translation uses a separate `GEMINI_TRANSLATE_API_KEY`. Put them in `.streamlit/secrets.toml` (git-ignored). Detection and every export work without keys. On the Gemini free tier a page of about 120 regions takes around ten minutes to read and translate, and the app spaces its requests accordingly.

| Setting | Default | Range |
|---|---|---|
| Multi-scale boost | On | On / Off |
| Ensemble fusion | On | On / Off |
| Confidence threshold | 0.25 | 0.05 – 0.95 |
| NMS IoU | 0.70 | 0.10 – 0.95 |
| Inference size | 1024 | 640, 800, 1024, 1280 |

---

## 📊 Results

Every number below is reproduced by a script in this repository. Accuracy is COCO-style mAP averaged over IoU 0.50 to 0.95.

---

## 1 · The two checkpoints, as published

| Model | mAP[50:95] | Parameters | File size |
|---|:---:|:---:|:---:|
| **YOLOv10x** (UED-mini pretrained) | **57.7** | 31.7 M | 64.3 MB |
| DocLayout-YOLO | 54.5 | 20.0 M | 161.5 MB |
| YOLOv10x without UED-mini | 55.0 | – | – |

<sub>Source: IndicDLP paper (Nath et al., 2025). YOLOv10x leads by 3.2 points; UED-mini pretraining accounts for about 2.7 of them.</sub>

---

## 2 · Speed and volume on 100 *Jugantar* pages

| Pipeline | Regions / page | Classes / page | Mean conf. | Single pass | Multi-scale |
|---|:---:|:---:|:---:|:---:|:---:|
| YOLOv10x | 79.7 | 10.4 | 0.680 | 79 ms | 195 ms |
| DocLayout-YOLO | 82.2 | 10.0 | 0.679 | 70 ms | 169 ms |
| **Ensemble fusion** | **101.9** | **12.1** | 0.670 | – | 369 ms |

The ensemble returned more regions than either single model on **every one** of the 100 pages (10,193 vs 7,966 and 8,222). Cost barely moves with page density because every page is resized to the same inference size: the densest page, 157 regions, took 355 ms.

<div align="center">
<img src="docs/figures/c2_regions_time.png" alt="Regions per page and inference time" width="88%">
</div>

---

## 3 · The detectors complement each other

| Comparison | Agreement |
|---|:---:|
| YOLOv10x boxes found by DocLayout-YOLO | 86.3 % |
| DocLayout-YOLO boxes found by YOLOv10x | 83.7 % |
| YOLOv10x boxes kept in the ensemble | 99.2 % |
| DocLayout-YOLO boxes kept in the ensemble | 99.4 % |

The two detectors agree on only 84 to 86 % of their boxes, so fusing them adds regions that only one of them finds.

---

## 4 · Accuracy against human annotation

Reference: the human-corrected Label Studio annotation of Batch 06; 50 even-numbered pages tune the fusion weights and the other 50 are held out for scoring.

<div align="center">
<img src="docs/figures/c4_progression.png" alt="Effect of multi-scale boost and fusion" width="62%">
</div>

| Pipeline (50 held-out pages) | mAP50 | mAP[50:95] |
|---|:---:|:---:|
| YOLOv10x, single scale | 88.5 | 84.1 |
| YOLOv10x, multi-scale boost | 93.0 | 89.8 |
| DocLayout-YOLO, single scale | 88.9 | 85.0 |
| DocLayout-YOLO, multi-scale boost | 92.9 | 90.3 |
| **Ensemble fusion, equal weights** | **99.5** | **97.9** |

The multi-scale boost lifts mAP[50:95] by 5.3 to 5.7 points, and fusing the two boosted models adds a further 7.6 to 8.1.

> [!IMPORTANT]
> **How the reference was made.** Annotators corrected pre-annotations produced by this same ensemble, so the reference boxes follow its output. The scores report each pipeline's agreement with the corrected reference.

---

## 🎯 Per-class AP[50:95] on the held-out pages

| Class | GT boxes | YOLOv10x | + boost | DocLayout | + boost | **Ensemble** |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| Headline | 683 | 82.7 | 89.3 | 87.4 | 92.6 | **96.6** |
| Subtitle | 745 | 71.1 | 76.7 | 87.2 | 94.1 | **97.1** |
| BodyText | 2,963 | 92.5 | 95.1 | 92.8 | 95.3 | **97.9** |
| Caption | 22 | 80.1 | 92.4 | 66.4 | 76.2 | **98.8** |
| Image | 693 | 94.3 | 95.8 | 91.3 | 93.5 | **98.9** |

DocLayout-YOLO leads on Subtitle, YOLOv10x on Caption, and the ensemble leads on every class.

<div align="center"><img src="docs/figures/c5_per_class.png" alt="Per-class AP for four pipelines" width="85%"></div>

---

## ⚖️ Fusion-weight tuning

The weight of DocLayout-YOLO relative to YOLOv10x was varied on the 50 tuning pages. Equal weights score best, so the default stays.

| DocLayout-YOLO weight | 0.5 | 0.75 | **1.0** | 1.5 | 2.0 |
|---|:---:|:---:|:---:|:---:|:---:|
| mAP[50:95] (tuning pages) | 96.5 | 97.8 | **98.4** | 97.7 | 97.4 |

<div align="center"><img src="docs/figures/c6_weights.png" alt="Fusion weight tuning" width="55%"></div>


Reproduce with:

```bash
python evaluation/benchmark.py                                                         # speed and agreement (100 pages)
python evaluation/evaluate_fusion.py --ls-images batch_06 --ls-json export_2026-11-21/json --out-prefix batch06
```

---

## 🔬 Fine-tuning experiment

YOLOv10x was fine-tuned on **all 100 annotated pages** with **5-fold cross-validation**, so every page is scored by a model that never saw it.

```mermaid
flowchart LR
    P["100 sorted pages"] --> F["page i → test fold i mod 5"]
    F --> T["70 train"]
    F --> V["10 select the best checkpoint"]
    F --> X["20 unseen test pages"]
    P --> Z["Final model<br/>90 pages + the same 10 for selection"]
    style X fill:#23785e,color:#fff
    style Z fill:#1d3557,color:#fff
```

*Setup:* 4 classes (Headline, Subtitle, BodyText, Caption), 40 epochs, 1024 px, batch 2, early-stopping patience 15, no flips or rotation, seed 0. Code: [`training/cv_finetune.py`](training/cv_finetune.py). Results: [`results/cv_batch06_results.json`](results/cv_batch06_results.json).

| Pipeline (100 pages) | mAP50 | mAP[50:95] |
|---|:---:|:---:|
| Ensemble of the two original models | 99.3 | 97.7 |
| Original DocLayout-YOLO, boost | 94.3 | 91.3 |
| Original YOLOv10x, boost | 93.0 | 89.1 |
| Original YOLOv10x, single scale | 88.8 | 83.8 |
| **Fine-tuned YOLOv10x (cross-validated), boost** | 76.3 | **70.7** |
| **Fine-tuned YOLOv10x (cross-validated), single scale** | 75.4 | 69.7 |

| Class | GT boxes | Original (single) | Fine-tuned (single) | Fine-tuned (boost) |
|---|---:|:---:|:---:|:---:|
| Headline | 1,251 | 83.0 | 80.3 | 81.9 |
| Subtitle | 1,530 | 73.8 | 74.8 | 76.4 |
| BodyText | 5,232 | 92.8 | 90.4 | 91.0 |
| Caption | 61 | 85.4 | **33.2** | 33.5 |

<div align="center">
<img src="docs/figures/c8_finetune.png" alt="Per-class AP before and after fine-tuning, and per-fold scores" width="90%">
</div>

**Finding.** Fine-tuning did not beat the original checkpoint: 70.7 against 89.1 on pages it had not seen. Headline, Subtitle and BodyText stay close to the originals, and almost the whole gap is **Caption**, which has only 61 boxes in 100 pages (about 12 per fold), too few to preserve what the checkpoint already knew. The five folds scored 66.5, 76.5, 76.6, 68.9 and 73.2 (mean 72.3). The fine-tuned model is therefore not used in the application, and the final 90-page model is kept as `weights/yolov10x_batch06_cv_final.pt` (not committed).

---

## 📈 Training curves of the final model

<div align="center"><img src="docs/figures/ft_results.png" alt="Training curves" width="90%"></div>


---

## 🔤 Text reference for Batch 06

The text side of Batch 06 is a **human-checked Bengali transcription**: Gemini produced a first draft of each region and annotators who read Bengali corrected it against the source crop. It is the reference for scoring any OCR engine on this material.

<div align="center">

| Pages | Regions transcribed | Characters | Mean per region | Bengali letters |
|:---:|:---:|:---:|:---:|:---:|
| 100 | 8,074 | 1,542,581 | 191 | 99.7 % |

</div>

| Class | Regions | Mean characters per region |
|---|---:|---:|
| BodyText | 5,232 | 278.4 |
| Caption | 61 | 73.7 |
| Headline | 1,251 | 30.6 |
| Subtitle | 1,530 | 28.2 |

```mermaid
pie showData
    title Batch 06 regions by class (8,074)
    "BodyText" : 5232
    "Subtitle" : 1530
    "Headline" : 1251
    "Caption" : 61
```

---

## 🧱 Data

| Item | Detail |
|---|---|
| **Detector training data** | **IndicDLP** (AI4Bharat): 119,806 pages, 12 document domains, 1,856,241 regions, 42 classes. Used as released; not repeated here. |
| **Newspaper corpus** | 800 pages of *Jugantar*, 1 January to 25 April 1946, from the [National Digital Library of India](https://ndl.iitkgp.ac.in/), split into eight batches of 100. |
| **This project** | **Batch 06**, 11 to 26 March 1946: 100 pages annotated in [Label Studio](https://labelstud.io/) with 4 classes and a transcription per region. |

---

## 🗂️ The eight batches

| Batch | Intern | Issue dates (1946) |
|:---:|---|---|
| 01 | Abhinav Dey | 1–14 January |
| 02 | Advay Mishra | 14–27 January |
| 03 | Agniva Roy | 28 January – 11 February |
| 04 | Anish Goswami | 11–25 February |
| 05 | Gaurav Vyas | 26 February – 11 March |
| **06** | **Rajdip Dhar** | **11–26 March** |
| 07 | Shreyosee Sen | 27 March – 10 April |
| 08 | Sritama Kolay | 10–25 April |


---

## 🧭 Scope and boundaries

- **Layout:** rectangular region boxes ordered by a geometric XY-cut.
- **Text:** Gemini reads and translates each region; the Batch 06 transcription is the reference for scoring OCR.
- **Reference labels:** annotators corrected the ensemble's pre-annotations, so scores report agreement with the corrected labels.
- **Data:** one newspaper and period (*Jugantar*, March 1946) with four to five coarse classes.
- **Privacy:** region images go to Google Gemini for OCR, and the OCR text goes to Gemini for translation.
- **Throughput:** on the Gemini free tier, a page of about 120 regions takes around ten minutes.

---

## 🔭 Future work

1. Evaluate on the IndicDLP validation and test splits (all 42 classes) and re-tune the fusion weights there.
2. Annotate pages without starting from the ensemble's proposals, and add a significance test.
3. Collect human reading-order labels; score Gemini and Bengali-specific OCR against the Batch 06 transcription.
4. Annotate more Caption boxes so fine-tuning keeps rare classes; fine-tune DocLayout-YOLO the same way; test on other newspapers and on English pages.
5. Add retry, resume and per-page settings to batch mode.

---

## 🗂️ Repository map

| Folder | Contents |
|---|---|
| [`studio/`](studio) | The Live Layout Studio: [`app.py`](studio/app.py) (Streamlit app), [`i18n.py`](studio/i18n.py), [`layout_order.py`](studio/layout_order.py), [`exports.py`](studio/exports.py), [`pdfio.py`](studio/pdfio.py), [`model_inference.py`](studio/model_inference.py), the [`annotation_view/`](studio/annotation_view) component and [`assets/`](studio/assets) |
| [`evaluation/`](evaluation) | [`benchmark.py`](evaluation/benchmark.py) (speed and agreement), [`evaluate_fusion.py`](evaluation/evaluate_fusion.py) and [`detmetrics.py`](evaluation/detmetrics.py) (per-class AP, fusion weights), [`ocr_reference_stats.py`](evaluation/ocr_reference_stats.py) |
| [`training/`](training) | 5-fold cross-validated fine-tuning ([`cv_finetune.py`](training/cv_finetune.py), [`kaggle_train_cv.py`](training/kaggle_train_cv.py), [`finetune_batch06.py`](training/finetune_batch06.py)) and the [`doclayout-yolo/`](training/doclayout-yolo) scripts |
| [`annotation/`](annotation) | Label Studio tooling: pre-annotation, export, import, OCR driver, backup, and the IndicDLP [`guidelines/`](annotation/guidelines) |
| [`experiments/ad_classifier/`](experiments/ad_classifier) | The advertisement-classifier side experiment |
| [`results/`](results) | Every result file: benchmark, evaluation, fusion weights, fine-tuning, cross-validation, OCR reference |
| [`Rajdip_Dhar/`](Rajdip_Dhar) | The Batch 06 deliverable: annotations, images and transcriptions |
| [`tests/`](tests) | Unit tests (`python -m pytest tests -q`) |
| [`docs/`](docs) | The presentation ([`index.html`](docs/index.html), served by GitHub Pages), the [report PDF](docs/report.pdf) and the [text report](docs/TECHNICAL_REPORT.md) |
| `data/`, `weights/`, `runs/`, `batch_06/` | Local working data, model weights and training runs (not committed; see above) |

---

## 👥 Team and acknowledgements

The Live Layout Studio, the layout evaluation and the Batch 06 annotation are the author's work. The group's other components (the Batch 01 annotation and OCR pipeline, the advertisement classifier and the *Amrita Bazar Patrika* pilot) live in separate repositories:

| Component | Author | Repository |
|---|---|---|
| 100-page annotation and OCR pipeline | Abhinav Dey | [IndicDLP-100Page-Annotation-OCR](https://github.com/Editing-Karne-Wala/IndicDLP-100Page-Annotation-OCR) |
| Advertisement classifier | Abhinav Dey | [IndicDLP-Ad-Classifier](https://github.com/Editing-Karne-Wala/IndicDLP-Ad-Classifier) |
| Layout implementation | Agniva Roy | [IndicDLP-Live-Layout-Studio](https://github.com/Matrix4576/IndicDLP-Live-Layout-Studio) |

**With thanks to**

- **Dr. Sujoy Kumar Biswas** for mentorship and guidance, and **Ritam Ghose** for discussions, feedback, project support and the Label Studio setup.
- **AI4Bharat** and the **IndicDLP** authors (O. Nath, S. Kukkala, M. Khapra, R. K. Sarvadevabhatla) for the dataset, the models and the code, released openly under the MIT licence.
- The **National Digital Library of India** for the *Jugantar* scans.
- My fellow interns, **Abhinav Dey, Advay Mishra, Agniva Roy, Anish Goswami, Gaurav Vyas, Shreyosee Sen** and **Sritama Kolay**, for the shared annotation work.

---

## 📚 References and citation

1. A. Wang et al. *YOLOv10: Real-Time End-to-End Object Detection.* NeurIPS 2024.
2. Z. Zhao et al. *DocLayout-YOLO: Enhancing Document Layout Analysis through Diverse Synthetic Data and Global-to-Local Adaptive Perception.* [arXiv:2410.12628](https://arxiv.org/abs/2410.12628), 2024.
3. R. Solovyev, W. Wang, T. Gabruseva. *Weighted Boxes Fusion: Ensembling boxes from different object detection models.* Image and Vision Computing, 2021. [Code](https://github.com/ZFTurbo/Weighted-Boxes-Fusion).
4. O. Nath, S. Kukkala, M. Khapra, R. K. Sarvadevabhatla. *IndicDLP: A Foundational Dataset for Multi-Lingual and Multi-Domain Document Layout Parsing.* [arXiv:2512.20236](https://arxiv.org/abs/2512.20236), 2025. [Code](https://github.com/AI4Bharat/IndicDLP) · [Dataset](https://huggingface.co/datasets/ai4bharat/indicdlp) · [Model weights (Zenodo)](https://zenodo.org/records/15881917).

The full reference list is in the [technical report](docs/TECHNICAL_REPORT.md#appendix-1-references).

```bibtex
@misc{dhar2026newspaperscans,
  title  = {Extracting Data From Historical Newspaper Scans},
  author = {Dhar, Rajdip},
  year   = {2026},
  note   = {ISI IDEAS Autumn Internship 2026. IndicDLP Live Layout Studio},
  url    = {https://github.com/RajdipDhar2007/IndicDLP-Live-Layout-Studio}
}
```

<div align="center">
<br>

**[🎞️ Presentation](https://rajdipdhar2007.github.io/IndicDLP-Live-Layout-Studio/)** &nbsp;·&nbsp; **[📄 Report](https://rajdipdhar2007.github.io/IndicDLP-Live-Layout-Studio/report.pdf)** &nbsp;·&nbsp; **[⬆ Back to top](#)**

<sub>Anyone reusing the dataset or the checkpoints should follow their licences and cite the IndicDLP paper.</sub>
</div>
