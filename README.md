# 🚦 TRAFFIX AI: Autonomous Motorcycle Helmet Violation Detection & E-Challan Enforcement System

An AI-powered computer vision and traffic enforcement system for automatic motorcycle rider helmet violation detection, violator-to-plate spatial association, forensic license plate OCR, multi-task training & validation diagnostics, and statutory e-challan citation generation under the **Motor Vehicles (Amendment) Act, 2019 (Sections 129 & 194D and Sections 128 & 194C)**.

---

## 🌟 Key Features

1. **Autonomous YOLOv8 Multi-Class Object Detection:**
   - Detects **4 specialized classes** in real time (`conf=0.25`, `iou=0.45`, with optional Test-Time Augmentation `augment=True` in `TrafficDetector` and [main.ipynb](main.ipynb)):
     - `with helmet` (Compliant rider — Green bounding box)
     - `without helmet` (Traffic violator — Red bounding box)
     - `rider` (Motorcycle driver/pillion — Yellow bounding box)
     - `number plate` (Vehicle registration plate — Blue/Cyan bounding box)
   - **Spatial Proximity Matching & Readability Ranking:** Pairs unhelmeted violators with their corresponding motorcycle number plate using vertical/horizontal geometry ($\Delta x, \Delta y$) and ranks candidate plates by a composite **Readability Score (`0–100%`)** combining pixel resolution, Laplacian focus sharpness, contrast, YOLO confidence, and Indian RTO format validity.

2. **Forensic Optical Character Recognition (OCR) & Indian RTO Parser:**
   - Powered by **EasyOCR** (`CRAFT` text detection + `ResNet` character recognition).
   - **Hough-Line Deskewing & Preprocessing:** Probabilistic Hough line transform (`cv2.HoughLinesP`) estimates plate tilt (e.g. slanted fork-mounted plates up to `-26.6°`) and applies bicubic rotation, bilateral edge-preserving filtering, **CLAHE** contrast enhancement, and unsharp masking.
   - **2D Adaptive Multiline Row Clustering:** Separates stacked top and bottom rows on two-wheeler HSRP plates before left-to-right assembly.
   - **Heuristic Indian RTO Parser:** Filters motorcycle manufacturer branding (`HONDA`, `YAMAHA`, `BAJAJ`, `TVS`, `HERO`, `SUZUKI`, `KTM`, `ROYAL ENFIELD`), repairs common optical confusions (`O/D/Q` ➔ `0`, `I/L/T` ➔ `1`, `Z` ➔ `2`, `S` ➔ `5`, `B` ➔ `8`, `G` ➔ `6`), and validates against **36 Indian States/UTs + Bharat (BH) series**.

3. **Official E-Challan Notice Generator with Parivahan Payment QR Code:**
   - Generates formal, court-compliant **E-Challan PDF notices** via **ReportLab** with an embedded scannable **Parivahan payment QR code**.
   - Embeds high-resolution photographic evidence crops: full traffic scene, cropped violator head, and raw + deskewed/CLAHE license plate crops.
   - Provides 1-click downloadable **PDF Notice** and **JSON Citation Record**.

4. **Dedicated Loss Curves & Model Performance Studio (Tab 4):**
   - **6 Interactive Plotly Modes** backed by [results.csv](runs/results.csv), [per_class_metrics.csv](runs/per_class_metrics.csv), and [val_diagnostics.json](runs/val_diagnostics.json):
     1. *Multi-Task Loss Deconstruction* ($\mathcal{L}_{\text{CIoU}}$, $\mathcal{L}_{\text{BCE}}$, $\mathcal{L}_{\text{DFL}}$, and Total Loss with optional **EMA-6** smoothing).
     2. *Validation Accuracy (P, R, F1, mAP)* trajectories.
     3. *Loss vs mAP Convergence* dual-axis explorer.
     4. *Standard vs. TTA & Polar Radar* localization gain comparison (`mAP@0.50:0.95` + polar class profile).
     5. *Confusion Matrix, PR & F1-Conf* operating curves (`conf=0.30` confusion matrix, per-class PR curves, optimal confidence threshold).
     6. *Dataset EDA & Spatial Priors* (train/val class distribution and vertical frame stratification).
   - **Checkpoint Telemetry Inspector & CSV Exporter:** Interactive telemetry inspection and downloadable `results.csv`.
   - **Publication Figures Gallery:** Renders static 300 DPI PNG/SVG figures if generated into `plots/` via [plot_metrics.py](plot_metrics.py) or [main.ipynb](main.ipynb).

5. **Automated Multi-Sample Batch Evaluation & City Analytics:**
   - 1-click batch scan across all 8 preset test cases (`new106.jpg`, `new42.jpg`, `new72.jpg`, `new0.jpg`, `new28.jpg`, `new86.jpg`, `new89.jpg`, `new94.jpg`) with Plotly readability and latency breakdown charts and live sync into **City Traffic Analytics (Tab 3)**.

---

## 📈 Quantitative Model Performance & Loss Convergence

### 1. Multi-Task Training Loss Reduction (50 Epochs)

| Loss Component | Objective | Initial (Epoch 1) | Final (Epoch 50) | Total Reduction ($\Delta$) |
| :--- | :--- | :---: | :---: | :---: |
| **Box Loss ($\mathcal{L}_{\text{CIoU}}$)** | Complete IoU Bounding Box Regression | 1.0810 | 0.4849 | **-55.14%** |
| **Classification Loss ($\mathcal{L}_{\text{BCE}}$)** | Binary Cross-Entropy Multi-Class Head | 3.4580 | 0.5967 | **-82.74%** |
| **Distribution Focal Loss ($\mathcal{L}_{\text{DFL}}$)** | Anchor-Free BBox Distribution Loss | 1.2930 | 0.8640 | **-33.18%** |
| **Total Multi-Task Loss ($\Sigma \mathcal{L}$)** | Combined Objective Function | **5.8320** | **1.9456** | **-66.64%** |

### 2. Validation Benchmarks (20 Validation Images / 73 Instances)

| Class Label | Precision ($P$) | Recall ($R$) | F1-Score | mAP@0.50 | mAP@0.50:0.95 (Std) | mAP@0.50:0.95 (TTA) | Instances |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `with helmet` | 0.914 | 0.923 | 0.918 | 0.925 | 0.709 | **0.713** | 13 |
| `without helmet` | 0.866 | 0.863 | 0.864 | 0.875 | 0.720 | **0.738** | 15 |
| `rider` | 0.974 | 0.913 | 0.943 | 0.940 | 0.869 | **0.882** | 23 |
| `number plate` | 0.990 | 0.955 | 0.972 | 0.988 | 0.819 | **0.823** | 22 |
| **All Classes (Mean)** | **0.936** | **0.914** | **0.925** | **0.932** | **0.779** | **0.789** | **73** |
| **Peak Checkpoint (Ep 22)** | **0.950** | **0.914** | **0.932** | **0.956** | — | — | **73** |

---

## 📊 Generating Static Publication Plots (`plots/`)

Static 300 DPI PNG and vector SVG figures are generated on demand (excluded from Git to keep the repository lightweight):

```bash
python plot_metrics.py
```

This generates `master_training_dashboard`, `loss_curves`, `validation_metrics`, `loss_vs_map_convergence`, `per_class_metrics`, and `class_radar_chart` (`.png` + `.svg`) inside `plots/`, which automatically appear in Tab 4 of the Streamlit app.

---

## ⚖️ Legal & Statutory Framework (India)

| Statute | Offence Description | Compounding Penalty | Administrative Action |
| :--- | :--- | :--- | :--- |
| **Section 129, MV Act** | Riding a two-wheeler without protective headgear (helmet) conforming to BIS standards | Mandatory helmet requirement | Applicable to both Driver and Pillion |
| **Section 194D, MV Act** | Penalty for violation of Section 129 | **₹ 1,000 Fine** | **Disqualification of Driving License for 3 Months** |
| **Section 128 / 194C, MV Act** | Riding with more than one pillion rider (Triple Riding) | **₹ 1,000 Fine** | Additional statutory penalty compounded |
| **Section 133, MV Act** | Statutory duty of vehicle owner to provide operator identity | Official Legal Notice | Citation served via registered vehicle records |

---

## 📁 Repository Structure

```
traffix-ai-helmet-echallan/
├── app.py                      # 5-tab Streamlit + Plotly command center & diagnostics studio
├── main.ipynb                  # Portable EDA, TTA validation, confusion/PR/F1 & forensic OCR notebook
├── plot_metrics.py             # Standalone 300 DPI Matplotlib/Seaborn plotting script
├── run.sh                      # Launch script for Streamlit server (default port 8503)
├── data.yaml                   # Dataset configuration & 4-class taxonomy
├── src/
│   ├── __init__.py
│   ├── detector.py             # TrafficDetector: YOLOv8 inference, spatial matching & readability score
│   ├── ocr_engine.py           # Hough deskewing, CLAHE, 2D multiline clustering & Indian RTO parser
│   └── challan_generator.py    # ReportLab PDF notice generator with Parivahan payment QR code
├── runs/
│   ├── best.pt                 # Trained YOLOv8n weights
│   ├── results.csv             # Complete training loss & validation telemetry
│   ├── per_class_metrics.csv   # Class-wise precision, recall, and mAP benchmarks
│   ├── training_summary.json   # Summary convergence statistics
│   └── val_diagnostics.json    # Precomputed Standard vs. TTA, confusion matrix, PR/F1 & EDA telemetry
├── sample_images/              # 8 curated violation & compliant test cases
├── README.md                   # System documentation
└── .gitignore
```

---

## 🚀 Quickstart Guide

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/hrishisharma/traffix-ai-helmet-echallan.git
cd traffix-ai-helmet-echallan
pip install ultralytics easyocr streamlit plotly pandas numpy opencv-python pillow reportlab matplotlib seaborn pyyaml
```

### 2. Launch the Streamlit Application
```bash
streamlit run app.py --server.port 8503
```
Or via the launch script:
```bash
./run.sh
```
Access the dashboard at: `http://localhost:8503`

### 3. Generate Optional Static Plots
```bash
python plot_metrics.py
```

### 4. Explore the Notebook
Open [main.ipynb](main.ipynb) in Jupyter or Kaggle to run dataset EDA, Standard vs. TTA evaluation, confusion matrix / PR / F1 diagnostics, and the forensic OCR benchmark.
