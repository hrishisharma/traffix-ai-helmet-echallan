# 🚦 TRAFFIX AI: Autonomous Motorcycle Helmet Violation Detection & E-Challan Enforcement System

An AI-powered computer vision and traffic enforcement system designed for automatic motorcycle rider helmet violation detection, vehicle license plate optical character recognition (OCR), multi-task loss analytics, and statutory e-challan citation generation under the **Motor Vehicles (Amendment) Act, 2019 (Sections 129 & 194D)**.

---

## 🌟 Key Features

1. **Autonomous YOLOv8 Multi-Class Object Detection:**
   - Detects **4 specialized classes** in real-time:
     - `with helmet` (Compliant rider - Green bounding box)
     - `without helmet` (Traffic violator - Red bounding box)
     - `rider` (Motorcycle driver/pillion - Yellow bounding box)
     - `number plate` (Vehicle registration plate - Blue bounding box)
   - Dynamic threshold configuration (Confidence slider 0.10 to 0.90, NMS IoU threshold).
   - **Spatial Proximity Matching:** Intelligently pairs unhelmeted violators with their specific motorcycle number plate based on vertical geometry and horizontal offset ($dx$).

2. **Optical Character Recognition (OCR) & Indian RTO Parser:**
   - Powered by **EasyOCR** (CRAFT text detection + ResNet G2 English character recognition).
   - **Advanced Computer Vision Preprocessing:** Multi-stage image pyramid featuring Contrast Limited Adaptive Histogram Equalization (**CLAHE**), edge-preserving bilateral filtering, and adaptive Gaussian binarization.
   - **Heuristic OCR Repair Engine:** Corrects common OCR optical confusions on Indian registration plates (e.g. `O/D` ➔ `0`, `I/L` ➔ `1`, `B` ➔ `8`, `S` ➔ `5`, `G` ➔ `6`).
   - Motorcycle brand filtering (`HONDA`, `YAMAHA`, `BAJAJ`, `TVS`, `HERO`, `KTM`, `ROYAL ENFIELD`).
   - Comprehensive lookup across **36 Indian States and Union Territories** + Bharat (BH) series registration format.

3. **Official E-Challan Notice Generator with Parivahan Payment QR Code:**
   - Automatic generation of formal, court-compliant **E-Challan PDF notices** using ReportLab.
   - Embeds a dynamic, scannable **Parivahan e-Challan Payment QR Code** linking directly to the statutory online payment portal.
   - Embeds high-resolution photographic evidence into the citation:
     - Full scene camera context.
     - Cropped violator head (unhelmeted rider).
     - Cropped vehicle registration number plate.
   - Instant downloadable **PDF Notice** and **JSON Citation Record** for traffic court / Parivahan API integration.

4. **Dedicated Model Training Loss & Evaluation Studio (Tab 4):**
   - **50-Epoch Telemetry:** Granular analysis of multi-task loss convergence and validation metrics.
   - **Interactive Plotly Visualizations:**
     - Multi-task loss deconstruction ($\mathcal{L}_{\text{CIoU}}$ Box Loss, $\mathcal{L}_{\text{BCE}}$ Class Loss, $\mathcal{L}_{\text{DFL}}$ Distribution Focal Loss).
     - Trajectories for Precision, Recall, F1-Score, mAP@0.50, and mAP@0.50:0.95.
     - Dual-axis convergence explorer linking loss reduction directly to mAP gains.
     - Grouped per-class bar charts and polar radar profiles.
   - **Epoch Scrubber:** Slider to inspect exact loss and metric values at any training epoch.
   - **Publication-Ready Figures Gallery:** 300 DPI high-resolution PNGs and vector SVGs with 1-click downloads for research papers, thesis manuscripts, and slide presentations.
   - **CSV Exporter:** Downloadable `results.csv` and `per_class_metrics.csv`.

5. **Automated Multi-Sample Batch Evaluation:**
   - 1-click batch processing mode executing end-to-end detection, violator-plate spatial association, and OCR across all preset test cases with consolidated audit telemetry.

---

## 📈 Quantitative Model Performance & Loss Convergence

### 1. Multi-Task Training Loss Reduction (50 Epochs)

| Loss Component | Objective | Initial (Epoch 1) | Final (Epoch 50) | Total Reduction ($\Delta$) |
| :--- | :--- | :---: | :---: | :---: |
| **Box Loss ($\mathcal{L}_{\text{CIoU}}$)** | Complete IoU Bounding Box Regression | 1.0810 | 0.4849 | **-55.14%** |
| **Classification Loss ($\mathcal{L}_{\text{BCE}}$)** | Binary Cross-Entropy Multi-Class Head | 3.4580 | 0.5967 | **-82.74%** |
| **Distribution Focal Loss ($\mathcal{L}_{\text{DFL}}$)** | Anchor-Free BBox Distribution Loss | 1.2930 | 0.8640 | **-33.18%** |
| **Total Multi-Task Loss ($\Sigma \mathcal{L}$)** | Combined Objective Function | **5.8320** | **1.9456** | **-66.64%** |

### 2. Validation Accuracy Benchmarks

| Class Label | Precision ($P$) | Recall ($R$) | F1-Score | mAP@0.50 | mAP@0.50:0.95 | Instances |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `with helmet` | 0.914 | 0.923 | 0.918 | 0.925 | 0.710 | 13 |
| `without helmet` | 0.866 | 0.863 | 0.864 | 0.875 | 0.731 | 15 |
| `rider` | 0.974 | 0.913 | 0.943 | 0.940 | 0.870 | 23 |
| `number plate` | 0.990 | 0.955 | 0.972 | 0.988 | 0.813 | 22 |
| **All Classes (Mean)** | **0.936** | **0.914** | **0.925** | **0.932** | **0.781** | **73** |
| **Peak Checkpoint (Ep 22)** | **0.950** | **0.914** | **0.932** | **0.956** | **0.776** | **73** |

---

## 📊 Publication-Grade Visualizations (`plots/`)

The system includes a dedicated plotting engine ([plot_metrics.py](file:///home/hrishi/Mtech/Projects/Project2/plot_metrics.py)) that generates 300 DPI vector-ready figures:

1. **Master Dashboard:** [master_training_dashboard.png](file:///home/hrishi/Mtech/Projects/Project2/plots/master_training_dashboard.png) & `.svg`
   - Comprehensive 2x2 presentation figure combining multi-task losses, validation trajectory, convergence dynamics, and class benchmarks.
2. **Loss Curves:** [loss_curves.png](file:///home/hrishi/Mtech/Projects/Project2/plots/loss_curves.png) & `.svg`
   - Individual subplots for Box Loss, Classification Loss, DFL Loss, and Total Multi-Task Loss with callout tags.
3. **Validation Telemetry:** [validation_metrics.png](file:///home/hrishi/Mtech/Projects/Project2/plots/validation_metrics.png) & `.svg`
   - Precision, Recall, F1-Score, and Mean Average Precision trajectories.
4. **Convergence Curve:** [loss_vs_map_convergence.png](file:///home/hrishi/Mtech/Projects/Project2/plots/loss_vs_map_convergence.png) & `.svg`
   - Dual-axis synchronization demonstrating the inverse correlation between loss descent and detection mAP rise.
5. **Per-Class Bar Chart:** [per_class_metrics.png](file:///home/hrishi/Mtech/Projects/Project2/plots/per_class_metrics.png) & `.svg`
   - Grouped bar breakdown of Precision, Recall, mAP50, and mAP50-95 across all 4 classes.
6. **Class Radar Profile:** [class_radar_chart.png](file:///home/hrishi/Mtech/Projects/Project2/plots/class_radar_chart.png) & `.svg`
   - Multi-metric polar radar chart showing balanced detection performance.

To re-generate all figures at any time:
```bash
python plot_metrics.py
```

---

## ⚖️ Legal & Statutory Framework (India)

| Statute | Offence Description | Compounding Penalty | Administrative Action |
| :--- | :--- | :--- | :--- |
| **Section 129, MV Act** | Riding a two-wheeler without protective headgear (helmet) conforming to BIS standards | Mandatory helmet requirement | Applicable to both Driver and Pillion |
| **Section 194D, MV Act** | Penalty for violation of Section 129 | **₹ 1,000 Fine** | **Disqualification of Driving License for 3 Months** |
| **Section 128 / 194C, MV Act** | Riding with more than one pillion rider (Triple Riding) | **₹ 1,000 Fine** | License suspension recommendation |
| **Section 133, MV Act** | Statutory duty of vehicle owner to provide operator identity | Official Legal Notice | Citation served via registered vehicle records |

---

## 📁 Project Directory Structure

```
Project2/
├── app.py                      # Streamlit frontend with 5 operational modules & Loss Studio
├── plot_metrics.py             # Publication-quality plotting engine (Matplotlib & Seaborn)
├── src/
│   ├── __init__.py
│   ├── detector.py             # TrafficDetector: YOLOv8 inference, spatial association & latency profiling
│   ├── ocr_engine.py           # CLAHE, EasyOCR, Indian RTO parser & heuristic plate repair
│   └── challan_generator.py    # ReportLab court-compliant PDF notice with payment QR code
├── plots/                      # Publication-grade 300 DPI figures & vector SVGs
│   ├── master_training_dashboard.png / .svg
│   ├── loss_curves.png / .svg
│   ├── validation_metrics.png / .svg
│   ├── loss_vs_map_convergence.png / .svg
│   ├── per_class_metrics.png / .svg
│   └── class_radar_chart.png / .svg
├── runs/
│   ├── best.pt                 # Trained YOLOv8n weights (50 epochs)
│   ├── results.csv             # Complete 50-epoch telemetry (loss & metrics)
│   ├── per_class_metrics.csv   # Class-wise precision, recall, and mAP
│   └── training_summary.json   # Machine-readable training summary statistics
├── sample_images/              # Curated gallery of test cases (Violations & Compliant riders)
├── presentation.tex            # Academic 17-slide LaTeX Beamer presentation for M.Tech defense
├── README_PRESENTATION.md      # Presentation guide & slide outline
├── bulid.ipynb                 # Interactive Jupyter notebook for building, inference & loss plotting
├── main.ipynb                  # Original 50-epoch Kaggle training notebook
├── data.yaml                   # Dataset configuration & class definitions
└── README.md                   # System documentation
```

---

## 🚀 Quickstart Guide

### 1. Environment Activation
Activate the project Python virtual environment:
```bash
source /home/hrishi/BDS_Core/.venv/bin/activate
cd /home/hrishi/Mtech/Projects/Project2
```

### 2. Generate Loss & Performance Plots
Run the standalone plotting script to generate high-resolution figures:
```bash
python plot_metrics.py
```

### 3. Launch the Web Application
```bash
streamlit run app.py --server.port 8503
```
Access the command center at: `http://localhost:8503`

### 4. Interactive Jupyter Notebook
Open and explore the upgraded [bulid.ipynb](file:///home/hrishi/Mtech/Projects/Project2/bulid.ipynb) to inspect model loading, inference detection, and inline loss curves.

---

## 🎓 Academic Defense & Presentation
- **LaTeX Beamer Deck:** [presentation.tex](file:///home/hrishi/Mtech/Projects/Project2/presentation.tex) (17 Widescreen 16:9 slides)
- **Presentation Guide:** [README_PRESENTATION.md](file:///home/hrishi/Mtech/Projects/Project2/README_PRESENTATION.md)
- Ready for 1-click compilation on **Overleaf** or local `pdflatex`.
