# LungVision AI
### AI-Assisted Pulmonary Nodule Detection and Clinical Workflow System

LungVision AI is an integrated Computer-Aided Detection (CADe) project designed to assist physicians in identifying and reviewing pulmonary nodules in volumetric chest CT scans.

The system combines a **3D Convolutional Neural Network (3D-CNN)** with a full-stack medical web application. It provides an end-to-end workflow covering CT scan upload, AI-powered analysis, interactive scan visualization, physician review, annotation management, and PDF radiology report generation.

The project was developed as a graduation project at **Zagazig University – Faculty of Computers and Informatics, Artificial Intelligence and Data Science Program (2025–2026).**

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [System Workflow](#system-workflow)
- [System Architecture](#system-architecture)
- [AI Model and Methodology](#ai-model-and-methodology)
- [Dataset and Evaluation](#dataset-and-evaluation)
- [Technology Stack](#technology-stack)
- [Screenshots](#screenshots)
- [Project Limitations](#project-limitations)
- [Future Improvements](#future-improvements)
- [Disclaimer](#disclaimer)
- [Project Team](#project-team)

---

## Project Overview

Reviewing a chest CT scan can involve examining hundreds of axial slices. LungVision AI aims to support this process by automatically analyzing volumetric CT data and highlighting candidate pulmonary nodules for physician review.

Unlike systems that process individual 2D images, the AI component uses a 3D-CNN to analyze volumetric regions, preserving spatial information across multiple CT slices.

The AI model is integrated into a medical web application that provides separate interfaces for physicians and administrators. Physicians can upload scans, follow AI processing, examine detected findings, add or modify annotations, and generate structured radiology reports. Administrators can manage physician accounts, monitor system activity, and review analytics.

### Main Objectives

- Develop a 3D-CNN-based pipeline for pulmonary nodule candidate detection.
- Provide an interactive CT viewer with standard radiological windowing presets.
- Support asynchronous AI processing and progress monitoring.
- Enable physicians to review, approve, reject, and manually annotate AI findings.
- Generate professional PDF reports with Arabic and English language support.
- Provide administrative tools for monitoring and managing the system.

---

## Key Features

### 1. Authentication and Role-Based Access

- Secure login for physicians and administrators.
- JWT-based authentication.
- Password hashing using bcrypt.
- Role-based access control for protected application areas.

### 2. Patient and CT Scan Management

- Patient information and clinical history management.
- Upload of MetaImage CT scan files (`.mhd` and `.raw`).
- Patient identification and automatic matching using the Patient ID Tag.
- Support for clinical information such as smoking history, previous tumors, and reported symptoms.

### 3. AI-Powered CT Scan Analysis

- Automated pulmonary nodule candidate analysis.
- 3D volumetric processing using a PyTorch-based 3D-CNN.
- Lung-region segmentation to reduce unnecessary inference operations.
- Sliding-window inference using 3D image cubes.
- Test-Time Augmentation (TTA).
- Non-Maximum Suppression (NMS) to reduce duplicate detections.
- Generation of nodule snapshots for physician review.

### 4. Interactive CT Scan Viewer

- Interactive visualization of CT slices.
- Standard radiological windowing presets:
  - Lung
  - Mediastinum
  - Bone
- Cine playback for navigating through CT slices.
- Automatic playback pause around detected nodule locations.
- Visual overlays for detected and manually added findings.
- Drag-and-drop adjustment of nodule bounding boxes.

### 5. Human-in-the-Loop Review

- Review of AI-generated nodule findings.
- Approval or rejection of individual detections.
- Manual annotation of additional findings.
- Editing and repositioning of nodule bounding boxes.
- Recording the physician's final radiological impression.

### 6. PDF Radiology Reports

- Generation of structured PDF reports.
- Patient demographic information and clinical history.
- Nodule snapshots and AI confidence information.
- Physician's final impression.
- Arabic and English language support.

### 7. Administrative Dashboard

- Physician account management.
- System-wide patient and scan oversight.
- AI processing status and queue monitoring.
- AI performance analytics.
- Patient demographic visualizations.
- Storage utilization monitoring.
- Real-time administrative updates.

---

## System Workflow

The application follows an integrated workflow:

1. **Physician Login:** The physician signs in through the secure authentication interface.
2. **Dashboard:** The physician views scan statistics, pending reviews, and recent activity.
3. **CT Upload:** Patient information, clinical history, and CT scan files are submitted.
4. **Background AI Processing:** The scan is added to the processing queue and analyzed asynchronously.
5. **CT Visualization:** The physician explores CT slices and examines AI-highlighted findings.
6. **Physician Review:** The physician reviews, approves, rejects, or manually adjusts annotations.
7. **Report Generation:** A structured PDF radiology report is generated.
8. **Administration:** Administrators monitor system activity, physician accounts, analytics, and storage.

---

## System Architecture

LungVision AI follows a multi-layer architecture consisting of the frontend, backend, AI processing service, and data storage components.

```mermaid
flowchart TD
    A["Physician / Administrator"] --> B["React Frontend"]
    B -->|"REST API - Axios"| C["FastAPI Backend"]
    B <-->|"WebSocket Updates"| C
    C --> D[("SQLite Database")]
    C --> E["Background AI Queue"]
    E --> F["CT Reading and Lung Segmentation"]
    F --> G["3D-CNN Inference - PyTorch"]
    G --> H["TTA and NMS"]
    H --> I["Nodule Findings and Snapshots"]
    I --> D
    C --> J["PDF Report Generator"]
    C --> K["Local File Storage"]
```

### Frontend Layer

The frontend is a React-based single-page application built with React 18, Vite, and Tailwind CSS.

It provides separate physician and administrator interfaces and communicates with the backend using Axios and WebSocket connections.

### Backend Layer

The backend is developed using FastAPI (Python).

It manages authentication, patient records, CT scan uploads, report generation, administrative operations, and communication with the AI processing service.

### AI Processing Layer

The AI service runs as a background processing worker. CT scans are processed asynchronously so that long-running model inference does not block normal application interactions.

### Data Layer

The data layer uses SQLite with SQLAlchemy ORM and local file storage for uploaded CT scans, generated snapshots, and PDF reports.

---

## AI Model and Methodology

### Model Architecture

The project uses a VGG-inspired **Three-Dimensional Convolutional Neural Network (3D-CNN)** called `LunaModel`.

The network processes volumetric input tensors with the shape:

`(Batch, 1, 48, 48, 48)`

The architecture consists of:

- Four 3D convolutional blocks.
- Batch Normalization.
- ReLU activation.
- 3D Max Pooling.
- Flattening and Dropout.
- Two fully connected layers.
- LogSoftmax output for the two model classes.

### AI Processing Pipeline

The inference pipeline includes the following stages:

1. **CT Scan Reading:** MetaImage volumes are loaded using SimpleITK.
2. **Lung Segmentation:** Morphological image-processing operations are used to identify the lung region.
3. **Sliding-Window Inference:** Candidate 3D cubes of size `48 × 48 × 48` are extracted and evaluated.
4. **Test-Time Augmentation:** Horizontal flipping is used during inference to obtain augmented predictions.
5. **False-Positive Reduction:** Confidence filtering, Non-Maximum Suppression, and additional filtering heuristics are applied.
6. **Finding Generation:** Detected findings are saved for physician review, with corresponding snapshots.

The system also estimates nodule diameter using CT intensity information and connected-component analysis.

---

## Dataset and Evaluation

### Dataset

The model was developed using the **LUNA16 (Lung Nodule Analysis 2016)** dataset, a publicly available collection of chest CT scans.

The report describes the following experimental setup:

| Dataset Information | Value |
|---|---:|
| Total LUNA16 CT scans | 888 |
| Locally available `.mhd` files | 445 |
| Training samples (3D cubes) | 2,671 |
| Training patients | 344 |
| Validation samples (3D cubes) | 679 |
| Validation patients | 87 |
| Training epochs | 10 |

The training and validation split was performed at the patient level to avoid placing samples from the same patient in both sets.

### Reported Validation Results

The following metrics were reported for the held-out LUNA16 validation set:

| Evaluation Metric | Reported Result |
|---|---:|
| Accuracy | **95.7%** |
| Sensitivity (Tumor Recall) | **89%** |
| Specificity | **98%** |
| Precision (Tumor) | **91%** |
| F1-Score (Tumor) | **90%** |
| ROC-AUC | **0.956** |

**Important evaluation context:** These figures represent the project's reported evaluation on the LUNA16 validation samples. They should not be interpreted as evidence of clinical performance on local hospital data or as a guarantee of diagnostic accuracy.

---

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend Framework | React.js 18 |
| Frontend Build Tool | Vite 5 |
| Styling | Tailwind CSS 3 |
| HTTP Client | Axios |
| Routing | React Router |
| Backend Framework | FastAPI |
| Programming Language | Python |
| AI Framework | PyTorch 2 |
| Database | SQLite |
| ORM | SQLAlchemy 2 |
| Authentication | JWT, python-jose, Passlib, bcrypt |
| Medical Image Processing | SimpleITK |
| Image Processing | Pillow, SciPy |
| Visualization | Matplotlib |
| PDF Generation | FPDF2 |
| Arabic PDF Support | arabic-reshaper, python-bidi |
| Real-Time Communication | WebSocket |

---

## Screenshots

The following screenshots demonstrate the main interfaces and workflows of LungVision AI.

> The image paths below assume that the images are stored in the `screenshots/` directory.

### Physician Interface

| Physician Login | Doctor Dashboard | CT Scan Upload |
|---|---|---|
| ![Physician Login](screenshots/Picture1.png) | ![Doctor Dashboard](screenshots/Picture2.png) | ![CT Scan Upload](screenshots/Picture3.png) |

| AI Processing Progress | Interactive CT Viewer | CT Viewer Findings |
|---|---|---|
| ![AI Processing Progress](screenshots/Picture4.png) | ![Interactive CT Viewer](screenshots/Picture5.png) | ![CT Viewer Findings](screenshots/Picture6.png) |

### Reports and Physician Review

| Patient Information and Clinical History | Nodule Review and Approval |
|---|---|
| ![Patient Information and Clinical History](screenshots/Picture7.png) | ![Nodule Review and Approval](screenshots/Picture8.png) |

| Generated PDF Radiology Report |
|---|
| ![PDF Radiology Report](screenshots/Picture9.png) |

### Administrator Interface

| Administrator Overview | AI and Patient Analytics | Physician Management |
|---|---|---|
| ![Administrator Overview](screenshots/Picture10.png) | ![Administrator Analytics](screenshots/Picture11.png) | ![Physician Management](screenshots/Picture12.png) |

| Scan Management | Global Patient Search | System Health Monitoring |
|---|---|---|
| ![Scan Management](screenshots/Picture13.png) | ![Global Patient Search](screenshots/Picture14.png) | ![System Health Monitoring](screenshots/Picture15.png) |

---

## Project Limitations

The project report identifies several limitations that should be considered when interpreting the results:

- **Dataset limitations:** The model was developed and evaluated using the public LUNA16 dataset.
- **Clinical validation:** No evaluation on real-world local hospital data was performed during the project.
- **Demographic generalization:** The dataset may not fully represent the demographic characteristics of Middle Eastern populations.
- **Scanner diversity:** Differences in CT scanner manufacturers and acquisition protocols may affect generalization.
- **Computational resources:** Limited GPU resources restricted extensive hyperparameter experimentation and larger-scale model training.
- **Decision thresholds:** Some inference thresholds were determined empirically and require more systematic optimization.
- **Input format:** The current CT upload workflow uses MetaImage files (`.mhd` and `.raw`).

---

## Future Improvements

Potential future development directions include:

- Expanding the training and validation datasets.
- Performing clinical validation using appropriately approved hospital data.
- Improving model architecture and optimizing inference thresholds.
- Supporting native DICOM files.
- Integrating with hospital PACS and HIS systems.
- Exploring federated learning across multiple healthcare institutions.
- Developing a mobile application for physicians.
- Further improving the AI model and preprocessing pipeline.

---

## Disclaimer

LungVision AI is an academic graduation project and a prototype for AI-assisted pulmonary nodule detection and physician review.

It is intended to support medical professionals, not replace them. AI-generated findings must be reviewed and interpreted by qualified physicians. The reported validation metrics do not establish clinical effectiveness, and the system must not be used as a standalone diagnostic tool.

The final clinical interpretation and diagnosis remain the responsibility of the treating physician.

---

## Project Team

Developed as a graduation project at **Zagazig University – Faculty of Computers and Informatics, Artificial Intelligence and Data Science Program (2025–2026).**

**Team Members:**

- Karim Ashraf Gouda
- Kirollos Magdy El-Nabil
- Ahmed Atef Attia
- Ashraf Hamada Mohamed

**Under the Supervision of:**

- Dr. Soaad Mohammad
- Eng. Yasmina El-Sayed

---

**LungVision AI — Bringing 3D Medical Image Analysis into an Integrated Physician-Centered Workflow.**
