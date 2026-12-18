# EcoSort-AI
EcoSort AI is an AI-powered e-waste classification and recycling platform that uses a MobileNetV2 deep learning model to identify electronic waste and promote sustainable recycling through smart classification, recycling guidance, pickup scheduling, recycler mapping, and digital recycling certificates.
# 🌱 EcoSort AI – AI-Powered E-Waste Classification & Recycling Platform

**Making Electronic Waste Management Smarter, Easier, and More Sustainable with Artificial Intelligence.**

EcoSort AI is an AI-powered e-waste classification and recycling platform designed to promote responsible electronic waste management. It uses a deep learning model based on **MobileNetV2** to identify different categories of electronic waste from uploaded images and provides useful recycling-related services through an interactive web application.

The platform combines Artificial Intelligence, Deep Learning, Image Processing, and Web Development to make e-waste identification and recycling more accessible.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [Key Features](#-key-features)
- [Supported E-Waste Categories](#-supported-e-waste-categories)
- [Technology Stack](#-technology-stack)
- [AI Model and Performance](#-ai-model-and-performance)
- [System Workflow](#-system-workflow)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [How to Run](#-how-to-run)
- [Application Modules](#-application-modules)
- [Target Audience](#-target-audience)
- [Advantages](#-advantages)
- [Future Enhancements](#-future-enhancements)
- [Limitations](#-limitations)
- [Dataset and References](#-dataset-and-references)
- [Contributing](#-contributing)
- [License](#-license)
- [Contact](#-contact)

---

## 🌍 Project Overview

Electronic waste (e-waste) is one of the growing environmental challenges worldwide. Improper disposal of electronic devices can cause environmental pollution and waste valuable recyclable materials.

EcoSort AI aims to address this problem by providing an intelligent platform that can recognize electronic waste through image classification.

Users can upload an image of electronic waste, and the AI model analyzes the image to predict its category. The application also provides additional features to support recycling awareness and waste management.

**Our Vision:** To encourage smarter electronic waste management through accessible AI-powered technology.

---

## ⚠️ Problem Statement

Traditional e-waste identification and segregation can be challenging because:

- Different electronic waste materials require different recycling processes.
- Users may not know how to categorize electronic waste.
- Awareness about proper e-waste disposal is limited.
- Finding suitable recycling facilities can be difficult.
- Manual classification can require additional time and effort.

EcoSort AI addresses these challenges by introducing an AI-based classification system combined with digital recycling support features.

---

## 🎯 Project Objectives

1. Develop an AI-powered electronic waste classification system.
2. Identify different e-waste categories using image recognition.
3. Reduce the effort required for initial waste identification.
4. Promote awareness about responsible electronic waste disposal.
5. Provide recycling-related information through an integrated platform.
6. Offer convenient features such as pickup scheduling and recycler location information.
7. Encourage sustainable environmental practices through technology.

---

## ✨ Key Features

### 1. AI-Based E-Waste Classification
- Upload an electronic waste image.
- Analyze the image using a trained MobileNetV2 model.
- Predict the corresponding e-waste category.
- Display the predicted class and confidence score.

### 2. User Authentication
- Login interface.
- User profile management.
- Personalized application experience.

### 3. Interactive Dashboard
- Centralized application navigation.
- Access to major application modules.
- User-friendly interface.

### 4. AI Recycling Chatbot
- Provides information about electronic waste.
- Answers recycling-related questions using a local knowledge base.
- Works without requiring an external AI API.

### 5. Classification History
- Maintains previous classification records.
- Helps users review classification activity.

### 6. Pickup Scheduling
- Allows users to submit e-waste pickup requests.
- Supports convenient collection planning.

### 7. Recycler Location Map
- Provides a map-based recycling location feature.
- Helps users explore recycling facilities.

### 8. Scrap Price Information
- Provides e-waste scrap price information.
- Helps users understand the potential recycling value of electronic waste.

### 9. Digital Recycling Certificates
- Generates downloadable PDF recycling certificates.
- Uses ReportLab for certificate generation.

### 10. Settings and Customization
- User profile settings.
- Application theme preferences.
- Language and mobile number settings.

---

## ♻️ Supported E-Waste Categories

EcoSort AI currently supports seven electronic waste categories.

| Category | Description |
|---|---|
| Battery | Used electronic batteries |
| Cable | Electronic and electrical cables |
| Keyboard | Computer keyboards |
| Laptop | Laptop computers |
| Mobile | Mobile phones |
| Mouse | Computer mice |
| PCB | Printed Circuit Boards |

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network model development |
| MobileNetV2 | Image classification architecture |
| Streamlit | Web application development |
| NumPy | Numerical operations |
| Pillow | Image processing |
| SQLite | Local database management |
| ReportLab | PDF certificate generation |
| HTML | Welcome page structure |
| CSS | Interface styling |
| Git | Version control |
| GitHub | Source code hosting |

---

## 🤖 AI Model and Performance

EcoSort AI uses **MobileNetV2**, a lightweight convolutional neural network architecture suitable for image classification tasks.

### Model Configuration

| Parameter | Value |
|---|---|
| Model Architecture | MobileNetV2 |
| Framework | TensorFlow / Keras |
| TensorFlow Version | 2.22.0 |
| Input Image Size | 160 × 160 |
| Batch Size | 16 |
| Training Epochs | 8 |
| Number of Classes | 7 |
| Dataset | E-Tadweer Image Dataset (ETID) |

### Dataset Information

The project uses the E-Tadweer Image Dataset (ETID).

| Category | Number of Images |
|---|---:|
| Battery | 2,904 |
| Cable | 366 |
| Keyboard | 1,368 |
| Laptop | 1,056 |
| Mobile | 2,246 |
| Mouse | 2,196 |
| PCB | 2,402 |
| **Total** | **12,538** |

### Model Evaluation

**Reported test accuracy: 95.55%**

The model was evaluated on a separate test set of 944 images.

The evaluation included:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

*Note: These results represent the project's reported test-set evaluation and do not guarantee the same accuracy for every real-world image.*

---

## 🔄 System Workflow

The application follows this general workflow:

1. User opens the EcoSort AI application.
2. User logs into the platform.
3. User navigates to the AI Classification module.
4. User uploads an e-waste image.
5. The image is processed and prepared for prediction.
6. The trained MobileNetV2 model analyzes the image.
7. The system predicts one of the seven supported categories.
8. The predicted category and confidence score are displayed.
9. Users can explore additional recycling-related features.

---

## 📁 Project Structure

The main project structure is organized as follows:

```text
EcoSort-AI/
│
├── app.py
├── chatbot_knowledge.py
├── prototype_data.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   ├── ai_recycling.png
│   ├── ewaste_collection.png
│   └── welcome_page.png
│
├── data/
│   └── Application database files
│
├── model/
│   ├── best_e_waste_model.keras
│   ├── e_waste_mobilenetv2.keras
│   ├── class_names.json
│   └── confusion_matrix.png
│
├── web/
│   └── welcome.html
│
├── train_model.py
├── evaluate_model.py
├── inspect_dataset.py
├── prepare_dataset.py
├── preview_dataset.py
└── test_predictions.py
```

*This is an indicative structure. Include only files and folders actually present in your published repository.*

---

## 💻 Installation and Setup

Follow these steps to run EcoSort AI locally.

### Prerequisites

Install the following:

- Python 3.10 or a compatible version supported by your dependencies.
- Git.
- Visual Studio Code (recommended).
- Internet connection for initial package installation.

### Step 1: Clone the Repository

Open PowerShell or the VS Code terminal:

```bash
git clone https://github.com/YOUR-USERNAME/EcoSort-AI.git
```

### Step 2: Navigate to the Project Directory

```bash
cd EcoSort-AI
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Verify Model Files

Make sure the required model files are available inside the `model/` directory.

The application expects the trained model at the path configured in `app.py`.

### Step 7: Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

---

## 📱 Application Modules

| Module | Functionality |
|---|---|
| Welcome Page | Introduces the EcoSort AI platform |
| Login | User access interface |
| Dashboard | Main application overview |
| AI Classification | AI-powered e-waste identification |
| History | Previous classification records |
| Recycling | Recycling-related information |
| Chatbot | Answers recycling-related questions |
| Settings | User and application preferences |
| Certificate | Generates PDF recycling certificates |

---

## 👥 Target Audience

EcoSort AI is designed for:

- Individuals who want to identify electronic waste.
- Students and educational institutions.
- Environmental awareness organizations.
- E-waste collection initiatives.
- Recycling and waste management organizations.
- Users interested in sustainable technology.

---

## 🌟 Advantages

- AI-powered electronic waste identification.
- Supports seven e-waste categories.
- Simple and interactive web interface.
- Integrated recycling-related features.
- Local knowledge-base chatbot.
- Digital PDF certificate generation.
- Combines AI technology with environmental awareness.
- Designed as an expandable prototype for future development.

---

## 🚀 Future Enhancements

The following improvements can be considered in future versions:

1. Expand the classification system to support additional e-waste categories.
2. Improve model performance using larger and more diverse datasets.
3. Integrate real-time recycler information.
4. Introduce verified recycler registration.
5. Add live and location-specific scrap price integration.
6. Implement advanced pickup tracking.
7. Add multilingual chatbot support.
8. Develop a mobile application.
9. Introduce advanced analytics and recycling statistics.
10. Explore IoT integration for smart waste collection.

---

## ⚙️ Limitations

- Classification is limited to the seven trained categories.
- Prediction quality depends on image quality and similarity to the training dataset.
- The application is currently a prototype.
- Some recycling services may use demonstration or locally stored information rather than live external data.
- Model predictions should be treated as an initial identification aid, not as professional material-safety or recycling certification.

---

## 📚 Dataset and References

### Dataset
- E-Tadweer Image Dataset (ETID): Used for training and evaluating the e-waste classification model.
- Dataset source: Add the original dataset publication or download URL here after verifying its details and license.

### Technical References
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Documentation](https://keras.io/)
- [MobileNetV2 Research Paper](https://arxiv.org/abs/1801.04381)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Python Documentation](https://docs.python.org/3/)
- [ReportLab Documentation](https://docs.reportlab.com/)

---

## 🤝 Contributing

Contributions and suggestions are welcome.

To contribute:

1. Fork this repository.
2. Create a new feature branch.
3. Make your changes.
4. Test your changes.
5. Submit a pull request.

Please ensure that new features do not expose private user data or application credentials.

---

## 📄 License

This project is developed for educational and academic purposes.

A specific open-source license has not yet been selected. Please check the repository's license information before reusing or distributing the code.

---

## 📬 Contact

**Project Name:** EcoSort AI  
**Developer:** Riya Patel  
**GitHub:** [PatelRiya08](https://github.com/PatelRiya08)

---

### 🌱 EcoSort AI

**Classify Smart. Recycle Responsibly. Build a Greener Future.**

*Technology for a cleaner and more sustainable tomorrow.*
