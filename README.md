<div align="center">

# 🛡️ AI-Based Cyber Threat Detection Framework

### Intelligent Network Intrusion Detection using Machine Learning & Streamlit

<p>

![Python](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=for-the-badge&logo=streamlit)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge&logo=scikitlearn)
![MIT License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![GitHub Last Commit](https://img.shields.io/github/last-commit/chauhanshrikant456-cmyk/AI-Based-Cyber-Threat-Detection-Framework?style=for-the-badge)
![GitHub Stars](https://img.shields.io/github/stars/chauhanshrikant456-cmyk/AI-Based-Cyber-Threat-Detection-Framework?style=for-the-badge)

</p>

### 🚀 IBM SkillsBuild Internship Project

*A modular Machine Learning framework for intelligent cyber threat detection using the CICIDS2017 dataset.*

</div>

---

# 📖 Project Overview

Cyber attacks are becoming increasingly sophisticated, making traditional rule-based security systems less effective against modern threats. This project presents an **AI-Based Cyber Threat Detection Framework** that leverages Machine Learning techniques to detect and classify malicious network traffic using the **CICIDS2017** intrusion detection dataset.

The framework implements a complete end-to-end machine learning workflow, beginning with raw network traffic preprocessing and progressing through feature engineering, model training, evaluation, explainability, and deployment through an interactive **Streamlit dashboard**.

Designed as an **IBM SkillsBuild Internship Project**, this repository demonstrates practical applications of Artificial Intelligence in cybersecurity while following modular software engineering practices.

---

# 🎯 Objectives

The primary goals of this project are:

- Develop an intelligent cyber threat detection system.
- Detect malicious network traffic using Machine Learning.
- Compare multiple classification algorithms.
- Improve model transparency using Explainable AI (SHAP).
- Provide an interactive dashboard for predictions and analysis.
- Demonstrate an end-to-end AI workflow suitable for research and academic use.

---

# ✨ Key Features

- 🛡️ Intelligent Cyber Threat Detection
- 🤖 Multiple Machine Learning Models
- 📊 Exploratory Data Analysis (EDA)
- ⚙️ Automated Data Preprocessing
- 📈 Feature Engineering Pipeline
- 🧠 Explainable AI with SHAP
- 🌐 Interactive Streamlit Dashboard
- 🧪 Automated Testing with Pytest
- 🔄 GitHub Actions CI/CD Workflow
- 📂 Modular and Scalable Project Structure

---

# 🌟 Project Highlights

| Feature | Description |
|---------|-------------|
| 🛡️ Domain | Cyber Security |
| 🤖 AI | Machine Learning Classification |
| 📊 Dataset | CICIDS2017 |
| 🌐 Interface | Streamlit Dashboard |
| 🧠 Explainability | SHAP |
| ⚙️ Testing | Pytest |
| 🔄 CI/CD | GitHub Actions |
| 📜 License | MIT |

---

# 🛠️ Technology Stack

| Category | Technologies |
|-----------|--------------|
| Programming Language | Python 3 |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Explainable AI | SHAP |
| Dashboard | Streamlit |
| Testing | Pytest |
| Version Control | Git & GitHub |

---

# 📑 Table of Contents

- 📖 Project Overview
- 🎯 Objectives
- ✨ Key Features
- 🛠️ Technology Stack
- 🏗️ System Architecture
- 🔄 Project Workflow
- 📂 Repository Structure
- 📊 Dataset
- 🤖 Machine Learning Models
- 📈 Results
- ⚙️ Installation
- ▶️ Usage
- 🧪 Testing
- 🌐 Deployment
- 📸 Screenshots
- 🛣️ Roadmap
- 🤝 Contributing
- 📜 License
- 👨‍💻 Author

---

> ⭐ **If you find this project useful, please consider giving it a Star on GitHub. It helps others discover the project and supports future development.**
---

# 🏗️ System Architecture

The framework follows a modular architecture where each component is responsible for a specific stage of the machine learning pipeline. This design improves maintainability, scalability, and code reusability.

```mermaid
flowchart TD

A[CICIDS2017 Dataset] --> B[Data Loading]

B --> C[Data Preprocessing]

C --> D[Feature Engineering]

D --> E[Train-Test Split]

E --> F1[Random Forest]

E --> F2[XGBoost]

E --> F3[LightGBM]

E --> F4[Decision Tree]

E --> F5[Logistic Regression]

E --> F6[Support Vector Machine]

E --> F7[KNN]

F1 --> G[Model Evaluation]

F2 --> G

F3 --> G

F4 --> G

F5 --> G

F6 --> G

F7 --> G

G --> H[SHAP Explainability]

H --> I[Prediction Engine]

I --> J[Streamlit Dashboard]
```

---

# 🔄 Project Workflow

```mermaid
graph LR

A[Raw Dataset]

--> B[Cleaning]

--> C[Preprocessing]

--> D[Feature Engineering]

--> E[Training]

--> F[Evaluation]

--> G[Prediction]

--> H[Dashboard]
```

---

# 📂 Repository Structure

```text
AI-Based-Cyber-Threat-Detection-Framework
│
├── .github/
│   └── workflows/
│
├── app/
│   ├── app.py
│   ├── pages/
│   └── assets/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample/
│
├── notebooks/
│
├── reports/
│
├── presentation/
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── predict.py
│   ├── explainability.py
│   ├── visualization.py
│   └── utils.py
│
├── tests/
│
├── requirements.txt
│
├── LICENSE
│
└── README.md
```

---

# 📊 Dataset

## CICIDS2017

This framework is developed using the **Canadian Institute for Cybersecurity Intrusion Detection System 2017 (CICIDS2017)** dataset.

The dataset contains both **benign network traffic** and **multiple categories of cyber attacks**, making it one of the most widely used benchmark datasets for intrusion detection research.

### Attack Categories

- DDoS
- DoS
- Port Scan
- Botnet
- Brute Force
- Web Attack
- Infiltration
- Heartbleed
- FTP-Patator
- SSH-Patator
- Benign Traffic

---

# 📥 Data Pipeline

```text
Raw CSV Files
       │
       ▼
Data Cleaning
       │
       ▼
Missing Value Handling
       │
       ▼
Encoding
       │
       ▼
Scaling
       │
       ▼
Feature Engineering
       │
       ▼
Processed Dataset
```

---

# ⚙️ Data Preprocessing

The preprocessing module performs the following operations:

- Removal of duplicate records
- Handling missing values
- Infinite value replacement
- Label encoding
- Feature scaling
- Data normalization
- Feature selection
- Dataset balancing

---

# 🔍 Exploratory Data Analysis

The project includes multiple visual analyses such as:

- Dataset Summary
- Attack Distribution
- Correlation Heatmap
- Feature Distribution
- Missing Value Analysis
- Statistical Summary
- Outlier Detection
- Feature Relationships

---

# 🎯 Feature Engineering

The framework automatically performs:

- Label Encoding
- Feature Scaling
- Feature Selection
- Data Transformation
- Important Feature Identification
- SHAP Feature Analysis

---

# 🎖️ Design Principles

This project is designed with the following software engineering principles:

- Modular Architecture
- Reusable Components
- Clean Code
- Separation of Concerns
- Scalability
- Maintainability
- Explainability
- Reproducibility

---
---

# 🤖 Machine Learning Models

The framework evaluates multiple supervised Machine Learning algorithms to identify the most effective model for cyber threat detection.

| Model | Purpose | Advantages |
|--------|---------|------------|
| 🌲 Random Forest | Ensemble Classification | High accuracy, robust against overfitting |
| 🌳 Decision Tree | Tree-based Classification | Easy to interpret |
| 🚀 XGBoost | Gradient Boosting | Excellent performance on tabular data |
| ⚡ LightGBM | Gradient Boosting | Fast training with low memory usage |
| 📈 Logistic Regression | Linear Classification | Strong baseline model |
| 🎯 Support Vector Machine (SVM) | Margin-based Classification | Effective in high-dimensional spaces |
| 👥 K-Nearest Neighbors (KNN) | Instance-based Learning | Simple and effective for local patterns |

---

# 🔬 Machine Learning Pipeline

```mermaid
flowchart LR

A[Preprocessed Dataset]

--> B[Feature Engineering]

--> C[Train/Test Split]

--> D[Model Training]

--> E[Hyperparameter Tuning]

--> F[Model Evaluation]

--> G[Best Model Selection]

--> H[Prediction]

--> I[Streamlit Dashboard]
```

---

# 📊 Model Evaluation

Each model is evaluated using standard classification metrics.

## Evaluation Metrics

| Metric | Description |
|---------|-------------|
| Accuracy | Overall prediction correctness |
| Precision | Correct positive predictions |
| Recall | Ability to detect attacks |
| F1 Score | Balance between Precision and Recall |
| ROC-AUC | Classification capability |
| Confusion Matrix | Detailed prediction analysis |

---

# 📈 Model Performance

> Replace the values below with your actual results after training.

| Model | Accuracy | Precision | Recall | F1 Score |
|--------|:--------:|:---------:|:------:|:--------:|
| Random Forest | -- | -- | -- | -- |
| XGBoost | -- | -- | -- | -- |
| LightGBM | -- | -- | -- | -- |
| Decision Tree | -- | -- | -- | -- |
| Logistic Regression | -- | -- | -- | -- |
| SVM | -- | -- | -- | -- |
| KNN | -- | -- | -- | -- |

---

# 🧠 Explainable AI (SHAP)

To improve model transparency, the framework integrates **SHAP (SHapley Additive exPlanations)**.

SHAP helps explain:

- Feature importance
- Individual predictions
- Global model behavior
- Local prediction explanations
- Model transparency

### SHAP Visualizations

- Summary Plot
- Bar Plot
- Waterfall Plot
- Force Plot
- Dependence Plot

---

# 📊 Feature Importance

The framework identifies the most influential network traffic features.

Typical important features include:

- Flow Duration
- Total Forward Packets
- Total Backward Packets
- Flow Bytes/s
- Flow Packets/s
- Packet Length Mean
- Destination Port
- Source Port
- Protocol
- Active Mean

---

# 🎯 Prediction Pipeline

```mermaid
flowchart TD

A[New Network Traffic]

--> B[Preprocessing]

--> C[Feature Engineering]

--> D[Load Trained Model]

--> E[Prediction]

--> F[Threat Classification]

--> G[Display Result in Dashboard]
```

---

# 📋 Output Labels

The framework classifies traffic into categories such as:

- Benign
- DDoS
- DoS
- Port Scan
- Botnet
- Brute Force
- Web Attack
- Infiltration
- Heartbleed
- FTP-Patator
- SSH-Patator

---

# 🏆 Key Achievements

✅ End-to-End Machine Learning Pipeline

✅ Intelligent Cyber Threat Detection

✅ Interactive Streamlit Dashboard

✅ Explainable AI using SHAP

✅ Modular Software Architecture

✅ Automated Testing

✅ GitHub Actions Integration

✅ IBM SkillsBuild Internship Project

---

# 📌 Why This Framework?

This project demonstrates how Artificial Intelligence can strengthen cybersecurity by:

- Detecting attacks automatically
- Reducing manual analysis
- Improving detection speed
- Enhancing decision-making
- Providing explainable predictions
- Supporting future real-time deployment

---
---

# ⚙️ Installation

Follow the steps below to set up the project on your local machine.

## Prerequisites

Before installing, ensure you have:

- Python 3.10 or later
- Git
- pip
- Visual Studio Code (Recommended)

Verify your installation:

```bash
python --version
git --version
pip --version
```

---

## Clone the Repository

```bash
git clone https://github.com/chauhanshrikant456-cmyk/AI-Based-Cyber-Threat-Detection-Framework.git
```

Move into the project directory:

```bash
cd AI-Based-Cyber-Threat-Detection-Framework
```

---

## Create a Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate the environment:

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

## Step 1 — Preprocess the Dataset

```bash
python run_preprocessing.py
```

---

## Step 2 — Train Machine Learning Models

```bash
python src/train_model.py
```

---

## Step 3 — Evaluate the Models

```bash
python src/evaluate_model.py
```

---

## Step 4 — Launch the Streamlit Dashboard

```bash
streamlit run app/app.py
```

After launching, open your browser and visit:

```
http://localhost:8501
```

---

# 🌐 Streamlit Dashboard

The application provides an easy-to-use interface with multiple pages.

| Page | Description |
|------|-------------|
| 🏠 Home | Project introduction and overview |
| 📂 Dataset | Dataset information |
| 📊 EDA | Exploratory Data Analysis |
| 📈 Feature Importance | SHAP feature importance |
| 🤖 Prediction | Predict cyber threats |
| 📉 Model Comparison | Compare ML models |
| ℹ️ About | Project information |

---

# 📸 Dashboard Preview

> Replace the image paths below with screenshots from your application.

## 🏠 Home Page

```markdown
![Home](screenshots/home.png)
```

---

## 📊 Dataset Page

```markdown
![Dataset](screenshots/dataset.png)
```

---

## 📈 EDA Page

```markdown
![EDA](screenshots/eda.png)
```

---

## 🤖 Prediction Page

```markdown
![Prediction](screenshots/prediction.png)
```

---

## 📉 Model Comparison

```markdown
![Model Comparison](screenshots/model_comparison.png)
```

---

## 🧠 Feature Importance

```markdown
![Feature Importance](screenshots/feature_importance.png)
```

---

# 🧪 Running Tests

Run all unit tests:

```bash
pytest
```

Run a specific test:

```bash
pytest tests/test_predict.py
```

Generate detailed output:

```bash
pytest -v
```

---

# 📦 Project Dependencies

Major Python libraries used in this project:

| Library | Purpose |
|----------|----------|
| Pandas | Data Processing |
| NumPy | Numerical Computing |
| Scikit-learn | Machine Learning |
| Streamlit | Dashboard |
| Matplotlib | Visualization |
| SHAP | Explainable AI |
| Pytest | Testing |
| Joblib | Model Serialization |

---

# 📁 Expected Project Outputs

During execution, the project generates:

```text
outputs/
│
├── trained_models/
├── evaluation_reports/
├── prediction_results/
├── shap_plots/
├── confusion_matrix/
├── logs/
└── model_metrics/
```

---

# 🚀 Deployment

The project can be deployed on:

- Streamlit Community Cloud
- Render
- Hugging Face Spaces
- Docker
- Microsoft Azure
- AWS EC2
- Google Cloud Platform

---

## Deploy on Streamlit Community Cloud

1. Push the project to GitHub.
2. Sign in to Streamlit Community Cloud.
3. Click **New App**.
4. Select your GitHub repository.
5. Set the main file to:

```text
app/app.py
```

6. Click **Deploy**.

---

# 🛠 Troubleshooting

### ModuleNotFoundError

```bash
pip install -r requirements.txt
```

---

### Streamlit Command Not Found

```bash
pip install streamlit
```

---

### Virtual Environment Problems

Deactivate:

```bash
deactivate
```

Reactivate (Windows):

```bash
venv\Scripts\activate
```

---

### Dataset Not Found

Make sure the raw dataset is placed inside:

```text
data/raw/
```

before running preprocessing.

---

# 💡 Best Practices

- Use a virtual environment.
- Keep dependencies updated.
- Run tests before pushing changes.
- Write meaningful commit messages.
- Keep large datasets out of Git.
- Update the README when adding new features.

---
---

# 📊 Project Results

The AI-Based Cyber Threat Detection Framework demonstrates how machine learning can be applied to network intrusion detection through a complete end-to-end pipeline.

### Achievements

- ✅ Successfully preprocesses large network traffic datasets
- ✅ Performs feature engineering for improved model performance
- ✅ Trains and evaluates multiple machine learning algorithms
- ✅ Provides explainable predictions using SHAP
- ✅ Offers an interactive Streamlit dashboard
- ✅ Includes automated testing and CI/CD workflow
- ✅ Demonstrates modular software engineering practices

> **Note:** Replace the performance metrics section with your actual evaluation results after completing model training.

---

# 🌍 Real-World Applications

This framework can be adapted for:

- 🛡️ Intrusion Detection Systems (IDS)
- 🌐 Enterprise Network Monitoring
- 📡 Security Operations Centers (SOC)
- 🔍 Threat Hunting
- ☁️ Cloud Security Monitoring
- 🧠 AI-Based Cyber Defense
- 🎓 Academic Research
- 📚 Machine Learning Education

---

# 🛣️ Future Roadmap

The following enhancements are planned for future releases:

- 🔹 Deep Learning Models (CNN, LSTM)
- 🔹 Real-Time Network Packet Capture
- 🔹 REST API Integration
- 🔹 Docker Container Support
- 🔹 Kubernetes Deployment
- 🔹 Cloud Deployment (AWS, Azure, GCP)
- 🔹 Email & SMS Alert System
- 🔹 User Authentication
- 🔹 Live Threat Monitoring Dashboard
- 🔹 Threat Intelligence Feed Integration

---

# 🤝 Contributing

Contributions are welcome!

If you would like to contribute:

1. Fork the repository.
2. Create a new branch.

```bash
git checkout -b feature/your-feature
```

3. Commit your changes.

```bash
git commit -m "Add your feature"
```

4. Push your branch.

```bash
git push origin feature/your-feature
```

5. Open a Pull Request.

Please ensure that:
- Code follows the existing structure.
- New functionality is documented.
- Existing tests continue to pass.

---

# 🐛 Reporting Issues

If you encounter a bug or have a feature request:

- Search existing GitHub Issues first.
- Open a new issue with:
  - A clear title
  - Steps to reproduce
  - Expected behavior
  - Screenshots (if applicable)

---

# 📜 License

This project is licensed under the **MIT License**.

You are free to use, modify, and distribute this software under the terms of the MIT License.

See the `LICENSE` file for complete details.

---

# 🙏 Acknowledgements

Special thanks to:

- IBM SkillsBuild
- United College of Engineering & Research
- Canadian Institute for Cybersecurity (CIC)
- Streamlit Community
- Scikit-learn Developers
- Python Open Source Community

---

# 👨‍💻 Author

## Shrikant Chauhan

**B.Tech – Computer Science & Engineering**

United College of Engineering & Research

IBM SkillsBuild Internship Project

### 📬 Connect

- **GitHub:** https://github.com/chauhanshrikant456-cmyk
- **Email:** chauhanshrikant456@gmail.com
- **LinkedIn:** *(Add your LinkedIn profile URL here)*

---

# ⭐ Support

If you found this repository useful:

⭐ Star the repository

🍴 Fork the repository

📢 Share it with others

💬 Provide feedback through GitHub Issues

---

# 📈 Repository Status

| Component | Status |
|-----------|:------:|
| Documentation | ✅ Complete |
| Machine Learning Pipeline | ✅ Complete |
| Streamlit Dashboard | ✅ Complete |
| Unit Testing | ✅ Complete |
| GitHub Actions | ✅ Complete |
| MIT License | ✅ Included |
| IBM Internship Project | ✅ Ready |

---

<div align="center">

## 🚀 Thank You for Visiting!

**AI-Based Cyber Threat Detection Framework**

Built with ❤️ using **Python**, **Machine Learning**, **Streamlit**, and **Cyber Security** concepts.

⭐ **If this project helped you, please consider giving it a Star on GitHub!**

</div>