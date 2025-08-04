# 🍷 Wine Quality Analysis & Modeling

This repository contains **Exploratory Data Analysis (EDA)**, **Clustering**, and **Machine Learning models** built on the popular UCI **Wine Quality** datasets (Red & White).

📌 The goal:  
Understand what drives wine quality ratings and build predictive models based on physicochemical properties.

---

## 🧱 Project Structure

│ explore.py # In-depth EDA and visualisations
│ task1.py # Classification models (Low/Medium/High)
│ task2.py # Regression models (Exact quality score)
│ task3.py # Clustering & silhouette analysis
│ task4.py # Dimensionality reduction (PCA, t-SNE)
│
├── winequality-red.csv
├── winequality-white.csv
└── figures/ # Plots & visualizations (auto-generated)

yaml
Copy
Edit

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/<YOUR_USERNAME>/<REPO_NAME>.git
cd <REPO_NAME>
2. (Recommended) Create a Virtual Environment
bash
Copy
Edit
python -m venv venv
# Activate:
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
3. Install Dependencies
bash
Copy
Edit
pip install -r requirements.txt
4. Run a Script (Example)
bash
Copy
Edit
python task1.py  # or explore.py, task2.py, etc.
📦 Requirements
All Python dependencies are listed in requirements.txt.
To update after changes:

bash
Copy
Edit
pip freeze > requirements.txt
📊 Dataset
The datasets (winequality-red.csv, winequality-white.csv) are included in this repo.
They originate from the UCI ML Repository – Wine Quality Dataset.

📈 Results & Visualizations
Generated plots (such as heatmaps, PCA, t-SNE, cluster visuals) are saved to the figures/ folder and referenced in the report or analysis scripts.

Here’s a sneak peek:

✅ Correlation Heatmaps

✅ Cluster Distributions

✅ Classification & Regression Reports

✅ PCA / t-SNE Wine Mapping

🪪 License
This project is licensed under the MIT License.
See the LICENSE file for details.

🙌 Acknowledgements
UCI Machine Learning Repository

Libraries: scikit-learn, xgboost, pandas, matplotlib, seaborn, imbalanced-learn
