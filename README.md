# Wine Quality Analysis & Modeling

This repository contains exploratory data analysis (EDA), clustering, and machine-learning models built on the popular UCI **Wine Quality** datasets (red & white).

The goal is to understand what drives wine quality ratings and to build models that can predict these ratings based on physicochemical properties.

---

## Project Structure

```
│   explore.py          # In-depth EDA and visualisations
│   task1.py            # Classification models (quality classes)
│   task2.py            # Regression models (exact quality score)
│   task3.py            # Clustering & silhouette analysis
│   task4.py            # Dimensionality reduction (PCA, t-SNE) & visualisation
│
├── winequality-red.csv
├── winequality-white.csv
└── figures/            # Generated plots (ignored by .gitignore)
```

Feel free to rename / reorganise as the project evolves.

---

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/<YOUR_USERNAME>/<REPO_NAME>.git
   cd <REPO_NAME>
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install the dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run a script** (example)
   ```bash
   python explore.py
   ```

---

## Requirements

The main Python libraries used are listed in `requirements.txt`. If you make changes or add new libraries, update the file with:

```bash
pip freeze > requirements.txt
```

---

## Data

The red and white wine datasets are included in the repository for convenience. They originate from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/wine+quality).

---

## Results & Visualisations

Key plots (elbow plot, cluster visualisations, regression results, etc.) are saved to `figures/` and referenced in the report / notebook.

---

## License

This project is released under the MIT License (see `LICENSE`).

---

## Acknowledgements

* UCI Machine Learning Repository — Wine Quality Data Set
* scikit-learn, pandas, seaborn, and the open-source community 