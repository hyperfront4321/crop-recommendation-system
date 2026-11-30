# Crop Recommendation System Using Machine Learning

An educational machine-learning project that predicts a crop label from seven agricultural/environmental inputs:

- Nitrogen (N), Phosphorus (P), Potassium (K)
- Temperature, Humidity, Soil pH, Rainfall

The project trains and compares Decision Tree, Random Forest, K-Nearest Neighbors, Support Vector Machine, and Gaussian Naive Bayes classifiers. It selects a model using stratified cross-validation on the training split, then reports final metrics on a held-out test split.

> **Important:** This is an academic demonstration trained on a public sample dataset. Its output is not a guaranteed agronomic recommendation. Real crop decisions also depend on location, season, irrigation, soil testing, seed variety, market conditions, and local agricultural expertise.

## Project structure

```text
crop_recommendation_project/
├── app.py
├── train_model.py
├── download_dataset.py
├── requirements.txt
├── public/
│   └── style.css
├── .gitignore
├── data/
│   └── README.md
├── models/                 # generated after training
├── reports/                # generated after training
├── templates/
│   └── index.html
└── static/
    └── style.css
```

## 1. Setup on Windows

Install Python 3.11 or 3.12 from https://www.python.org/downloads/ and tick **Add Python to PATH** during installation. Install VS Code if desired: https://code.visualstudio.com/.

Open this project folder in VS Code. Open Terminal > New Terminal and run:

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py` is not recognized, try `python` instead.

## 2. Get the dataset

Run:

```bash
python download_dataset.py
```

This downloads the public `Crop_recommendation.csv` file into `data/`. The dataset contains 2,200 examples and eight columns (seven features plus the crop label). Source file: https://github.com/PAIshanMadusha/crop-recommendation-model/blob/main/dataset/Crop_recommendation.csv

If the automatic download fails, open the source link, use GitHub's **Raw** or **Download raw file** option, and save the file as:

```text
data/Crop_recommendation.csv
```

Do not rename the columns.

## 3. Train and evaluate the model

```bash
python train_model.py
```

The script will:
1. Load and validate the dataset.
2. Check missing/duplicate values and print basic dataset information.
3. Split data into training and testing sets using stratification.
4. Compare five classification algorithms using 5-fold cross-validation on the training set (macro F1).
5. Fit the selected model and evaluate it once on the held-out test set.
6. Save the model and evaluation artifacts.

Generated files:
- `models/crop_model.pkl` — fitted scikit-learn pipeline
- `models/model_metadata.json` — selected model and feature names
- `reports/model_comparison.csv` — cross-validation and test metrics
- `reports/classification_report.txt`
- `reports/confusion_matrix.png`
- `reports/feature_importance.png` (when supported)

The exact scores are calculated on your run. Do not copy invented accuracy numbers into your report.

## 4. Run the website locally

After training:

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser. Enter the seven values and submit to see the predicted crop and the model's top three class scores.

## 5. Deploy to Vercel (optional)

Vercel supports Flask/Python functions, but deployment depends on current platform limits and dependency compatibility. The trained model and scikit-learn dependencies must fit the function bundle limit. For a quick classroom demonstration, test locally first.

1. Create a GitHub repository and upload this project (do not upload `.venv/`).
2. Ensure `models/crop_model.pkl` and `models/model_metadata.json` are included after training.
3. Import the repository into Vercel and deploy. Vercel should automatically detect the root-level Flask `app` instance; the stylesheet is in `public/`.
4. Test the deployed URL on a second device and test a valid input.

If the deployment build fails because of Python/scikit-learn dependency size or runtime compatibility, use the local website for demonstration rather than claiming the deployment works. Keep the model and dataset provenance in your submission.

## 6. How to explain the project

**Input:** Seven soil and environmental parameters.

**Data preprocessing:** Validate the dataset, remove exact duplicate rows, and check missing values. Numerical values are passed to the classifiers; scaling is included in the KNN and SVM pipelines because distance/margin-based algorithms are scale-sensitive.

**Training:** The dataset is split into training and testing portions. Candidate algorithms are compared using stratified 5-fold cross-validation on training data.

**Model selection:** The algorithm with the highest mean cross-validation macro F1-score is selected.

**Evaluation:** The selected model is evaluated on the held-out test set using accuracy, precision, recall, F1-score, and a confusion matrix.

**Prediction:** The saved model receives new values in the same feature order and returns one crop label.

## References

- Scikit-learn documentation: https://scikit-learn.org/stable/
- Pandas documentation: https://pandas.pydata.org/docs/
- NumPy documentation: https://numpy.org/doc/
- Matplotlib documentation: https://matplotlib.org/stable/
- Flask documentation: https://flask.palletsprojects.com/
- Dataset file: https://github.com/PAIshanMadusha/crop-recommendation-model/blob/main/dataset/Crop_recommendation.csv
- Vercel Flask guide: https://vercel.com/kb/guide/ship-a-flask-app-on-vercel
