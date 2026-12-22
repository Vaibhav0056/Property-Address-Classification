<h1 align="center">Property Address Classification | Real Estate Intelligence</h1>

<hr>

<p align="center"><strong>Machine learning for classifying unstructured Indian property addresses</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Transformers-DistilBERT-FFD21E" alt="Hugging Face Transformers and DistilBERT">
  <img src="https://img.shields.io/badge/Macro%20F1-0.897-6f42c1" alt="Best macro F1: 0.897">
</p>

<p align="center"><em>Turning messy property addresses into reliable property categories.</em></p>

<p align="center">
  <a href="#project-overview">Overview</a> ·
  <a href="#results">Results</a> ·
  <a href="#approach">Approach</a> ·
  <a href="#quick-start">Quickstart</a> ·
  <a href="#train-the-models">Training</a> ·
  <a href="#data-and-evaluation">Evaluation</a>
</p>

This project compares traditional machine learning and neural text models for classifying noisy property address descriptions. It includes a complete training notebook, saved model artifacts, evaluation plots, and a script for inference and test-set evaluation.

**Best test result:** DistilBERT — **91.27% accuracy** and **0.897 macro F1** across five classes.

## Project overview

Given an address such as `Flat No 301, 3rd Floor, A-Wing, Sunshine CHS, Kothrud, Pune`, the pipeline predicts one of these labels:

| Label | Description |
| --- | --- |
| `commercial unit` | Shops, offices, showrooms, and similar commercial premises |
| `flat` | Flats and apartments in residential buildings or societies |
| `houseorplot` | Independent houses, plots, villas, and bungalows |
| `landparcel` | Agricultural, vacant, or otherwise undeveloped land |
| `others` | Ambiguous, incomplete, or unmatched entries |

## Results

The models were evaluated on the same stratified test split of 2,360 examples. Macro F1 is the primary comparison metric because it gives each class equal weight despite class imbalance.

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| **DistilBERT** | **0.913** | **0.897** |
| BiLSTM + Attention | 0.903 | 0.889 |
| Linear SVM | 0.895 | 0.877 |
| Random Forest | 0.889 | 0.870 |
| Gradient Boosting | 0.883 | 0.868 |
| XGBoost | 0.883 | 0.866 |
| Logistic Regression | 0.879 | 0.863 |
| Multinomial Naive Bayes | 0.816 | 0.791 |

Values are rounded to three decimal places from `saved_models/model_comparison.csv`. The plots below show the model comparison, confusion matrices, and neural-model training curves.

### Model comparison

![Macro F1 comparison across all eight models](Images/comparison.png)

### Traditional machine learning confusion matrices

![Confusion matrices for six TF-IDF machine learning models](Images/ml_confusion_matrices.png)

### BiLSTM with attention

![BiLSTM confusion matrix](Images/bilstm_confusion_matrix.png)

![BiLSTM training and validation loss and accuracy](Images/bilstm_curves.png)

### DistilBERT

![DistilBERT confusion matrix](Images/distilbert_confusion_matrix.png)

![DistilBERT training and validation loss and accuracy](Images/distilbert_curves.png)

## Approach

The pipeline cleans inconsistent address text, including embedded whitespace, common abbreviations, special characters, and API error strings. It preserves slashes and hyphens because they can carry meaning in unit and plot identifiers.

Three families of models are compared:

1. **TF-IDF classifiers:** Logistic Regression, calibrated Linear SVM, Multinomial Naive Bayes, Random Forest, Gradient Boosting, and XGBoost. Word n-grams (1–3) capture both individual terms and address phrases.
2. **BiLSTM with self-attention:** A bidirectional recurrent model that learns useful token patterns from the address sequence.
3. **DistilBERT:** `distilbert-base-uncased` fine-tuned for the five-class task.

The full methodology and preprocessing details are in [`approach.txt`](approach.txt); the training workflow is in [`property_address_classifier.ipynb`](property_address_classifier.ipynb).

## Repository structure

```text
.
├── Images/                         # Comparison, confusion matrix, and training plots
├── saved_models/                   # Trained model and preprocessing artifacts
├── approach.txt                    # Methodology notes
├── property_address_classifier.ipynb  # End-to-end training notebook
├── reproduce_results.py            # Inference and test-set evaluation CLI
├── task_dataset - dataset.csv      # Dataset used by the notebook and evaluation script
└── README.md
```

## Quick start

Install the packages used by the inference and evaluation script:

```bash
pip install numpy pandas scikit-learn joblib torch transformers xgboost
```

Run sample predictions with the saved TF-IDF model:

```bash
python reproduce_results.py
```

Predict a single address:

```bash
python reproduce_results.py --address "Flat No 301, A-Wing, Sunshine CHS, Pune"
```

Choose a model explicitly:

```bash
python reproduce_results.py --model ml
python reproduce_results.py --model bilstm
python reproduce_results.py --model distilbert
```

Evaluate a saved model on the full test split (requires the CSV dataset in the repository root):

```bash
python reproduce_results.py --evaluate
python reproduce_results.py --evaluate --model bilstm
python reproduce_results.py --evaluate --model distilbert
```

The ML option loads the saved TF-IDF classifier. The neural options require their corresponding model artifacts under `saved_models/`; DistilBERT inference may download its base tokenizer files if they are not present locally.

## Train the models

The notebook is configured for Kaggle. To train from scratch:

1. Add `task_dataset - dataset.csv` to a Kaggle dataset.
2. Open `property_address_classifier.ipynb` in a Kaggle notebook and enable a GPU accelerator.
3. Update the dataset path in the notebook if the Kaggle input directory differs.
4. Run the notebook to preprocess the data, train and compare the models, and save artifacts to `saved_models/`.

Training time depends on the selected hardware and model settings.

## Data and evaluation

The recorded run contains 11,797 examples: 9,437 for training and 2,360 for testing. The split is stratified and uses random seed `42`. Accuracy and macro F1 are reported for all eight models; confusion matrices are included for each model family. Training and validation curves are provided for BiLSTM and DistilBERT.

The saved evaluation summary is [`saved_models/model_comparison.csv`](saved_models/model_comparison.csv), and [`saved_models/model_metadata.txt`](saved_models/model_metadata.txt) records the selected model and split sizes.
