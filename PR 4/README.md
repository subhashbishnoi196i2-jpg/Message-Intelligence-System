# Message Intelligence System – PR 4

## Project Overview
This machine learning project classifies messages as legitimate (0) or spam (1) using numerical message and sender features. It compares K-Nearest Neighbors, Support Vector Machines and Gaussian Naive Bayes.

## Dataset
- 5,200 messages and 16 original columns
- 4,227 legitimate messages and 973 spam messages
- 12 numerical input features after removing message ID, message text and timestamp
- Training: 4,160 samples; testing: 1,040 samples

![Class distribution](screenshots/class_distribution.png)

## Methodology
1. Explore the dataset and check missing values and duplicates.
2. Perform a stratified 80/20 train-test split.
3. Apply median imputation and standard scaling fitted on training data.
4. Train KNN, linear SVM, RBF SVM and Gaussian Naive Bayes.
5. Compare accuracy, precision, recall and F1 score.
6. Save the selected model and preprocessing objects for Streamlit.

## Exploratory Data Analysis
![Correlation heatmap](screenshots/correlation_heatmap.png)

## K-Nearest Neighbors
K values 1, 3, 5, 7, 9, 11 and 15 were evaluated. K = 1 was selected; Euclidean and Manhattan distances both achieved 100% accuracy, and Euclidean was selected by the notebook's tie rule.

![K value comparison](screenshots/k_value_accuracy.png)

![Distance comparison](screenshots/distance_comparison.png)

## Support Vector Machines
Both linear and RBF kernels achieved 100% test accuracy. The linear kernel was selected among the two SVM models.

## Gaussian Naive Bayes
The notebook calculates prior probabilities, Gaussian likelihoods and posterior probabilities manually and compares predictions with the trained model for five samples.

![Manual vs model probability](screenshots/manual_vs_model_probability.png)

## Model Evaluation

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| KNN | 100% | 100% | 100% | 100% |
| Linear SVM | 100% | 100% | 100% | 100% |
| RBF SVM | 100% | 100% | 100% | 100% |
| Naive Bayes | 100% | 100% | 100% | 100% |

![Model comparison](screenshots/model_comparison.png)

## Final Model
KNN (K = 1, Euclidean distance) was selected because it was the first model among the tied highest F1 scores.

| Confusion matrix outcome | Count |
|---|---:|
| True negative | 845 |
| True positive | 195 |
| False positive | 0 |
| False negative | 0 |

![Final confusion matrix](screenshots/confusion_matrix.png)

![Classification results](screenshots/classification_results.png)

## Technologies Used
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib and Streamlit (planned deployment).

## Project Files
- `Message Intelligence System.ipynb` – training and evaluation notebook
- `Message_Intelligence_Dataset_5200 - Message_Intelligence_Dataset_5200.csv.csv` – dataset
- `PR4_Part_A_Theory.pdf` – theory answers
- `spam_model.pkl`, `scaler.pkl`, `imputer.pkl`, `feature_columns.pkl`, `model_name.pkl` – saved model and preprocessing files
- `model_comparison.csv` – evaluation results
- `app.py` and `requirements.txt` – Streamlit application files
- `screenshots/` – original notebook plots

## How to Run
After adding the application files and saved model files to the repository:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app accepts numerical message features and predicts whether a message is spam or legitimate.

## Live Application
Streamlit URL: To be added after deployment.

<!-- Add the actual application screenshot here after deployment: ![Streamlit app](screenshots/streamlit_app.png) -->

## Video Explanation
Video link: To be added after recording.

## Conclusion
All four classifiers achieved perfect scores on the supplied test split. KNN was selected for deployment by the notebook's tie-breaking rule. These results do not guarantee perfect real-world performance: the same test split was used for model selection and evaluation, and additional independent validation is needed before business use.
