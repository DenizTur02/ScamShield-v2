# 🛡️ ScamShield

ScamShield is an information retrieval-based scam and spam detection application developed for INFO 4105. The application uses text preprocessing, inverted indexing, Boolean retrieval, TF-IDF, and cosine similarity to analyze suspicious SMS messages and retrieve relevant information.

The application is developed using Python and Streamlit.

## Features

- **Scam Detector:** Analyzes messages, calculates a risk score, identifies suspicious terms, and retrieves similar messages.
- **Ranked Search:** Retrieves and ranks relevant messages using TF-IDF and cosine similarity.
- **Boolean Search:** Supports AND, OR, NOT, and parentheses for advanced search queries.
- **Inverted Index:** Maps terms to documents and displays document frequencies.
- **Dataset Overview:** Displays dataset statistics, message distributions, and sample records.
- **Model Evaluation:** Evaluates classification performance using separate training and testing datasets.

## Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- TF-IDF
- Cosine Similarity
- Boolean Retrieval
- Inverted Indexing

## Installation and Setup

### Prerequisites

- Python 3
- Git (optional)
- Visual Studio Code (recommended)

### 1. Open the project

Download or clone the repository and open the project folder in Visual Studio Code.

Open a terminal in the project's root directory.

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows (PowerShell):**

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell prevents activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the virtual environment again.

**macOS/Linux:**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m streamlit run app.py
```

The application should automatically open in your web browser. If it does not, navigate to:

http://localhost:8501

## User Instructions

### Scam Detector

1. Navigate to the Scam Detector tab.
2. Enter a suspicious SMS message.
3. Click **Analyze Message**.
4. Review the risk score, assessment, suspicious terms, and similar messages.

Example message:

```text
Congratulations! You have won a free prize. Claim your reward now!
```

The application uses the following risk thresholds:

| Risk Score | Assessment |
|---|---|
| 20% or higher | Potential Scam |
| 10% to below 20% | Needs Review |
| Below 10% | Likely Legitimate |

The risk score is based on document similarity and is not a calibrated probability of fraud.

### Ranked Search

1. Navigate to the Ranked Search tab.
2. Enter a search query.
3. Select the desired number of results.
4. Click **Search Messages**.

Example query:

```text
free prize winner
```

Results are ranked according to their cosine similarity to the search query.

### Boolean Search

1. Navigate to the Boolean Search tab.
2. Enter a Boolean query.
3. Click **Run Boolean Search**.

Example queries:

```text
free AND prize
free OR winner
free AND NOT winner
(free OR prize) AND winner
```

Boolean operators follow the precedence order NOT, AND, and OR. Parentheses can be used to change the evaluation order.

### Inverted Index

1. Navigate to the Inverted Index tab.
2. Enter a search term.
3. Click **Search Index**.
4. Review the document frequency and matching messages.

The tab also displays the 20 most frequently indexed terms.

### Dataset Overview

Navigate to the Dataset Overview tab to view:

- Total number of messages
- Number of spam messages
- Number of legitimate messages
- Message distribution chart
- Sample dataset records

### Model Evaluation

1. Navigate to the Evaluation tab.
2. Select the testing dataset percentage.
3. Click **Run Evaluation**.
4. Wait for the evaluation to complete.
5. Review the performance metrics and confusion matrix.

The recommended testing percentage is 20%. Evaluation may take several minutes depending on system performance.

## Project Structure

```text
ScamShield-Combined/
├── data/
│   └── raw/
│       └── SMSSpamCollection
├── engine/
│   ├── __init__.py
│   ├── boolean_retrieval.py
│   ├── classifier.py
│   ├── indexer.py
│   ├── model_evaluation.py
│   └── ranked_retrieval.py
├── .gitignore
├── app.py
├── requirements.txt
└── README.md
```

| File | Description |
|---|---|
| app.py | Streamlit application and user interface |
| classifier.py | Scam risk calculation and classification |
| ranked_retrieval.py | Tokenization, TF-IDF, cosine similarity, and ranked retrieval |
| boolean_retrieval.py | Boolean query processing |
| indexer.py | Inverted index construction |
| model_evaluation.py | Dataset splitting and performance evaluation |
| requirements.txt | Required Python dependencies |
| .gitignore | Excludes unnecessary files from version control |

## Dataset

ScamShield uses the SMS Spam Collection dataset, which contains SMS messages categorized into two classes:

- **Ham:** Legitimate messages
- **Spam:** Unwanted or suspicious messages

The dataset provides labeled documents for information retrieval, message classification, and performance evaluation.

Dataset source: [UCI Machine Learning Repository – SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

## System Methodology

The application processes messages through the following stages:

1. Load the SMS dataset.
2. Normalize and tokenize messages.
3. Construct the document collection and inverted index.
4. Calculate document frequencies and inverse document frequencies.
5. Generate TF-IDF vectors.
6. Calculate cosine similarity between queries and documents.
7. Retrieve and rank relevant messages.
8. Calculate scam risk based on the similarity of retrieved spam messages.

## Evaluation Results

The system was evaluated using an 80/20 stratified training and testing split. Duplicate normalized messages were removed before splitting the dataset to reduce data leakage.

### Dataset Split

| Dataset | Messages |
|---|---:|
| Training | 4,102 |
| Testing | 1,026 |
| Total | 5,128 |

### Performance Metrics

| Metric | Result |
|---|---:|
| Accuracy | 98.54% |
| Precision | 95.12% |
| Recall | 92.86% |
| F1-Score | 93.98% |

### Confusion Matrix

| | Predicted Legitimate | Predicted Spam |
|---|---:|---:|
| Actual Legitimate | 894 | 6 |
| Actual Spam | 9 | 117 |

The system correctly classified 1,011 out of 1,026 testing messages. These results demonstrate that information retrieval techniques can be effectively applied to SMS spam classification.

## Limitations

- The system relies on the vocabulary and examples available in the reference dataset.
- Previously unseen scam patterns may not be detected accurately.
- The dataset focuses on SMS spam rather than all forms of fraud.
- The risk score is based on similarity rather than a calibrated probability.
- Evaluation results are based on a single training and testing split.
- Messages categorized as Needs Review are treated as negative predictions during binary evaluation.

## Future Improvements

- Expand the dataset with more recent scam messages.
- Improve retrieval performance through precomputed TF-IDF vectors.
- Add support for email and other messaging platforms.
- Introduce URL and phishing link detection.
- Implement cross-validation for more comprehensive evaluation.

## Conclusion

ScamShield demonstrates how information retrieval techniques can be used to identify suspicious messages and retrieve relevant documents. By combining ranked retrieval, Boolean search, inverted indexing, and similarity-based classification, the application provides an interactive platform for exploring spam detection and information retrieval concepts.
