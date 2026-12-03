
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from .ranked_retrieval import (
    build_document_collection,
    calculate_document_frequency,
    calculate_idf,
    tokenize_text
)

from .classifier import analyze_message


def evaluate_model(df, test_size=0.20, top_k=10):

    # Remove duplicate messages before splitting
    clean_df = df.copy()

    clean_df["normalized_message"] = clean_df["message"].apply(
        lambda message: " ".join(tokenize_text(message))
    )

    clean_df = clean_df.drop_duplicates(
        subset=["normalized_message"]
    ).reset_index(drop=True)

    # Split dataset into training and testing sets
    train_df, test_df = train_test_split(
        clean_df,
        test_size=test_size,
        random_state=42,
        stratify=clean_df["label"]
    )

    # Build model using training data only
    documents = build_document_collection(train_df)

    document_frequency = calculate_document_frequency(
        documents
    )

    idf = calculate_idf(
        document_frequency,
        len(documents)
    )

    actual_labels = []
    predicted_labels = []

    # Evaluate each test message
    for _, row in test_df.iterrows():

        analysis = analyze_message(
            row["message"],
            documents,
            idf,
            top_k=top_k
        )

        risk_score = analysis["risk_score"]

        predicted_label = (
            "spam" if risk_score >= 0.20 else "ham"
        )

        actual_labels.append(row["label"])
        predicted_labels.append(predicted_label)

    # Calculate evaluation metrics
    return {
        "training_size": len(train_df),
        "testing_size": len(test_df),

        "accuracy": accuracy_score(
            actual_labels, predicted_labels
        ),

        "precision": precision_score(
            actual_labels, predicted_labels,
            pos_label="spam", zero_division=0
        ),

        "recall": recall_score(
            actual_labels, predicted_labels,
            pos_label="spam", zero_division=0
        ),

        "f1_score": f1_score(
            actual_labels, predicted_labels,
            pos_label="spam", zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            actual_labels,
            predicted_labels,
            labels=["ham", "spam"]
        )
    }
