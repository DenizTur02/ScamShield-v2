
from pathlib import Path

import pandas as pd
import streamlit as st

from engine.boolean_retrieval import boolean_search
from engine.indexer import build_inverted_index
from engine.model_evaluation import evaluate_model
from engine.classifier import build_scam_model, analyze_message
from engine.ranked_retrieval import (
    load_dataset,
    tokenize_text,
    rank_documents
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ScamShield",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ ScamShield")
st.caption(
    "INFO 4105 • Information Retrieval-Based Scam Filtering System"
)


# --------------------------------------------------
# LOAD DATASET AND MODEL
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "SMSSpamCollection"


@st.cache_resource
def load_model():
    df = load_dataset(DATASET_PATH)
    documents, idf = build_scam_model(DATASET_PATH)
    return df, documents, idf


try:
    df, documents, idf = load_model()
except Exception as error:
    st.error(f"Could not load the dataset or model: {error}")
    st.stop()


# --------------------------------------------------
# BUILD INVERTED INDEX
# --------------------------------------------------

inverted_index = st.cache_resource(
    build_inverted_index
)(documents)



# --------------------------------------------------
# APPLICATION TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🛡️ Scam Detector",
    "🔎 Ranked Search",
    "🔗 Boolean Search",
    "📚 Inverted Index",
    "📊 Dataset Overview",
    "📈 Evaluation"
])


# --------------------------------------------------
# TAB 1: SCAM DETECTOR
# --------------------------------------------------

with tab1:

    st.header("Scam Detector")

    st.write(
        "Enter a text message below. ScamShield will compare it "
        "against messages in the SMS Spam Collection dataset."
    )

    message = st.text_area(
        "Enter a message to analyze:",
        height=150,
        placeholder="Congratulations! You have won a free prize..."
    )

    if st.button("Analyze Message", type="primary"):

        if not message.strip():
            st.warning("Please enter a message first.")

        else:
            analysis = analyze_message(
                message,
                documents,
                idf,
                top_k=10
            )

            risk_score = analysis["risk_score"]
            category = analysis["category"]
            suspicious_terms = analysis["suspicious_terms"]
            results = analysis["results"]

            st.subheader("Analysis Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Scam Risk Score",
                f"{risk_score:.1%}"
            )

            col2.metric(
                "Assessment",
                category
            )

            st.caption(
                "The risk score is based on the similarity of retrieved "
                "messages. It is not a calibrated probability of fraud."
            )

            st.subheader("Message Tokens")

            st.write(
                ", ".join(tokenize_text(message))
                or "No tokens found."
            )

            st.subheader("Suspicious Terms")

            if suspicious_terms:
                st.write(", ".join(suspicious_terms))
            else:
                st.write("No suspicious matching terms identified.")

            st.subheader("Most Similar Messages")

            if results:

                matches = []

                for doc_id, similarity in results:
                    document = documents[doc_id]

                    matches.append({
                        "Document ID": doc_id,
                        "Label": document["label"],
                        "Similarity": f"{similarity:.2%}",
                        "Message": document["message"]
                    })

                st.dataframe(
                    pd.DataFrame(matches),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("No similar messages were found.")


# --------------------------------------------------
# TAB 2: RANKED SEARCH
# --------------------------------------------------

with tab2:

    st.header("Ranked Search")

    st.write(
        "Search the SMS dataset and retrieve messages ranked "
        "by their relevance to your query using TF-IDF and "
        "cosine similarity."
    )

    ranked_query = st.text_input(
        "Enter search terms:",
        placeholder="Example: free prize winner"
    )

    top_k = st.slider(
        "Number of results:",
        min_value=5,
        max_value=30,
        value=10
    )

    if st.button("Search Messages"):

        if not ranked_query.strip():
            st.warning("Please enter search terms.")

        else:
            results = rank_documents(
                ranked_query,
                documents,
                idf,
                top_k=top_k
            )

            if results:

                rows = []

                for doc_id, similarity in results:

                    document = documents[doc_id]

                    rows.append({
                        "Rank": len(rows) + 1,
                        "Document ID": doc_id,
                        "Label": document["label"],
                        "Similarity": f"{similarity:.2%}",
                        "Message": document["message"]
                    })

                st.success(
                    f"Found {len(rows)} matching messages."
                )

                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("No relevant messages found.")


# --------------------------------------------------
# TAB 3: BOOLEAN SEARCH
# --------------------------------------------------

with tab3:

    st.header("Boolean Search")

    st.write(
        "Search for messages using Boolean operators. "
        "Use AND, OR, NOT, and parentheses to combine terms."
    )

    st.markdown("""
    **Examples:**

    - `free AND prize`
    - `free OR winner`
    - `free AND NOT winner`
    - `(free OR prize) AND winner`
    """)

    boolean_query = st.text_input(
        "Enter a Boolean query:",
        placeholder="free AND prize"
    )

    if st.button("Run Boolean Search"):

        if not boolean_query.strip():
            st.warning("Please enter a Boolean query.")

        else:
            try:

                matching_ids = boolean_search(
                    boolean_query,
                    inverted_index,
                    set(documents.keys())
                )

                st.success(
                    f"Found {len(matching_ids)} matching messages."
                )

                if matching_ids:

                    rows = []

                    for doc_id in sorted(matching_ids):
                        document = documents[doc_id]

                        rows.append({
                            "Document ID": doc_id,
                            "Label": document["label"],
                            "Message": document["message"]
                        })

                    st.dataframe(
                        pd.DataFrame(rows),
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.info(
                        "No messages matched your Boolean query."
                    )

            except ValueError as error:
                st.error(f"Invalid Boolean query: {error}")


# --------------------------------------------------
# TAB 4: INVERTED INDEX
# --------------------------------------------------

with tab4:

    st.header("Inverted Index")

    st.write(
        "The inverted index maps each unique term to the "
        "documents containing that term."
    )

    st.metric(
        "Unique Indexed Terms",
        len(inverted_index)
    )

    index_term = st.text_input(
        "Enter a term to look up:",
        placeholder="Example: free",
        key="index_search_input"
    )

    if st.button("Search Index"):

        if not index_term.strip():
            st.warning("Please enter a search term.")

        else:
            terms = tokenize_text(index_term)

            if not terms:
                st.warning("No searchable terms found.")

            else:
                term = terms[0]
                matching_ids = inverted_index.get(term, set())

                st.subheader(f"Index Results: {term}")

                st.write(
                    f"Document frequency: {len(matching_ids)}"
                )

                if matching_ids:

                    rows = []

                    for doc_id in sorted(matching_ids):
                        document = documents[doc_id]

                        rows.append({
                            "Document ID": doc_id,
                            "Label": document["label"],
                            "Message": document["message"]
                        })

                    st.dataframe(
                        pd.DataFrame(rows),
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.info("This term was not found in the index.")

    st.divider()

    st.subheader("Most Frequently Indexed Terms")

    term_counts = sorted(
        inverted_index.items(),
        key=lambda item: len(item[1]),
        reverse=True
    )[:20]

    term_df = pd.DataFrame([
        {
            "Term": term,
            "Document Frequency": len(doc_ids)
        }
        for term, doc_ids in term_counts
    ])

    st.dataframe(
        term_df,
        use_container_width=True,
        hide_index=True
    )



# --------------------------------------------------
# TAB 5: DATASET OVERVIEW
# --------------------------------------------------

with tab5:

    st.header("Dataset Overview")

    total_messages = len(df)
    spam_messages = int((df["label"] == "spam").sum())
    legitimate_messages = int((df["label"] == "ham").sum())

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Messages", total_messages)
    col2.metric("Spam Messages", spam_messages)
    col3.metric("Legitimate Messages", legitimate_messages)

    st.subheader("Message Distribution")

    distribution = pd.DataFrame({
        "Category": ["Spam", "Legitimate"],
        "Messages": [spam_messages, legitimate_messages]
    })

    st.bar_chart(
        distribution.set_index("Category")
    )

    st.subheader("Dataset Sample")

    st.dataframe(
        df.head(20),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# TAB 6: EVALUATION
# --------------------------------------------------

with tab6:

    st.header("Model Evaluation")

    st.write(
        "Evaluate the performance of the scam detection "
        "system using separate training and testing datasets."
    )

    test_percentage = st.slider(
        "Testing dataset percentage:",
        min_value=10,
        max_value=40,
        value=20,
        step=5
    )

    st.caption(
        f"Training data: {100 - test_percentage}% | "
        f"Testing data: {test_percentage}%"
    )

    if st.button("Run Evaluation", type="primary"):

        with st.spinner("Evaluating model. Please wait..."):

            results = evaluate_model(
                df,
                test_size=test_percentage / 100,
                top_k=10
            )

        st.success("Evaluation completed successfully.")

        st.subheader("Dataset Split")

        col1, col2 = st.columns(2)

        col1.metric(
            "Training Messages",
            results["training_size"]
        )

        col2.metric(
            "Testing Messages",
            results["testing_size"]
        )

        st.subheader("Performance Metrics")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Accuracy",
            f"{results['accuracy']:.2%}"
        )

        col2.metric(
            "Precision",
            f"{results['precision']:.2%}"
        )

        col3.metric(
            "Recall",
            f"{results['recall']:.2%}"
        )

        col4.metric(
            "F1-Score",
            f"{results['f1_score']:.2%}"
        )

        st.divider()

        st.subheader("Confusion Matrix")

        matrix = results["confusion_matrix"]

        matrix_df = pd.DataFrame(
            matrix,
            index=["Actual Legitimate", "Actual Spam"],
            columns=[
                "Predicted Legitimate",
                "Predicted Spam"
            ]
        )

        st.dataframe(
            matrix_df,
            use_container_width=True
        )

        st.subheader("Classification Breakdown")

        tn, fp, fn, tp = matrix.ravel()

        col1, col2 = st.columns(2)

        col1.metric("True Positives", int(tp))
        col2.metric("True Negatives", int(tn))

        col1.metric("False Positives", int(fp))
        col2.metric("False Negatives", int(fn))

        st.caption(
            "Messages with a risk score of 20% or higher "
            "are classified as spam for this evaluation."
        )
