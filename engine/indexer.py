from collections import defaultdict


def build_inverted_index(documents):
    index = defaultdict(set)

    for doc_id, document in documents.items():
        for term in set(document["tokens"]):
            index[term].add(doc_id)

    return dict(index)