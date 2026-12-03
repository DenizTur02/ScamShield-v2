
import re


def boolean_search(query, index, all_documents):
    """
    Supports AND, OR, NOT, and parentheses.

    Operator precedence:
    NOT > AND > OR
    """

    tokens = re.findall(
        r"\(|\)|AND\b|OR\b|NOT\b|[a-z0-9]+",
        query,
        flags=re.IGNORECASE
    )

    if not tokens:
        raise ValueError("Please enter a search query.")

    tokens = [
        token.upper()
        if token.upper() in {"AND", "OR", "NOT"}
        else token.lower()
        for token in tokens
    ]

    position = 0

    def peek():
        if position < len(tokens):
            return tokens[position]
        return None

    def parse_primary():
        nonlocal position

        token = peek()

        if token is None:
            raise ValueError("Unexpected end of query.")

        if token == "(":
            position += 1
            result = parse_or()

            if peek() != ")":
                raise ValueError("Missing closing parenthesis.")

            position += 1
            return result

        if token in {"AND", "OR", "NOT", ")"}:
            raise ValueError(f"Unexpected operator: {token}")

        position += 1
        return set(index.get(token, set()))

    def parse_not():
        nonlocal position

        if peek() == "NOT":
            position += 1
            return all_documents - parse_not()

        return parse_primary()

    def parse_and():
        nonlocal position

        result = parse_not()

        while peek() == "AND":
            position += 1
            result = result & parse_not()

        return result

    def parse_or():
        nonlocal position

        result = parse_and()

        while peek() == "OR":
            position += 1
            result = result | parse_and()

        return result

    results = parse_or()

    if position != len(tokens):
        raise ValueError(
            f"Unexpected token: {tokens[position]}"
        )

    return results
