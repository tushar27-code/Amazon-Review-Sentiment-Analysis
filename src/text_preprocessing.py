
import re
import html
import unicodedata


def normalize_text(text):

    if text is None:
        return ""

    text = str(text)

    # Decode HTML entities.
    text = html.unescape(text)

    # Normalize Unicode characters.
    text = unicodedata.normalize("NFKC", text)

    # Normalize apostrophes.
    text = text.replace("’", "'")
    text = text.replace("‘", "'")

    # Remove HTML tags.
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs and email addresses.
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.\w+\b",
        " ",
        text
    )

    # Convert to lowercase.
    text = text.lower()

    # Expand important contractions.
    contractions = {
        "can't": "can not",
        "cannot": "can not",
        "won't": "will not",
        "shan't": "shall not",
        "ain't": "is not",
        "let's": "let us"
    }

    for original, replacement in contractions.items():

        text = re.sub(
            r"\b" + re.escape(original) + r"\b",
            replacement,
            text
        )

    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"'re\b", " are", text)
    text = re.sub(r"'ve\b", " have", text)
    text = re.sub(r"'ll\b", " will", text)
    text = re.sub(r"'m\b", " am", text)

    # Preserve emphasis markers.
    text = re.sub(
        r"!{2,}",
        " repeated_exclamation ",
        text
    )

    text = re.sub(
        r"\?{2,}",
        " repeated_question ",
        text
    )

    # Remove unnecessary punctuation.
    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def prepare_review(title, review):

    title = normalize_text(title)
    review = normalize_text(review)

    return f"{title} {review}".strip()


if __name__ == "__main__":

    examples = [
        "I can't recommend this product!",
        "Excellent quality!!! Worth the money.",
        "It isn't bad, but it isn't great either.",
        "The product doesn't work.",
        "I won't buy this again."
    ]

    for example in examples:

        print("Original:", example)
        print("Processed:", normalize_text(example))
        print("-" * 60)
