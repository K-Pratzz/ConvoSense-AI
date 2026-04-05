import pandas as pd
import numpy as np

urgent_words = ["urgent", "asap", "immediately", "now"]
negative_words = ["error", "failed", "issue", "problem"]
polite_words = ["please", "thanks", "thank"]


def get_length(text):
    return len(text)

def word_count(text):
    return len(text.split())

def avg_word_length(text):
    words = text.split()
    return np.mean([len(w) for w in words]) if words else 0

def uppercase_ratio(text):
    if len(text) == 0:
        return 0
    return sum(1 for c in text if c.isupper()) / len(text)

def unique_word_ratio(text):
    words = text.split()
    return len(set(words)) / len(words) if words else 0

def long_word_count(text):
    return sum(1 for w in text.split() if len(w) > 6)

def repeated_char_count(text):
    return sum(1 for i in range(1, len(text)) if text[i] == text[i-1])

question_words = ["what", "why", "how", "when"]

def starts_with_question(text):
    return int(any(text.startswith(q) for q in question_words))
def count_char(text, char):
    return text.count(char)

def contains_words(text, word_list):
    return int(any(word in text for word in word_list))


def create_features(df):

    df["char_len"] = df["text"].apply(get_length)
    df["word_count"] = df["text"].apply(word_count)
    df["avg_word_len"] = df["text"].apply(avg_word_length)
    df["unique_ratio"] = df["text"].apply(unique_word_ratio)
    df["long_word_count"] = df["text"].apply(long_word_count)
    df["repeat_char_count"] = df["text"].apply(repeated_char_count)
    df["starts_with_q"] = df["text"].apply(starts_with_question)

    df["upper_ratio"] = df["text"].apply(uppercase_ratio)

    df["exclamation_count"] = df["text"].apply(lambda x: count_char(x, "!"))
    df["question_count"] = df["text"].apply(lambda x: count_char(x, "?"))

    df["digit_count"] = df["text"].apply(lambda x: sum(c.isdigit() for c in x))

    df["has_urgent"] = df["text"].apply(lambda x: contains_words(x, urgent_words))
    df["has_negative"] = df["text"].apply(lambda x: contains_words(x, negative_words))
    df["has_polite"] = df["text"].apply(lambda x: contains_words(x, polite_words))

    return df


if __name__ == "__main__":
    df = pd.read_csv("data/raw_data.csv")

    df = create_features(df)

    print(df.head())

    df.to_csv("data/featured_data.csv", index=False)