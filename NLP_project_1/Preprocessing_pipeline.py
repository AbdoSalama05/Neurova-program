import re
import string

import pandas as pd
from nltk import word_tokenize, sent_tokenize, pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer



# English cleaning-----------------------------------------------------------
def _get_pos(tag: str) -> str:
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("R"):
        return wordnet.ADV
    elif tag.startswith("N"):
        return wordnet.NOUN
    return wordnet.NOUN


def clean_english_text(text: str) -> str:
    punctuations = set(string.punctuation)
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    text = re.sub(r"\s+", " ", text).strip()
    sentences = sent_tokenize(text)
    cleaned_sentences = []
    for sentence in sentences:
        tokens = word_tokenize(sentence)
        tags = pos_tag(tokens)
        new_tokens = [
            lemmatizer.lemmatize(word.lower(), _get_pos(tag))
            for word, tag in tags
            if (word not in stop_words)
            and (word not in punctuations)
            and (not word.isdigit())
        ]
        cleaned_sentences.append(" ".join(new_tokens))

    return ".".join(cleaned_sentences)


# Arabic cleaning------------------------------------------------------------------------
USE_FARASA = True  
FARASA_JAR_PATH = r"C:\Users\Hp\Downloads\Farasa\FarasaSegmenterJar.jar"

_NEGATIONS = {"لا", "لم", "لن", "ليس", "ما", "غير", "دون", "بدون"}
_ARABIC_STOP_WORDS = set(stopwords.words("arabic")) - _NEGATIONS

_farasa_lemmatizer = None
if USE_FARASA and FARASA_JAR_PATH:
    from farasa.lemmatizer import FarasaLemmatizer
    _farasa_lemmatizer = FarasaLemmatizer(
        binary_path=FARASA_JAR_PATH, interactive=True
    )
def clean_arabic_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"[\u0617-\u061A\u064B-\u0652\u0670]", "", text)  # diacritics
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)  # keep Arabic only
    text = re.sub(r"\s+", " ", text).strip()

    tokens = [w for w in text.split() if w not in _ARABIC_STOP_WORDS]
    text = " ".join(tokens)

    if _farasa_lemmatizer is not None:
        text = _farasa_lemmatizer.lemmatize(text)

    return text


#preprocessing functions -------------------------------------------------------------------------------
def preprocess_english_csv(
    input_path: str = "english_data.csv",
    output_path: str = "english_preprocessed.csv",
) -> pd.DataFrame:
    
    english_data = pd.read_csv(input_path)

    english_df = english_data[["review", "sentiment"]].copy()
    english_df.columns = ["text", "sentiment"]

    english_df["clean_text"] = english_df["text"].apply(clean_english_text)

    english_df.to_csv(output_path, index=False)
    return english_df


def preprocess_arabic_csv(
    input_path: str = "arabic_data.csv",
    output_path: str = "arabic_preprocessed.csv",
) -> pd.DataFrame:

    arabic_data = pd.read_csv(input_path)

    arabic_data = arabic_data.drop(["company"], axis=1)
    arabic_data = arabic_data.dropna()

    arabic_df = arabic_data[["review_description", "rating"]].copy()
    arabic_df.columns = ["text", "sentiment"]
    arabic_df = arabic_df.dropna(subset=["text"])

    arabic_df["clean_text"] = arabic_df["text"].apply(clean_arabic_text)

    # drop rows where cleaning stripped everything away (cell 25)
    arabic_df = arabic_df[arabic_df["clean_text"].str.strip() != ""]

    arabic_df.to_csv(output_path, index=False)
    return arabic_df



# Language detection
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_CHAR_RE = re.compile(r"[a-zA-Z]")

def detect_language(text: str, classifier) -> str:
    has_arabic = bool(_ARABIC_CHAR_RE.search(text))
    has_latin = bool(_LATIN_CHAR_RE.search(text))
    if has_arabic and not has_latin:
        return "arabic"
    if has_latin and not has_arabic:
        return "english"
    return str(classifier.predict([text])[0]).strip().lower()



if __name__ == "__main__":
    print("Cleaning English data...")
    preprocess_english_csv()
    print("Cleaning Arabic data...")
    preprocess_arabic_csv()
    print("Done.")
