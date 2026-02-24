from sklearn.feature_extraction.text import TfidfVectorizer

def vectorize_texts(processed_texts, jd_processed):
    """
    Converts the processed texts into TF-IDF vectors.
    - Uses n-grams (1,2)
    - Applies max_features optimization (5000)
    - Normalizes vectors
    Returns resume vectors, JD vector, and the vectorizer.
    """
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    all_texts = processed_texts + [jd_processed]
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    resume_vectors = tfidf_matrix[:-1]
    jd_vector = tfidf_matrix[-1]
    return resume_vectors, jd_vector, vectorizer