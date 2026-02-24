from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def compute_similarity_scores(resume_vectors, jd_vector):
    """
    Computes cosine similarity scores between resume vectors and JD vector.
    Returns scores scaled to 0-100.
    """
    similarities = cosine_similarity(resume_vectors, jd_vector.reshape(1, -1)).flatten()
    scores = np.clip(similarities * 100, 0, 100)
    return scores

def weighted_score(similarity_score, skill_match_percent):
    """
    Computes weighted final score: 70% similarity + 30% skill match.
    """
    return similarity_score * 0.7 + skill_match_percent * 0.3