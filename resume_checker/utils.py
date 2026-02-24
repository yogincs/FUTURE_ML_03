import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download NLTK data if not present
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Skill dictionary
SKILLS = [
    'python', 'java', 'c++', 'javascript', 'html', 'css', 'sql', 'machine learning', 'deep learning', 'nlp', 'natural language processing',
    'data analysis', 'data science', 'statistics', 'pandas', 'numpy', 'scikit-learn', 'tensorflow', 'pytorch', 'keras',
    'communication', 'teamwork', 'leadership', 'problem solving', 'critical thinking', 'project management',
    'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'git', 'agile', 'scrum'
]

def preprocess_text(text):
    """
    Preprocesses the input text.
    """
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t.isalpha()]
    # Keep duplicates for TF-IDF
    return ' '.join(tokens)

def extract_skills(text):
    tokens = set(text.lower().split())
    return [skill for skill in SKILLS if skill in tokens]

def calculate_score(resume_text, jd_text):
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)
    resume_skill_text = ' '.join(resume_skills)
    jd_skill_text = ' '.join(jd_skills)
    if not resume_skill_text or not jd_skill_text:
        return 0.0
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    tfidf_matrix = vectorizer.fit_transform([resume_skill_text, jd_skill_text])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    score = round(similarity * 100, 2)
    return score

def get_skill_match(resume_skills, jd_skills):
    matched = list(set(resume_skills) & set(jd_skills))
    missing = list(set(jd_skills) - set(resume_skills))
    return matched, missing