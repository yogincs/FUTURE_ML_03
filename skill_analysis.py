# Define skill dictionary
SKILLS = [
    'python', 'java', 'c++', 'javascript', 'html', 'css', 'sql', 'machine learning', 'deep learning', 'nlp', 'natural language processing',
    'data analysis', 'data science', 'statistics', 'pandas', 'numpy', 'scikit-learn', 'tensorflow', 'pytorch', 'keras',
    'communication', 'teamwork', 'leadership', 'problem solving', 'critical thinking', 'project management',
    'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'git', 'agile', 'scrum'
]

def extract_skills(text):
    """
    Extracts skills from processed text using keyword matching.
    """
    tokens = set(text.lower().split())
    matched_skills = [skill for skill in SKILLS if skill in tokens]
    return matched_skills

def skill_matching(resume_skills, jd_skills):
    """
    Matches skills between resume and JD.
    Returns matched, missing, extra skills, and match percentage.
    """
    matched = set(resume_skills) & set(jd_skills)
    missing = set(jd_skills) - set(resume_skills)
    extra = set(resume_skills) - set(jd_skills)
    match_percent = len(matched) / len(jd_skills) * 100 if jd_skills else 0
    return matched, missing, extra, match_percent