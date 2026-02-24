from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def train_and_evaluate(X, y):
    """
    Trains Logistic Regression and Naive Bayes classifiers and evaluates them.
    Returns metrics and confusion matrix figure.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Logistic Regression
    lr = LogisticRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    
    # Naive Bayes
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    y_pred_nb = nb.predict(X_test)
    
    # Evaluate
    def evaluate(y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average='weighted')
        rec = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')
        return acc, prec, rec, f1
    
    lr_metrics = evaluate(y_test, y_pred_lr)
    nb_metrics = evaluate(y_test, y_pred_nb)
    
    # Confusion matrix for LR
    cm = confusion_matrix(y_test, y_pred_lr)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', ax=ax)
    ax.set_title('Confusion Matrix - Logistic Regression')
    
    return lr_metrics, nb_metrics, fig

# For simulation, use dummy data
def simulate_training():
    """
    Simulates training with dummy resume data and labels.
    """
    # Dummy resumes
    resumes = [
        "python machine learning data analysis",
        "java javascript html css",
        "python nlp tensorflow",
        "communication teamwork leadership",
        "aws docker kubernetes"
    ]
    labels = [1, 0, 1, 0, 1]  # 1 for fit, 0 for not
    
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(resumes)
    y = np.array(labels)
    
    return train_and_evaluate(X, y)