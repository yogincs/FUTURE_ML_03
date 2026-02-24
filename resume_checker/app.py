from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
from utils import preprocess_text, extract_skills, calculate_score, get_skill_match
from pypdf import PdfReader
import docx

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

def extract_text_from_file(file_path):
    filename = file_path.lower()
    if filename.endswith('.pdf'):
        with open(file_path, 'rb') as f:
            pdf = PdfReader(f)
            text = ''
            for page in pdf.pages:
                text += page.extract_text() + '\n'
    elif filename.endswith('.docx'):
        doc = docx.Document(file_path)
        text = '\n'.join([paragraph.text for paragraph in doc.paragraphs])
    elif filename.endswith('.txt'):
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        text = ''
    return text

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload')
def upload():
    return render_template('upload.html')

@app.route('/process', methods=['POST'])
def process():
    try:
        file = request.files['resume']
        jd = request.form['job_description']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        resume_text = extract_text_from_file(file_path)
        os.remove(file_path)  # Clean up
        
        processed_resume = preprocess_text(resume_text)
        processed_jd = preprocess_text(jd)
        
        score = calculate_score(processed_resume, processed_jd)
        
        resume_skills = extract_skills(processed_resume)
        jd_skills = extract_skills(processed_jd)
        
        matched, missing = get_skill_match(resume_skills, jd_skills)
        
        if score > 75:
            status = 'Strong Fit'
            status_class = 'strong'
        elif score >= 50:
            status = 'Moderate Fit'
            status_class = 'moderate'
        else:
            status = 'Low Fit'
            status_class = 'low'
        
        return render_template('results.html', score=score, matched=matched, missing=missing, status=status, status_class=status_class)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)