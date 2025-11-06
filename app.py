from flask import Flask, render_template, request, jsonify
import os
import re
import docx
import PyPDF2
import spacy
from werkzeug.utils import secure_filename
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")

# Job roles with key skills
JOB_PROFILES = {
    "Data Scientist": ["python", "machine learning", "deep learning", "statistics", "pandas", "tensorflow"],
    "Web Developer": ["javascript", "html", "css", "react", "node", "frontend", "backend"],
    "AI Engineer": ["python", "ai", "machine learning", "deep learning", "nlp", "neural network"],
    "Software Engineer": ["java", "c++", "git", "api", "oop", "algorithms"],
    "Data Analyst": ["excel", "sql", "power bi", "tableau", "data visualization"],
    "Mobile App Developer": ["flutter", "react native", "android", "kotlin", "swift"]
}

def extract_text(filepath):
    text = ""
    if filepath.lower().endswith(".pdf"):
        with open(filepath, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ""
    elif filepath.lower().endswith(".docx"):
        doc = docx.Document(filepath)
        for para in doc.paragraphs:
            text += para.text + "\n"
    return text

def extract_skills(text):
    doc = nlp(text.lower())
    skills = set()

    # Common tech keywords
    tech_words = [
        "python", "java", "c++", "javascript", "react", "node", "html", "css", "sql",
        "machine learning", "deep learning", "ai", "nlp", "django", "flask",
        "pandas", "numpy", "power bi", "tableau", "aws", "docker", "kubernetes"
    ]

    for token in doc:
        if token.text.lower() in tech_words:
            skills.add(token.text.lower())

    # Also detect multi-word skill phrases
    for chunk in doc.noun_chunks:
        if any(word in chunk.text.lower() for word in tech_words):
            skills.add(chunk.text.lower())

    return list(skills)

def match_job_roles(skills):
    matched_jobs = {}
    for job, required_skills in JOB_PROFILES.items():
        vectorizer = CountVectorizer().fit_transform([" ".join(skills), " ".join(required_skills)])
        similarity = cosine_similarity(vectorizer[0:1], vectorizer[1:2])[0][0]
        matched_jobs[job] = round(similarity * 100, 2)
    sorted_jobs = sorted(matched_jobs.items(), key=lambda x: x[1], reverse=True)
    return [f"{job} ({score}%)" for job, score in sorted_jobs if score > 10]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_resume():
    if 'resume' not in request.files:
        return jsonify({'error': 'No file uploaded'})

    file = request.files['resume']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        text = extract_text(filepath)
        text_lower = text.lower()
        total_words = len(re.findall(r'\w+', text_lower))

        skills = extract_skills(text)
        job_recommendations = match_job_roles(skills)

        score = min(100, len(skills) * 8 + (total_words // 100))

        suggestions = []
        if 'linkedin' not in text_lower:
            suggestions.append("Add your LinkedIn profile.")
        if len(skills) < 5:
            suggestions.append("Add more relevant skills.")
        if total_words < 300:
            suggestions.append("Expand your resume with more experience or projects.")
        if not suggestions:
            suggestions = ["Your resume looks great!"]

        return jsonify({
            'total_words': total_words,
            'skills': skills,
            'score': score,
            'suggestions': suggestions,
            'job_recommendations': job_recommendations
        })

    except Exception as e:
        print("Error:", e)
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
