import os
from flask import Flask, request, jsonify,render_template
from werkzeug.utils import secure_filename
import PyPDF2

# ==============================
# Check if Gemini SDK is installed
# ==============================
try:
    import google.generativeai as genai
except ImportError:
    raise ImportError("Please install google-generativeai: pip install google-generativeai")

# ==============================
# APP CONFIG
# ==============================
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ==============================
# GEMINI CONFIG WITH SAFE CHECK
# ==============================
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise ValueError(
        "GEMINI_API_KEY environment variable not found! "
        "Set it with: setx GEMINI_API_KEY \"YOUR_KEY\" and restart PowerShell."
    )

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-1.5-flash")

# ==============================
# ROUTES
# ==============================
@app.route("/")
def home():
    return render_template("index.html")



@app.route("/analyze", methods=["POST"])
def analyze():
    if "resume" not in request.files:
        return jsonify({"error": "Resume PDF is required"}), 400

    resume_file = request.files["resume"]
    job_description = request.form.get("job_description")

    if not job_description:
        return jsonify({"error": "Job description is required"}), 400

    filename = secure_filename(resume_file.filename)
    pdf_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    resume_file.save(pdf_path)

    resume_text = extract_text_from_pdf(pdf_path)

    parsed_resume = parse_resume(resume_text)
    parsed_jd = parse_job_description(job_description)
    ats_result = ats_match(parsed_resume, parsed_jd)

    return jsonify({
        "parsed_resume": parsed_resume,
        "parsed_job_description": parsed_jd,
        "ats_result": ats_result
    })


# ==============================
# PDF PARSER
# ==============================
def extract_text_from_pdf(pdf_path):
    text = ""
    with open(pdf_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text


# ==============================
# GEMINI FUNCTIONS
# ==============================
def parse_resume(resume_text):
    prompt = f"""
You are a resume parser.
Extract:
- Skills
- Experience summary
- Education
- Tools & technologies

Resume:
{resume_text}
"""
    response = model.generate_content(prompt)
    return response.text


def parse_job_description(jd_text):
    prompt = f"""
Extract:
- Required skills
- Responsibilities
- Preferred qualifications

Job Description:
{jd_text}
"""
    response = model.generate_content(prompt)
    return response.text


def ats_match(resume, job):
    prompt = f"""
You are an ATS system.
Compare the resume and job description.

Resume:
{resume}

Job Description:
{job}

Return:
1. Match percentage (0-100)
2. Matching skills
3. Missing skills
4. Strengths
5. Improvement suggestions
"""
    response = model.generate_content(prompt)
    return response.text


# ==============================
# RUN SERVER
# ==============================
if __name__ == "__main__":
    app.run(debug=True, port=8080)
