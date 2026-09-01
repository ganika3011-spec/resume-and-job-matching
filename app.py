from flask import Flask, request, render_template, jsonify
import pickle
import fitz # PyMuPDF
import spacy
import re
import pandas as pd
import io
import gc

from config_loader import (
    get_all_skills,
    get_skills_display_map,
    get_degree_config,
    get_non_name_words
)

app = Flask(__name__)

# Global variables for models (Lazy Loaded)
rf_classifier_categorization = pickle.load(open("models/rf_classifier_categorization.pkl",'rb'))
tfid_vectorizer_categorization= pickle.load(open("models/tfid_vectorizer_categorization.pkl",'rb'))

# Force single thread to save RAM
if hasattr(rf_classifier_categorization, 'n_jobs'):
    rf_classifier_categorization.n_jobs = 1

gc.collect()

# These will be loaded only when needed to save RAM
rf_classifier_job_recommendation = None
tfid_vectorizer_job_recommendation = None
nlp = None

def get_job_recommendation_model():
    global rf_classifier_job_recommendation, tfid_vectorizer_job_recommendation
    if rf_classifier_job_recommendation is None:
        rf_classifier_job_recommendation = pickle.load(open("models/rf_classifier_jobrecommendation.pkl",'rb'))
        tfid_vectorizer_job_recommendation= pickle.load(open("models/tfid_vectorizer_jobrecommendation.pkl",'rb'))
        if hasattr(rf_classifier_job_recommendation, 'n_jobs'):
            rf_classifier_job_recommendation.n_jobs = 1
        gc.collect()
    return rf_classifier_job_recommendation, tfid_vectorizer_job_recommendation

def get_spacy_nlp():
    global nlp
    if nlp is None:
        try:
            nlp = spacy.load("en_core_web_sm")
        except:
            nlp = spacy.blank("en")
    return nlp

def pdf_to_text(file):
    doc = fitz.open(stream=file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    file.seek(0)
    return text

def cleanResume(txt):
    cleanText = re.sub(r"http\S+\s", ' ',txt)
    cleanText = re.sub(r"RT|cc", ' ',cleanText)
    cleanText = re.sub(r"#\S+\s", ' ',cleanText)
    cleanText = re.sub(r"@\S+", '  ',cleanText)
    cleanText = re.sub(r"[%s]" % re.escape(r"""!"#$%&'()*+,-./:;<+>?@[\]^_{|}~"""), ' ',cleanText)
    cleanText = re.sub(r"[^\x00-\x7f]", ' ',cleanText)
    cleanText = re.sub(r"\s+", ' ',cleanText)
    return cleanText

def predict_category(resume_text):
    resume_text = cleanResume(resume_text)
    resume_tfidf = tfid_vectorizer_categorization.transform([resume_text])
    predicted_category = rf_classifier_categorization.predict(resume_tfidf)[0]
    return predicted_category

def job_recommendation(resume_text):
    resume_text = cleanResume(resume_text)
    rf_model, tfid_model = get_job_recommendation_model()
    resume_tfidf = tfid_model.transform([resume_text])
    recommended_job = rf_model.predict(resume_tfidf)[0]
    return recommended_job

def extract_contact_number_from_resume(text):
    if not text:
        return None
    pattern = r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
    match = re.search(pattern, text)
    return match.group() if match else None

def extract_email_from_resume(text):
    if not text:
        return None
    pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    match = re.search(pattern, text)
    return match.group() if match else None

def extract_skills_from_resume(text):
    if not text:
        return []
    
    extracted = set()
    
    # 1. Base Dictionary Match (from config/skills.json)
    all_skills = get_all_skills()
    display_map = get_skills_display_map()
    
    sorted_skills = sorted(list(all_skills), key=len, reverse=True)
    if sorted_skills:
        pattern = r"\b(?:{})\b".format("|".join(map(re.escape, sorted_skills)))
        matches = re.finditer(pattern, text, re.IGNORECASE)
        for match in matches:
            sk_lower = match.group().lower()
            extracted.add(display_map.get(sk_lower, sk_lower.title()))

    # 2. Section-Aware & SpaCy NLP Extraction using existing get_spacy_nlp() model
    nlp_model = get_spacy_nlp()
    
    # Locate Skills/Technologies section in resume text
    section_patterns = [
        r"(?:skills|technical skills|technologies|tools|competencies|tech stack)[\s:-]*\n?([\s\S]{1,500}?)(?=\n[A-Z\s]{4,}|\Z)",
    ]
    
    for sect_pat in section_patterns:
        match = re.search(sect_pat, text, re.IGNORECASE)
        if match:
            skills_block = match.group(1)
            # Extract comma, bullet, or pipe separated terms
            tokens = re.split(r'[,•|;\n]+', skills_block)
            for token in tokens:
                clean_tok = token.strip()
                # Clean bullet markers and extra symbols
                clean_tok = re.sub(r'^[^\w]+', '', clean_tok).strip()
                if 2 <= len(clean_tok) <= 30 and not any(c in clean_tok for c in ['@', 'http', ':']):
                    if clean_tok.lower() not in get_non_name_words():
                        extracted.add(clean_tok.title() if clean_tok.islower() else clean_tok)

    # 3. Dynamic Tech Syntax Recognition (e.g. Next.js, C++, AWS, CI/CD, PyTorch)
    tech_syntax_pattern = r"\b(?:[A-Z][a-zA-Z0-9#+.]+|\b[A-Z]{2,5}\b|\b\w+\.js\b)\b"
    tech_matches = re.finditer(tech_syntax_pattern, text)
    non_name_words = get_non_name_words()
    
    # Exclude common non-skill entities (locations, degrees, headers)
    ignore_terms = {
        'summary', 'experience', 'education', 'skills', 'location', 'phone', 'email', 'address',
        'mumbai', 'delhi', 'bangalore', 'pune', 'hyderabad', 'chennai', 'kolkata', 'india',
        'maharashtra', 'bombay', 'computer', 'science', 'engineering', 'techcorp', 'company',
        'b.tech', 'm.tech', 'btech', 'mtech', 'bca', 'mca', 'iit', 'nit', 'university', 'college',
        'project', 'projects'
    }
    
    for match in tech_matches:
        term = match.group().strip()
        t_lower = term.lower()
        if len(term) >= 2 and t_lower not in non_name_words and t_lower not in ignore_terms:
            doc = nlp_model(term)
            if any(token.pos_ in ['PROPN', 'NOUN'] for token in doc):
                extracted.add(term)

    # Filter out candidate name words from top 3 lines (only for full resume documents)
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    top_name_words = set()
    if len(lines) > 5:
        for l in lines[:3]:
            if not any(c in l for c in ['@', 'http', ':']) and not any(c.isdigit() for c in l):
                for w in re.findall(r'\b[A-Z][a-z]+\b', l):
                    top_name_words.add(w.lower())

    # Filter out duplicate variations & lowercases
    final_skills = set()
    lowered_seen = set()
    for sk in sorted(list(extracted), key=len, reverse=True):
        sk_low = sk.lower()
        if sk_low not in lowered_seen and sk_low not in ignore_terms and sk_low not in top_name_words:
            lowered_seen.add(sk_low)
            final_skills.add(sk)

    return sorted(list(final_skills))

def extract_education_from_resume(text):
    education = []
    if not text:
        return education

    deg_config = get_degree_config()
    degrees_list = deg_config.get('degree_names', [])
    specializations = deg_config.get('specializations', [])

    found_items = []
    for deg in degrees_list:
        pattern = r"\b" + re.escape(deg) + r"\b"
        if re.search(pattern, text, re.IGNORECASE):
            found_items.append(deg)

    for spec in specializations:
        pattern = r"\b" + re.escape(spec) + r"\b"
        if re.search(pattern, text, re.IGNORECASE):
            found_items.append(spec.title())

    seen = set()
    for item in found_items:
        if item.lower() not in seen:
            seen.add(item.lower())
            education.append(item)

    return education

def extract_name_from_resume(text, email=None):
    if not text:
        return None
        
    non_name_words = get_non_name_words()
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    top_lines = lines[:12]
    
    # Check top 3 lines for clean candidate name
    for line in top_lines[:3]:
        if '@' in line or 'http' in line or 'www' in line or any(c.isdigit() for c in line):
            continue
        clean_line = re.sub(r'[^a-zA-Z\s\.-]', '', line).strip()
        words = clean_line.split()
        if 1 <= len(words) <= 4:
            lower_words = [w.lower() for w in words]
            if not any(w in non_name_words for w in lower_words):
                if all(w[0].isupper() for w in words if len(w) > 1):
                    return clean_line

    if email:
        email_local = email.split('@')[0]
        parts = re.split(r'[._\-\d]+', email_local)
        parts = [p.capitalize() for p in parts if len(p) > 1 and p.lower() not in non_name_words]
        if 1 <= len(parts) <= 3:
            return " ".join(parts)
            
    nlp_model = get_spacy_nlp()
    top_text = "\n".join(top_lines)
    doc = nlp_model(top_text)
    
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            ent_text = ent.text.strip()
            ent_text = re.sub(r'[^\w\s\.-]', '', ent_text)
            words = ent_text.split()
            if 1 <= len(words) <= 4:
                lower_words = [w.lower() for w in words]
                if not any(w in non_name_words for w in lower_words) and not any(c.isdigit() for c in ent_text):
                    if all(w[0].isupper() for w in words if w):
                        return ent_text

    return None

def extract_experience_from_resume(text):
    if not text:
        return "Not Specified"
    
    exp_pattern = r"\b(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:work\s+)?(?:experience|exp)?\b"
    match = re.search(exp_pattern, text, re.IGNORECASE)
    if match:
        return f"{match.group(1)}+ Years"
        
    exp_section = re.search(r"experience[\s\S]{0,300}", text, re.IGNORECASE)
    if exp_section:
        match = re.search(r"\b(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\b", exp_section.group(), re.IGNORECASE)
        if match:
            return f"{match.group(1)}+ Years"

    return "Not Specified"

def parse_experience_years(exp_str):
    if not exp_str:
        return 0.0
    match = re.search(r"(\d+(?:\.\d+)?)", str(exp_str))
    if match:
        try:
            return float(match.group(1))
        except:
            return 0.0
    return 0.0

def extract_location_from_resume(text):
    if not text:
        return "Not Specified"

    non_name_words = get_non_name_words()
    lines = [line.strip() for line in text.split('\n') if line.strip()][:10]
    top_text = "\n".join(lines)
    
    nlp_model = get_spacy_nlp()
    doc = nlp_model(top_text)
    for ent in doc.ents:
        if ent.label_ in ["GPE", "LOC"]:
            loc = ent.text.strip()
            if loc.lower() not in non_name_words and len(loc) > 2:
                return loc

    pattern = r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?),\s*([A-Z][a-z]+|[A-Z]{2})\b"
    match = re.search(pattern, top_text)
    if match:
        return match.group()

    return "Not Specified"

def extract_links_from_resume(text):
    links = []
    if not text:
        return links

    linkedin = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[\w\-]+", text, re.IGNORECASE)
    if linkedin:
        url = linkedin.group()
        if not url.startswith('http'):
            url = 'https://' + url
        links.append({'label': 'LinkedIn', 'url': url})

    github = re.search(r"(?:https?://)?(?:www\.)?github\.com/[\w\-]+", text, re.IGNORECASE)
    if github:
        url = github.group()
        if not url.startswith('http'):
            url = 'https://' + url
        links.append({'label': 'GitHub', 'url': url})

    return links



@app.route("/")
def resume():
    return render_template("resume.html")

@app.route("/pred",methods=["POST"])
def pred():
    try:
        if 'resume' in request.files:
            file = request.files["resume"]
            filename= file.filename
            mode = request.form.get("mode", "single")
            
            if mode == "bulk":
                job_requirements = request.form.get("job_requirements", "").strip()
                min_experience = float(request.form.get("min_experience", 0) or 0)
                req_skills = set([s.lower() for s in extract_skills_from_resume(job_requirements)])
                
                if filename.endswith('.csv'):
                    try:
                        df = pd.read_csv(file)
                    except:
                        file.seek(0)
                        try:
                            df = pd.read_csv(file, encoding='latin1')
                        except:
                            file.seek(0)
                            df = pd.read_csv(file, encoding='utf-8', errors='ignore')
                elif filename.endswith('.xlsx'):
                    df = pd.read_excel(file)
                else:
                    return render_template('resume.html', message='Invalid file format for bulk. Please upload CSV or XLSX.')
                
                # Improved text column detection with exclusions
                text_col = None
                ignore_keywords = ['email', 'id', 'phone', 'mobile', 'name', 'address', 'date', 'url', 'link', 'category', 'designation', 'jobtitle', 'job title', 'role', 'profile']
                
                # Priority 1: Direct matches for resume/text
                for col in df.columns:
                    col_name = str(col).lower()
                    if any(k in col_name for k in ['resume', 'text', 'description', 'content', 'cv', 'resume_str', 'resume_text']):
                        if not any(ik in col_name for ik in ignore_keywords):
                            text_col = col
                            break
                
                # Priority 2: Longest text column (excluding ignored ones)
                if not text_col and len(df.columns) > 0:
                    max_len = 0
                    for col in df.columns:
                        col_name = str(col).lower()
                        if not any(ik in col_name for ik in ignore_keywords):
                            avg_len = df[col].astype(str).str.len().mean()
                            if avg_len > max_len:
                                max_len = avg_len
                                text_col = col
                
                # Final Fallback: First column if nothing else found
                if not text_col:
                    text_col = df.columns[0]
                    
                id_col = None
                category_col = None
                email_col = None
                phone_col = None
                location_col = None
                
                for col in df.columns:
                    col_lower = str(col).lower()
                    if col_lower in ['id', 'name', 'candidate', 'candidate name', 'applicant', 'candidate id']:
                        id_col = col
                    if col_lower in ['jobtitle', 'job title', 'category', 'designation', 'role']:
                        category_col = col
                    if col_lower in ['email', 'e-mail', 'mail']:
                        email_col = col
                    if col_lower in ['phone', 'contact', 'mobile', 'number', 'phone number']:
                        phone_col = col
                    if col_lower in ['location', 'address', 'city', 'region']:
                        location_col = col
                    
                bulk_results = []
                req_lower = job_requirements.lower()
                
                for index, row in df.iterrows():
                    # Robust search: Combine ALL columns in the row into one string
                    row_text = " ".join(row.astype(str).values).lower()
                    
                    text = str(row[text_col])
                    if pd.isna(text) or text.strip() == "" or text.strip().lower() == "nan":
                        text = row_text
                        
                    # Extract Contact Info & Candidate Name
                    email = str(row[email_col]) if email_col and not pd.isna(row[email_col]) else extract_email_from_resume(text)
                    phone = str(row[phone_col]) if phone_col and not pd.isna(row[phone_col]) else extract_contact_number_from_resume(text)
                    location = str(row[location_col]) if location_col and not pd.isna(row[location_col]) else extract_location_from_resume(text)
                    experience = extract_experience_from_resume(text)

                    # Extract Candidate Name (falling back to CSV ID or Candidate #X)
                    extracted_name = extract_name_from_resume(text, email=email)
                    if id_col and not pd.isna(row[id_col]):
                        display_name = str(row[id_col])
                    elif extracted_name:
                        display_name = extracted_name
                    else:
                        display_name = f"Candidate #{index + 1}"

                    # AI Model Prediction based on actual text
                    predicted_category = predict_category(text)
                    if (not predicted_category or predicted_category == "UNKNOWN") and category_col and not pd.isna(row[category_col]):
                        predicted_category = str(row[category_col]).upper()
                        
                    candidate_skills = extract_skills_from_resume(text)
                    cand_skills_set = set([s.lower() for s in candidate_skills])
                    
                    # Calculate Matched Skills for Leaderboard Display (Exact Skill Match)
                    matched_skills = []
                    if len(req_skills) > 0:
                        matched_skills = [s for s in candidate_skills if s.lower() in req_skills]
                    else:
                        matched_skills = candidate_skills[:4]

                    # Calculate Match Score
                    match_score = 0
                    
                    if len(req_skills) > 0:
                        overlap = req_skills.intersection(cand_skills_set)
                        if len(overlap) > 0:
                            skill_score = int((len(overlap) / len(req_skills)) * 100)
                            match_score = skill_score
                        else:
                            # 0 matching skills = 0% match score
                            match_score = 0
                    
                    # Direct Word-Boundary Text Search across row text
                    if job_requirements and re.search(r'\b' + re.escape(req_lower) + r'\b', row_text):
                        match_score = max(match_score, 95)
                    
                    match_score = int(min(match_score, 100))
                    
                    # Apply Minimum Experience Filter
                    cand_exp_years = parse_experience_years(experience)
                    if min_experience > 0 and cand_exp_years < min_experience:
                        match_score = 0
                    
                    if not job_requirements or match_score > 0:
                        bulk_results.append({
                            "resume_snippet": display_name,
                            "email": email,
                            "phone": phone,
                            "location": location,
                            "experience": experience,
                            "matched_skills": matched_skills,
                            "category": predicted_category,
                            "match_score": match_score
                        })
                    
                    # Garbage collect periodically during bulk processing
                    if index % 5 == 0:
                        gc.collect()
                
                gc.collect()
                bulk_results = sorted(bulk_results, key=lambda x: x['match_score'], reverse=True)
                
                if len(bulk_results) == 0 and job_requirements:
                    debug_info = f" (Searching in column: '{text_col}')"
                    return render_template('resume.html', message='No candidates matched your job requirements.' + debug_info)
                
                return render_template('resume.html', bulk_results=bulk_results)

            else:
                if filename.endswith('.pdf'):
                    text = pdf_to_text(file)
                elif filename.endswith('.txt'):
                    text = file.read().decode('utf-8')
                else:
                    return render_template('resume.html',message = 'Invalid file format, Please upload a PDF or TXT file..')

                job_requirements = request.form.get("job_requirements", "").strip()
                match_score = 0
                if job_requirements:
                    req_skills = set([s.lower() for s in extract_skills_from_resume(job_requirements)])
                    candidate_skills = extract_skills_from_resume(text)
                    cand_skills_set = set([s.lower() for s in candidate_skills])
                    req_lower = job_requirements.lower()
                    
                    if len(req_skills) > 0:
                        overlap = req_skills.intersection(cand_skills_set)
                        match_score = int((len(overlap) / len(req_skills)) * 100)
                    
                    if req_lower in text.lower():
                        match_score = max(match_score, 95)

                predicted_category = predict_category(text)
                recommend_job = job_recommendation(text)
                phone = extract_contact_number_from_resume(text)
                email = extract_email_from_resume(text)
                extracted_skills = extract_skills_from_resume(text)
                extracted_education = extract_education_from_resume(text)
                name = extract_name_from_resume(text, email=email)
                experience = extract_experience_from_resume(text)
                location = extract_location_from_resume(text)
                links = extract_links_from_resume(text)

                return render_template('resume.html', 
                                     predicted_category=predicted_category, 
                                     recommend_job=recommend_job, 
                                     phone=phone, name=name, email=email, 
                                     extracted_skills=extracted_skills, 
                                     extracted_education=extracted_education,
                                     experience=experience,
                                     location=location,
                                     links=links,
                                     match_score=match_score)
        else:
            return render_template('resume.html', message="No resume file uploaded")
    except Exception as e:
        import traceback
        error_msg = f"Error: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)
        return render_template('resume.html', message=f"Internal Error: {str(e)}. Check logs for details.")

# --- HRMS REST API Endpoints ---
@app.route('/api/parse-resume', methods=['POST'])
def api_parse_resume():
    try:
        if 'resume' not in request.files:
            return jsonify({'status': 'error', 'message': 'No resume file provided'}), 400
            
        file = request.files['resume']
        filename = file.filename.lower()
        
        if filename.endswith('.pdf'):
            text = pdf_to_text(file)
        elif filename.endswith('.txt'):
            text = file.read().decode('utf-8')
        else:
            return jsonify({'status': 'error', 'message': 'Unsupported file format'}), 400

        email = extract_email_from_resume(text)
        data = {
            'name': extract_name_from_resume(text, email=email),
            'email': email,
            'phone': extract_contact_number_from_resume(text),
            'location': extract_location_from_resume(text),
            'experience': extract_experience_from_resume(text),
            'skills': extract_skills_from_resume(text),
            'education': extract_education_from_resume(text),
            'links': extract_links_from_resume(text),
            'predicted_category': predict_category(text),
            'recommended_job': job_recommendation(text)
        }
        
        return jsonify({'status': 'success', 'data': data})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/match-resumes', methods=['POST'])
def api_match_resumes():
    try:
        if 'resume' not in request.files:
            return jsonify({'status': 'error', 'message': 'No bulk file provided'}), 400
            
        file = request.files['resume']
        job_requirements = request.form.get("job_requirements", "").strip()
        min_experience = float(request.form.get("min_experience", 0) or 0)
        filename = file.filename.lower()

        if filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif filename.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file)
        else:
            return jsonify({'status': 'error', 'message': 'Please upload CSV or Excel file'}), 400

        text_col = None
        for col in df.columns:
            if any(term in str(col).lower() for term in ['resume', 'text', 'cv', 'description']):
                text_col = col
                break
        if not text_col:
            text_col = df.columns[0]

        results = []
        for index, row in df.iterrows():
            text = str(row[text_col])
            if len(text.strip()) > 5:
                # Check for explicit metadata columns
                name_col = next((c for c in df.columns if 'name' in str(c).lower()), None)
                email_col = next((c for c in df.columns if 'email' in str(c).lower()), None)
                phone_col = next((c for c in df.columns if 'phone' in str(c).lower() or 'contact' in str(c).lower()), None)

                email = str(row[email_col]).strip() if email_col and pd.notna(row[email_col]) else extract_email_from_resume(text)
                name = str(row[name_col]).strip() if name_col and pd.notna(row[name_col]) else extract_name_from_resume(text, email=email)
                phone = str(row[phone_col]).strip() if phone_col and pd.notna(row[phone_col]) else extract_contact_number_from_resume(text)
                exp_str = extract_experience_from_resume(text)

                cand_skills = extract_skills_from_resume(text)
                match_score = 0
                
                if job_requirements:
                    req_skills = set([s.lower() for s in extract_skills_from_resume(job_requirements)])
                    cand_skills_set = set([s.lower() for s in cand_skills])
                    if len(req_skills) > 0:
                        overlap = req_skills.intersection(cand_skills_set)
                        if len(overlap) > 0:
                            match_score = int((len(overlap) / len(req_skills)) * 100)
                        else:
                            match_score = 0

                # Minimum Experience Check
                cand_exp_years = parse_experience_years(exp_str)
                if min_experience > 0 and cand_exp_years < min_experience:
                    match_score = 0

                results.append({
                    'rank': index + 1,
                    'name': name,
                    'email': email,
                    'phone': phone,
                    'location': extract_location_from_resume(text),
                    'experience': extract_experience_from_resume(text),
                    'matched_skills': cand_skills,
                    'predicted_category': predict_category(text),
                    'match_score': match_score
                })

        results = sorted(results, key=lambda x: x['match_score'], reverse=True)
        return jsonify({'status': 'success', 'data': results})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

if __name__=="__main__":
    app.run(debug=True)