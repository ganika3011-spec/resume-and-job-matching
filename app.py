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
    get_non_name_words,
    get_non_skill_words,
    get_role_config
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

def get_match_status(match_score):
    if match_score >= 70:
        return "Matched"
    elif match_score >= 40:
        return "Partial Match"
    else:
        return "Not Matched"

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

def extract_smart_job_profile(text):
    if not text:
        return "Software Engineer"
    text_low = text.lower()
    role_cfg = get_role_config()
    
    # 1. Check explicit title declarations in top section of resume
    lines = [line.strip() for line in text.split('\n') if line.strip()][:15]
    top_block = " ".join(lines).lower()
    
    for pattern, title in role_cfg.get('title_rules', []):
        if re.search(pattern, top_block):
            return title
            
    # 2. Check technical skill signature clusters if top section lacks explicit title
    words = set(re.findall(r'\b[a-z0-9#-.]+\b', text_low))
    skill_clusters = role_cfg.get('skill_clusters', {})
    
    for title, cluster_skills in skill_clusters.items():
        cluster_set = set([s.lower() for s in cluster_skills])
        if len(cluster_set.intersection(words)) >= 1:
            if title in ["Generative AI Engineer", "Data Engineer"] or len(cluster_set.intersection(words)) >= 2:
                return title

    for pattern, title in role_cfg.get('title_rules', []):
        if re.search(pattern, text_low):
            return title
            
    # 3. Fallback to ML model
    raw_rec = job_recommendation(text)
    if raw_rec and raw_rec.lower() not in ['retirement planner', 'unknown']:
        return raw_rec
    return "Software Engineer"

def detect_target_role_from_requirements(req_text):
    if not req_text:
        return None
    req_low = req_text.lower()
    role_cfg = get_role_config()
    
    for pattern, role in role_cfg.get('target_roles', []):
        if re.search(pattern, req_low):
            return role
    return None

def calculate_role_similarity(cand_profile, target_role):
    if not cand_profile or not target_role:
        return 100
    cp = cand_profile.lower().strip()
    tr = target_role.lower().strip()
    
    if cp == tr:
        return 100
        
    role_cfg = get_role_config()
    role_families = role_cfg.get('role_families', [])
    
    for family in role_families:
        family_set = set([r.lower() for r in family])
        if cp in family_set and tr in family_set:
            return 85
            
    genai_family = {'generative ai engineer', 'llm engineer', 'genai engineer', 'gen ai engineer', 'rag engineer'}
    aiml_family = {'ai/ml engineer', 'ml engineer', 'ai engineer', 'machine learning engineer', 'applied ai engineer'}
    
    if (cp in genai_family and tr in aiml_family) or (cp in aiml_family and tr in genai_family):
        return 60
        
    return 15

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
    nlp_model = get_spacy_nlp()
    
    all_skills = get_all_skills()
    display_map = get_skills_display_map()
    non_skill_words = get_non_skill_words()
    non_name_words = get_non_name_words()
    
    # Exclude common non-skill entities (locations, degrees, headers, filler words)
    ignore_terms = {
        'summary', 'experience', 'education', 'skills', 'location', 'phone', 'email', 'address',
        'mumbai', 'delhi', 'bangalore', 'pune', 'hyderabad', 'chennai', 'kolkata', 'india',
        'maharashtra', 'bombay', 'computer', 'science', 'engineering', 'techcorp', 'company',
        'b.tech', 'm.tech', 'btech', 'mtech', 'bca', 'mca', 'iit', 'nit', 'university', 'college',
        'project', 'projects', 'aarav', 'sharma', 'noida', 'ncr', 'technical', 'professional',
        'solutions', 'technologies', 'technology', 'system', 'tools', 'wrote', 'period', 'jan',
        'jul', 'doc', 'concepts', 'foundations', 'framework', 'frameworks', 'development',
        'information', 'institute', 'management', 'remote', 'personal', 'profile', 'history'
    }
    ignore_terms.update(non_skill_words)
    ignore_terms.update(non_name_words)
    
    # 0. SpaCy entity extraction to block candidate names, locations, dates
    doc_full = nlp_model(text[:4000]) if len(text) > 4000 else nlp_model(text)
    for ent in doc_full.ents:
        if ent.label_ in ['PERSON', 'GPE', 'LOC', 'DATE', 'ORG']:
            ent_text_low = ent.text.lower().strip()
            # If the entity is not an explicit skill (e.g. "AWS" or "Python"), block its word tokens
            if ent_text_low not in all_skills:
                for w in re.findall(r'\b[A-Za-z0-9]+\b', ent_text_low):
                    if w not in all_skills:
                        ignore_terms.add(w)

    # Block candidate name words from top 5 lines
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if len(lines) > 3:
        for l in lines[:5]:
            if not any(c in l for c in ['@', 'http', ':']) and not any(c.isdigit() for c in l):
                for w in re.findall(r'\b[A-Za-z]+\b', l):
                    w_low = w.lower()
                    if w_low not in all_skills:
                        ignore_terms.add(w_low)

    # 1. Base Dictionary Match (from config/skills.json)
    sorted_skills = sorted(list(all_skills), key=len, reverse=True)
    if sorted_skills:
        pattern = r"\b(?:{})\b".format("|".join(map(re.escape, sorted_skills)))
        matches = re.finditer(pattern, text, re.IGNORECASE)
        for match in matches:
            sk_lower = match.group().lower()
            if sk_lower not in ignore_terms:
                extracted.add(display_map.get(sk_lower, sk_lower.title()))

    # 2. Section-Aware Extraction (Skills/Technical Skills section)
    section_patterns = [
        r"(?:skills|technical skills|technologies|tools|competencies|tech stack)[\s:-]*\n?([\s\S]{1,500}?)(?=\n[A-Z\s]{4,}|\Z)",
    ]
    
    for sect_pat in section_patterns:
        match = re.search(sect_pat, text, re.IGNORECASE)
        if match:
            skills_block = match.group(1)
            tokens = re.split(r'[,•|;\n]+', skills_block)
            for token in tokens:
                clean_tok = token.strip()
                clean_tok = re.sub(r'^[^\w]+', '', clean_tok).strip()
                tok_low = clean_tok.lower()
                if 2 <= len(clean_tok) <= 30 and not any(c in clean_tok for c in ['@', 'http', ':']):
                    if tok_low in all_skills:
                        extracted.add(display_map.get(tok_low, clean_tok))
                    elif tok_low not in ignore_terms:
                        if any(c in clean_tok for c in ['+', '#', '.', '/']) or clean_tok.endswith('.js'):
                            extracted.add(display_map.get(tok_low, clean_tok))

    # 3. Controlled Tech Syntax Recognition (e.g. Next.js, C++, CI/CD, PyTorch)
    tech_syntax_pattern = r"\b(?:[A-Z][a-zA-Z0-9#+.]+\.js|[A-Z][a-zA-Z0-9#+.]+\.py|[A-Za-z0-9]+\.net|C\+\+|C#|CI/CD|PL/SQL|RESTful|GraphQL)\b"
    tech_matches = re.finditer(tech_syntax_pattern, text, re.IGNORECASE)
    
    for match in tech_matches:
        term = match.group().strip()
        t_lower = term.lower()
        if len(term) >= 2 and t_lower not in ignore_terms:
            extracted.add(display_map.get(t_lower, term))

    # Final filtering and display mapping pass
    final_skills = set()
    lowered_seen = set()
    for sk in sorted(list(extracted), key=len, reverse=True):
        sk_low = sk.lower()
        if sk_low not in lowered_seen and sk_low not in ignore_terms:
            lowered_seen.add(sk_low)
            final_skills.add(display_map.get(sk_low, sk))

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
                if job_requirements:
                    all_skills = get_all_skills()
                    req_low = job_requirements.lower()
                    for s in all_skills:
                        if re.search(r'\b' + re.escape(s) + r'\b', req_low):
                            req_skills.add(s.lower())
                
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
                job_profile_col = None
                email_col = None
                phone_col = None
                location_col = None
                
                for col in df.columns:
                    col_lower = str(col).lower().replace(' ', '_')
                    if col_lower in ['id', 'name', 'candidate', 'candidate_name', 'applicant', 'candidate_id']:
                        id_col = col
                    if col_lower in ['category', 'predicted_category']:
                        category_col = col
                    if col_lower in ['job_profile', 'jobprofile', 'current_title', 'title', 'designation', 'role', 'jobtitle']:
                        job_profile_col = col
                    if col_lower in ['email', 'e-mail', 'mail']:
                        email_col = col
                    if col_lower in ['phone', 'contact', 'mobile', 'number', 'phone_number']:
                        phone_col = col
                    if col_lower in ['location', 'address', 'city', 'region']:
                        location_col = col
                    
                bulk_results = []
                req_lower = job_requirements.lower()
                
                for index, row in df.iterrows():
                    # Robust search: Combine ALL columns in the row into one string
                    row_text = " ".join([str(val) for val in row.values if pd.notna(val) and str(val).strip().lower() != 'nan']).lower()
                    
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
                    
                    # Extract Smart Job Profile (preferring explicit CSV column if present)
                    if job_profile_col and not pd.isna(row[job_profile_col]) and str(row[job_profile_col]).strip() not in ['', 'nan', 'NaN']:
                        job_profile = str(row[job_profile_col]).strip()
                    else:
                        job_profile = extract_smart_job_profile(text)

                    target_role = detect_target_role_from_requirements(job_requirements)

                    # Calculate Matched Skills for Leaderboard Display
                    matched_skills = []
                    if len(req_skills) > 0:
                        for s in candidate_skills:
                            if s.lower() in req_skills and s not in matched_skills:
                                matched_skills.append(s)
                        for rs in req_skills:
                            if re.search(r'\b' + re.escape(rs) + r'\b', row_text):
                                proper_s = rs.title()
                                for s in candidate_skills:
                                    if s.lower() == rs:
                                        proper_s = s
                                        break
                                if proper_s not in matched_skills:
                                    matched_skills.append(proper_s)
                    else:
                        matched_skills = candidate_skills[:4]

                    # Strict Dual Matching (BOTH Job Profile + Skills MUST match)
                    role_score = calculate_role_similarity(job_profile, target_role) if target_role else 100
                    
                    if len(req_skills) > 0:
                        skill_score = int((len(matched_skills) / len(req_skills)) * 100)
                        skill_score = min(skill_score, 100)
                    else:
                        skill_score = 100

                    # Hard Cap / Gate Enforcement:
                    if target_role and role_score < 50:
                        match_score = min(skill_score, 25)
                    elif len(req_skills) > 0 and len(matched_skills) == 0:
                        match_score = 0
                    elif target_role and len(req_skills) > 0:
                        match_score = int(0.50 * skill_score + 0.50 * role_score)
                    elif target_role:
                        match_score = role_score
                    elif len(req_skills) > 0:
                        match_score = skill_score
                    else:
                        match_score = 75

                    # Apply Minimum Experience Filter
                    cand_exp_years = parse_experience_years(experience)
                    if min_experience > 0 and cand_exp_years < min_experience:
                        match_score = 0

                    match_score = int(min(match_score, 100))
                    match_status = get_match_status(match_score)

                    if not job_requirements or match_score > 0:
                        bulk_results.append({
                            "resume_snippet": display_name,
                            "email": email,
                            "phone": phone,
                            "location": location,
                            "experience": experience,
                            "job_profile": job_profile,
                            "matched_skills": matched_skills,
                            "category": predicted_category,
                            "match_status": match_status,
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
                                     match_status=get_match_status(match_score) if job_requirements else None,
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
                cand_skills_set = set([s.lower() for s in cand_skills])
                job_prof = extract_smart_job_profile(text)
                target_role = detect_target_role_from_requirements(job_requirements)
                role_score = calculate_role_similarity(job_prof, target_role) if target_role else 100
                
                req_skills = set()
                matched_skills = []
                if job_requirements:
                    req_skills = set([s.lower() for s in extract_skills_from_resume(job_requirements)])
                    all_skills = get_all_skills()
                    for s in all_skills:
                        if re.search(r'\b' + re.escape(s) + r'\b', job_requirements.lower()):
                            req_skills.add(s.lower())

                if len(req_skills) > 0:
                    for s in cand_skills:
                        if s.lower() in req_skills and s not in matched_skills:
                            matched_skills.append(s)
                    skill_score = int((len(matched_skills) / len(req_skills)) * 100)
                    skill_score = min(skill_score, 100)
                else:
                    skill_score = 100
                    matched_skills = cand_skills[:4]

                if target_role and role_score < 50:
                    match_score = min(skill_score, 25)
                elif len(req_skills) > 0 and len(matched_skills) == 0:
                    match_score = 0
                elif target_role and len(req_skills) > 0:
                    match_score = int(0.50 * skill_score + 0.50 * role_score)
                elif target_role:
                    match_score = role_score
                elif len(req_skills) > 0:
                    match_score = skill_score
                else:
                    match_score = 75

                # Minimum Experience Check
                cand_exp_years = parse_experience_years(exp_str)
                if min_experience > 0 and cand_exp_years < min_experience:
                    match_score = 0

                match_score = int(min(match_score, 100))
                results.append({
                    'rank': index + 1,
                    'name': name,
                    'email': email,
                    'phone': phone,
                    'location': extract_location_from_resume(text),
                    'experience': extract_experience_from_resume(text),
                    'job_profile': job_prof,
                    'matched_skills': cand_skills,
                    'predicted_category': predict_category(text),
                    'match_status': get_match_status(match_score),
                    'match_score': match_score
                })

        results = sorted(results, key=lambda x: x['match_score'], reverse=True)
        return jsonify({'status': 'success', 'data': results})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

if __name__=="__main__":
    app.run(debug=True)