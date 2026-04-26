from flask import Flask,request,render_template
import pickle
import fitz # PyMuPDF
import spacy
import re
import pandas as pd
import io

app = Flask(__name__)

import gc

# Global variables for models (Lazy Loaded)
rf_classifier_categorization = pickle.load(open("models/rf_classifier_categorization.pkl",'rb'))
tfid_vectorizer_categorization= pickle.load(open("models/tfid_vectorizer_categorization.pkl",'rb'))

# Force single thread to save RAM
if hasattr(rf_classifier_categorization, 'n_jobs'):
    rf_classifier_categorization.n_jobs = 1

# Explicitly collect garbage after loading large models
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

import re

def extract_contact_number_from_resume(text):
    contact_number = None

    # Use regex pattern to find a potential contact number
    pattern = r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
    match = re.search(pattern, text)
    if match:
        contact_number = match.group()

    return contact_number

def extract_email_from_resume(text):
    email = None

    # Use regex pattern to find a potential email address
    pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    match = re.search(pattern, text)
    if match:
        email = match.group()

    return email

def extract_skills_from_resume(text):
    # List of predefined skills
    skills_list = [
        'Data Science', 'HR', 'Advocate', 'Arts', 'Web Designing', 'Mechanical Engineer', 'Sales', 'Health and fitness', 
        'Civil Engineer', 'Java Developer', 'Business Analyst', 'SAP Developer', 'Automation Testing', 
        'Electrical Engineering', 'Operations Manager', 'Python Developer', 'DevOps Engineer', 
        'Network Security Engineer', 'PMO', 'Database', 'Hadoop', 'ETL Developer', 'DotNet Developer', 
        'Blockchain', 'Testing',
        'Full Stack Developer', 'Frontend Developer', 'Backend Developer', 'Web Developer',
        'Python', 'Data Analysis', 'Machine Learning', 'Communication', 'Project Management', 'Deep Learning', 'SQL',
        'Tableau',
        'Java', 'C++', 'JavaScript', 'HTML', 'CSS', 'React', 'Angular', 'Node.js', 'MongoDB', 'Express.js', 'Git',
        'Research', 'Statistics', 'Quantitative Analysis', 'Qualitative Analysis', 'SPSS', 'R', 'Data Visualization',
        'Matplotlib',
        'Seaborn', 'Plotly', 'Pandas', 'Numpy', 'Scikit-learn', 'TensorFlow', 'Keras', 'PyTorch', 'NLTK', 'Text Mining',
        'Natural Language Processing', 'Computer Vision', 'Image Processing', 'OCR', 'Speech Recognition',
        'Recommendation Systems',
        'Collaborative Filtering', 'Content-Based Filtering', 'Reinforcement Learning', 'Neural Networks',
        'Convolutional Neural Networks',
        'Recurrent Neural Networks', 'Generative Adversarial Networks', 'XGBoost', 'Random Forest', 'Decision Trees',
        'Support Vector Machines',
        'Linear Regression', 'Logistic Regression', 'K-Means Clustering', 'Hierarchical Clustering', 'DBSCAN',
        'Association Rule Learning',
        'Apache Hadoop', 'Apache Spark', 'MapReduce', 'Hive', 'HBase', 'Apache Kafka', 'Data Warehousing', 'ETL',
        'Big Data Analytics',
        'Cloud Computing', 'Amazon Web Services (AWS)', 'Microsoft Azure', 'Google Cloud Platform (GCP)', 'Docker',
        'Kubernetes', 'Linux',
        'Shell Scripting', 'Cybersecurity', 'Network Security', 'Penetration Testing', 'Firewalls', 'Encryption',
        'Malware Analysis',
        'Digital Forensics', 'CI/CD', 'DevOps', 'Agile Methodology', 'Scrum', 'Kanban', 'Continuous Integration',
        'Continuous Deployment',
        'Software Development', 'Web Development', 'Mobile Development', 'Backend Development', 'Frontend Development',
        'Full-Stack Development',
        'UI/UX Design', 'Responsive Design', 'Wireframing', 'Prototyping', 'User Testing', 'Adobe Creative Suite',
        'Photoshop', 'Illustrator',
        'InDesign', 'Figma', 'Sketch', 'Zeplin', 'InVision', 'Product Management', 'Market Research',
        'Customer Development', 'Lean Startup',
        'Business Development', 'Sales', 'Marketing', 'Content Marketing', 'Social Media Marketing', 'Email Marketing',
        'SEO', 'SEM', 'PPC',
        'Google Analytics', 'Facebook Ads', 'LinkedIn Ads', 'Lead Generation', 'Customer Relationship Management (CRM)',
        'Salesforce',
        'HubSpot', 'Zendesk', 'Intercom', 'Customer Support', 'Technical Support', 'Troubleshooting',
        'Ticketing Systems', 'ServiceNow',
        'ITIL', 'Quality Assurance', 'Manual Testing', 'Automated Testing', 'Selenium', 'JUnit', 'Load Testing',
        'Performance Testing',
        'Regression Testing', 'Black Box Testing', 'White Box Testing', 'API Testing', 'Mobile Testing',
        'Usability Testing', 'Accessibility Testing',
        'Cross-Browser Testing', 'Agile Testing', 'User Acceptance Testing', 'Software Documentation',
        'Technical Writing', 'Copywriting',
        'Editing', 'Proofreading', 'Content Management Systems (CMS)', 'WordPress', 'Joomla', 'Drupal', 'Magento',
        'Shopify', 'E-commerce',
        'Payment Gateways', 'Inventory Management', 'Supply Chain Management', 'Logistics', 'Procurement',
        'ERP Systems', 'SAP', 'Oracle',
        'Microsoft Dynamics', 'Tableau', 'Power BI', 'QlikView', 'Looker', 'Data Warehousing', 'ETL',
        'Data Engineering', 'Data Governance',
        'Data Quality', 'Master Data Management', 'Predictive Analytics', 'Prescriptive Analytics',
        'Descriptive Analytics', 'Business Intelligence',
        'Dashboarding', 'Reporting', 'Data Mining', 'Web Scraping', 'API Integration', 'RESTful APIs', 'GraphQL',
        'SOAP', 'Microservices',
        'Serverless Architecture', 'Lambda Functions', 'Event-Driven Architecture', 'Message Queues', 'GraphQL',
        'Socket.io', 'WebSockets',
        'Ruby', 'Ruby on Rails', 'PHP', 'Symfony', 'Laravel', 'CakePHP', 'Zend Framework', 'ASP.NET', 'C#',
        'VB.NET', 'ASP.NET MVC', 'Entity Framework',
        'Spring', 'Hibernate', 'Struts', 'Kotlin', 'Swift', 'Objective-C', 'iOS Development', 'Android Development',
        'Flutter', 'React Native', 'Ionic',
        'Mobile UI/UX Design', 'Material Design', 'SwiftUI', 'RxJava', 'RxSwift', 'Django', 'Flask', 'FastAPI',
        'Falcon', 'Tornado', 'WebSockets',
        'GraphQL', 'RESTful Web Services', 'SOAP', 'Microservices Architecture', 'Serverless Computing', 'AWS Lambda',
        'Google Cloud Functions',
        'Azure Functions', 'Server Administration', 'System Administration', 'Network Administration',
        'Database Administration', 'MySQL', 'PostgreSQL',
        'SQLite', 'Microsoft SQL Server', 'Oracle Database', 'NoSQL', 'MongoDB', 'Cassandra', 'Redis', 'Elasticsearch',
        'Firebase', 'Google Analytics',
        'Google Tag Manager', 'Adobe Analytics', 'Marketing Automation', 'Customer Data Platforms', 'Segment',
        'Salesforce Marketing Cloud', 'HubSpot CRM',
        'Zapier', 'IFTTT', 'Workflow Automation', 'Robotic Process Automation (RPA)', 'UI Automation',
        'Natural Language Generation (NLG)',
        'Virtual Reality (VR)', 'Augmented Reality (AR)', 'Mixed Reality (MR)', 'Unity', 'Unreal Engine', '3D Modeling',
        'Animation', 'Motion Graphics',
        'Game Design', 'Game Development', 'Level Design', 'Unity3D', 'Unreal Engine 4', 'Blender', 'Maya',
        'Adobe After Effects', 'Adobe Premiere Pro',
        'Final Cut Pro', 'Video Editing', 'Audio Editing', 'Sound Design', 'Music Production', 'Digital Marketing',
        'Content Strategy', 'Conversion Rate Optimization (CRO)',
        'A/B Testing', 'Customer Experience (CX)', 'User Experience (UX)', 'User Interface (UI)', 'Persona Development',
        'User Journey Mapping', 'Information Architecture (IA)',
        'Wireframing', 'Prototyping', 'Usability Testing', 'Accessibility Compliance', 'Internationalization (I18n)',
        'Localization (L10n)', 'Voice User Interface (VUI)',
        'Chatbots', 'Natural Language Understanding (NLU)', 'Speech Synthesis', 'Emotion Detection',
        'Sentiment Analysis', 'Image Recognition', 'Object Detection',
        'Facial Recognition', 'Gesture Recognition', 'Document Recognition', 'Fraud Detection',
        'Cyber Threat Intelligence', 'Security Information and Event Management (SIEM)',
        'Vulnerability Assessment', 'Incident Response', 'Forensic Analysis', 'Security Operations Center (SOC)',
        'Identity and Access Management (IAM)', 'Single Sign-On (SSO)',
        'Multi-Factor Authentication (MFA)', 'Blockchain', 'Cryptocurrency', 'Decentralized Finance (DeFi)',
        'Smart Contracts', 'Web3', 'Non-Fungible Tokens (NFTs)']


    skills = []
    
    # Sort by length descending for greedy matching
    sorted_skills = sorted(skills_list, key=len, reverse=True)
    pattern = r"\b(?:{})\b".format("|".join(map(re.escape, sorted_skills)))
    
    matches = re.finditer(pattern, text, re.IGNORECASE)
    found_skills_lower = set(match.group().lower() for match in matches)
    
    for skill in skills_list:
        if skill.lower() in found_skills_lower:
            skills.append(skill)

    return skills

def extract_education_from_resume(text):
    education = []

    # List of education keywords to match against
    education_keywords = [
        'Computer Science', 'Information Technology', 'Software Engineering', 'Electrical Engineering', 'Mechanical Engineering', 'Civil Engineering',
        'Chemical Engineering', 'Biomedical Engineering', 'Aerospace Engineering', 'Nuclear Engineering', 'Industrial Engineering', 'Systems Engineering',
        'Environmental Engineering', 'Petroleum Engineering', 'Geological Engineering', 'Marine Engineering', 'Robotics Engineering', 'Biotechnology',
        'Biochemistry', 'Microbiology', 'Genetics', 'Molecular Biology', 'Bioinformatics', 'Neuroscience', 'Biophysics', 'Biostatistics', 'Pharmacology',
        'Physiology', 'Anatomy', 'Pathology', 'Immunology', 'Epidemiology', 'Public Health', 'Health Administration', 'Nursing', 'Medicine', 'Dentistry',
        'Pharmacy', 'Veterinary Medicine', 'Medical Technology', 'Radiography', 'Physical Therapy', 'Occupational Therapy', 'Speech Therapy', 'Nutrition',
        'Sports Science', 'Kinesiology', 'Exercise Physiology', 'Sports Medicine', 'Rehabilitation Science', 'Psychology', 'Counseling', 'Social Work',
        'Sociology', 'Anthropology', 'Criminal Justice', 'Political Science', 'International Relations', 'Economics', 'Finance', 'Accounting', 'Business Administration',
        'Management', 'Marketing', 'Entrepreneurship', 'Hospitality Management', 'Tourism Management', 'Supply Chain Management', 'Logistics Management',
        'Operations Management', 'Human Resource Management', 'Organizational Behavior', 'Project Management', 'Quality Management', 'Risk Management',
        'Strategic Management', 'Public Administration', 'Urban Planning', 'Architecture', 'Interior Design', 'Landscape Architecture', 'Fine Arts',
        'Visual Arts', 'Graphic Design', 'Fashion Design', 'Industrial Design', 'Product Design', 'Animation', 'Film Studies', 'Media Studies',
        'Communication Studies', 'Journalism', 'Broadcasting', 'Creative Writing', 'English Literature', 'Linguistics', 'Translation Studies',
        'Foreign Languages', 'Modern Languages', 'Classical Studies', 'History', 'Archaeology', 'Philosophy', 'Theology', 'Religious Studies',
        'Ethics', 'Education', 'Early Childhood Education', 'Elementary Education', 'Secondary Education', 'Special Education', 'Higher Education',
        'Adult Education', 'Distance Education', 'Online Education', 'Instructional Design', 'Curriculum Development',
        'Library Science', 'Information Science', 'Computer Engineering', 'Software Development', 'Cybersecurity', 'Information Security',
        'Network Engineering', 'Data Science', 'Data Analytics', 'Business Analytics', 'Operations Research', 'Decision Sciences',
        'Human-Computer Interaction', 'User Experience Design', 'User Interface Design', 'Digital Marketing', 'Content Strategy',
        'Brand Management', 'Public Relations', 'Corporate Communications', 'Media Production', 'Digital Media', 'Web Development',
        'Mobile App Development', 'Game Development', 'Virtual Reality', 'Augmented Reality', 'Blockchain Technology', 'Cryptocurrency',
        'Digital Forensics', 'Forensic Science', 'Criminalistics', 'Crime Scene Investigation', 'Emergency Management', 'Fire Science',
        'Environmental Science', 'Climate Science', 'Meteorology', 'Geography', 'Geomatics', 'Remote Sensing', 'Geoinformatics',
        'Cartography', 'GIS (Geographic Information Systems)', 'Environmental Management', 'Sustainability Studies', 'Renewable Energy',
        'Green Technology', 'Ecology', 'Conservation Biology', 'Wildlife Biology', 'Zoology']

    # Sort by length descending
    sorted_edu = sorted(education_keywords, key=len, reverse=True)
    pattern = r"\b(?:{})\b".format("|".join(map(re.escape, sorted_edu)))
    
    matches = re.finditer(pattern, text, re.IGNORECASE)
    found_edu_lower = set(match.group().lower() for match in matches)
    
    for edu in education_keywords:
        if edu.lower() in found_edu_lower:
            education.append(edu)

    return education

def extract_name_from_resume(text):
    # Use SpaCy NER to find PERSON entities
    nlp_model = get_spacy_nlp()
    doc = nlp_model(text)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text

    # Fallback to simple regex if SpaCy fails to find a name
    pattern = r"(\b[A-Z][a-z]+\b)\s(\b[A-Z][a-z]+\b)"
    match = re.search(pattern, text)
    if match:
        return match.group()

    return None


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
                ignore_keywords = ['email', 'id', 'phone', 'mobile', 'name', 'address', 'date', 'url', 'link']
                
                # Priority 1: Direct matches for resume/text
                for col in df.columns:
                    col_name = str(col).lower()
                    if any(k in col_name for k in ['resume', 'text', 'description', 'content', 'cv', 'profile']):
                        # Ensure it's not an exclusionary name (like "Candidate_Email_Description")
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
                    if col_lower in ['jobtitle', 'job title', 'category', 'designation', 'role', 'profile']:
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
                        
                    # Use CSV JobTitle if available, otherwise AI prediction
                    if category_col and not pd.isna(row[category_col]):
                        predicted_category = str(row[category_col]).upper()
                    else:
                        predicted_category = predict_category(text)
                        
                    # Extract Contact Info
                    email = str(row[email_col]) if email_col and not pd.isna(row[email_col]) else extract_email_from_resume(text)
                    phone = str(row[phone_col]) if phone_col and not pd.isna(row[phone_col]) else extract_contact_number_from_resume(text)
                    location = str(row[location_col]) if location_col and not pd.isna(row[location_col]) else "Not Specified"
                        
                    candidate_skills = extract_skills_from_resume(text)
                    cand_skills_set = set([s.lower() for s in candidate_skills])
                    
                    # Calculate Match Score
                    match_score = 0
                    
                    # 1. Skill Match (Weight 70%)
                    if len(req_skills) > 0:
                        overlap = req_skills.intersection(cand_skills_set)
                        skill_score = (len(overlap) / len(req_skills)) * 70
                        match_score += skill_score
                    
                    # 2. Category Match (Weight 30%)
                    if job_requirements:
                        if predicted_category.lower() in req_lower or req_lower in predicted_category.lower():
                            match_score += 40 # High score for title match
                    
                    # 3. Direct Text Match (Literal Keyword Search across ALL columns)
                    if job_requirements and req_lower in row_text:
                        match_score = max(match_score, 95)
                    elif job_requirements and any(word in row_text for word in req_lower.split() if len(word) > 4):
                        match_score = max(match_score, 40)
                    
                    match_score = int(min(match_score, 100))
                    
                    if id_col and not pd.isna(row[id_col]):
                        display_name = str(row[id_col])
                    else:
                        display_name = f"Candidate #{index + 1}"
                    
                    if not job_requirements or match_score > 0:
                        bulk_results.append({
                            "resume_snippet": display_name,
                            "email": email,
                            "phone": phone,
                            "location": location,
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

                predicted_category =predict_category(text)
                recommend_job = job_recommendation(text)
                phone = extract_contact_number_from_resume(text)
                email = extract_email_from_resume(text)
                extracted_skills = extract_skills_from_resume(text)
                extracted_education = extract_education_from_resume(text)
                name = extract_name_from_resume(text)

                return render_template('resume.html', 
                                     predicted_category=predicted_category, 
                                     recommend_job=recommend_job, 
                                     phone=phone, name=name, email=email, 
                                     extracted_skills=extracted_skills, 
                                     extracted_education=extracted_education,
                                     match_score=match_score)
        else:
            return render_template('resume.html', message="No resume file uploaded")
    except Exception as e:
        import traceback
        error_msg = f"Error: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)
        return render_template('resume.html', message=f"Internal Error: {str(e)}. Check logs for details.")

if __name__=="__main__":
    app.run(debug=True)