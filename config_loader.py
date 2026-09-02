import os
import json
import re

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config')

CANONICAL_DISPLAY = {
    "c++": "C++", "c#": "C#", "c": "C", "aws": "AWS", "gcp": "GCP",
    "ci/cd": "CI/CD", "ci": "CI", "cd": "CD", "jwt": "JWT", "oop": "OOP",
    "api": "API", "apis": "APIs", "rest": "REST", "rest api": "REST API",
    "restful api": "RESTful API", "sql": "SQL", "mysql": "MySQL",
    "postgresql": "PostgreSQL", "postgres": "PostgreSQL", "mongodb": "MongoDB",
    "nosql": "NoSQL", "nlp": "NLP", "hr": "HR", "qa": "QA", "ui": "UI",
    "ux": "UX", "html": "HTML", "css": "CSS", "php": "PHP", "js": "JS",
    "ts": "TS", "json": "JSON", "xml": "XML", "fastapi": "FastAPI",
    "django": "Django", "flask": "Flask", "docker": "Docker",
    "kubernetes": "Kubernetes", "k8s": "K8s", "git": "Git", "github": "GitHub",
    "gitlab": "GitLab", "linux": "Linux", "unix": "Unix", "postman": "Postman",
    "redis": "Redis", "spacy": "spaCy", "pytorch": "PyTorch",
    "tensorflow": "TensorFlow", "opencv": "OpenCV", "scikit-learn": "Scikit-Learn",
    "sklearn": "Scikit-Learn", "pandas": "Pandas", "numpy": "NumPy",
    "node.js": "Node.js", "nodejs": "Node.js", "react": "React",
    "react.js": "React.js", "reactjs": "React.js", "next.js": "Next.js",
    "nextjs": "Next.js", "vue": "Vue", "vue.js": "Vue.js", "vuejs": "Vue.js",
    "express": "Express", "express.js": "Express.js", "cloud": "Cloud",
    "microservices": "Microservices", "databases": "Databases", "authentication": "Authentication"
}

def load_json_config(filename, default_val=None):
    path = os.path.join(CONFIG_DIR, filename)
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading {filename}: {e}")
    return default_val if default_val is not None else {}

def get_all_skills():
    skills_data = load_json_config('skills.json')
    all_skills = set()
    for category, skill_list in skills_data.items():
        if isinstance(skill_list, list):
            for skill in skill_list:
                all_skills.add(skill.strip().lower())
    return all_skills

def get_skills_display_map():
    skills_data = load_json_config('skills.json')
    display_map = {}
    for category, skill_list in skills_data.items():
        if isinstance(skill_list, list):
            for skill in skill_list:
                cleaned = skill.strip()
                sk_low = cleaned.lower()
                if sk_low in CANONICAL_DISPLAY:
                    display_map[sk_low] = CANONICAL_DISPLAY[sk_low]
                else:
                    display_map[sk_low] = cleaned.title() if cleaned.islower() else cleaned
    return display_map

def get_degree_config():
    return load_json_config('degrees.json', {'degree_names': [], 'specializations': []})

def get_keyword_config():
    return load_json_config('keywords.json', {'non_name_words': [], 'section_headers': [], 'non_skill_words': []})

def get_non_name_words():
    kw_config = get_keyword_config()
    return set(kw_config.get('non_name_words', []))

def get_non_skill_words():
    kw_config = get_keyword_config()
    non_skills = set(kw_config.get('non_skill_words', []))
    non_skills.update(kw_config.get('non_name_words', []))
    return non_skills

def get_role_config():
    return load_json_config('roles.json', {
        'title_rules': [],
        'target_roles': [],
        'role_families': [],
        'skill_clusters': {}
    })
