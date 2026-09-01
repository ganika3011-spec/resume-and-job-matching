import os
import json
import re

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config')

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
                # Store nice display casing
                cleaned = skill.strip()
                display_map[cleaned.lower()] = cleaned.title() if cleaned.islower() else cleaned
    return display_map

def get_degree_config():
    return load_json_config('degrees.json', {'degree_names': [], 'specializations': []})

def get_keyword_config():
    return load_json_config('keywords.json', {'non_name_words': [], 'section_headers': []})

def get_non_name_words():
    kw_config = get_keyword_config()
    return set(kw_config.get('non_name_words', []))
