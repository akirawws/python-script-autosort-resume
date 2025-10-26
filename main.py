import os
import re
import io
import shutil
import unicodedata
import cv2
import numpy as np
from pathlib import Path

import pdfplumber
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import pytesseract
from pdf2image import convert_from_path

import easyocr
from rapidfuzz import fuzz, process
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

BASE_DIR = Path(__file__).parent
UNVERIFIED_DIR = BASE_DIR / "unverified"
SUCCESS_DIR = BASE_DIR / "success"
DENIED_DIR = BASE_DIR / "denied"
DEBUG_DIR = BASE_DIR / "debug_text"
DEBUG_DIR.mkdir(exist_ok=True)

TECH_CANON = [
    "Python", "Django", "Flask", "FastAPI", "SQLAlchemy",
    "PHP", "Laravel", "Symfony", "CodeIgniter", "Zend",
    "Node.js", "Express", "NestJS", "Koa",
    "Java", "Spring", "Spring Boot", "Hibernate",
    "C#", ".NET", "ASP.NET", "Entity Framework",
    "Go", "Golang", "Gin", "Echo",
    "Ruby", "Rails", "Sinatra",
    "PostgreSQL", "MySQL", "MongoDB", "Redis", "Elasticsearch",
    "SQLite", "Oracle", "SQL Server", "MariaDB", "Cassandra",
    "Neo4j", "CouchDB", "DynamoDB",
    "JavaScript", "TypeScript", "React", "Vue.js", "Angular",
    "HTML", "CSS", "SASS", "SCSS", "Less", "Bootstrap",
    "jQuery", "Webpack", "Vite", "Parcel",
    "Docker", "Kubernetes", "Git", "Linux", "Ubuntu", "CentOS",
    "Nginx", "Apache", "Gunicorn", "Uvicorn", "PM2",
    "AWS", "Azure", "GCP", "DigitalOcean", "Heroku",
    "Jenkins", "GitLab CI", "GitHub Actions", "Travis CI",
    "Terraform", "Ansible", "Chef", "Puppet",
    "Prometheus", "Grafana", "ELK", "ELK Stack", "Logstash", "Kibana",
    "New Relic", "DataDog", "Sentry", "Splunk",
    "Celery", "RabbitMQ", "Apache Kafka", "Apache Pulsar",
    "Redis", "Memcached", "Apache ActiveMQ",
    "REST", "GraphQL", "gRPC", "WebSocket", "SOAP",
    "JSON", "XML", "YAML", "Protocol Buffers",
    "pytest", "Jest", "Mocha", "Chai", "Cypress", "Selenium",
    "JUnit", "TestNG", "PHPUnit", "RSpec",
    "GitHub", "GitLab", "Bitbucket", "Jira", "Confluence",
    "Slack", "Discord", "Teams", "Zoom",
    "Figma", "Sketch", "Adobe XD", "InVision",
    "Vtiger CRM", "SuiteCRM", "Salesforce", "HubSpot",
    "Asterisk", "FreePBX", "3CX",
    "Spryker", "Magento", "WooCommerce", "Shopify",
    "WordPress", "Drupal", "Joomla", "Craft CMS",
    "Bash", "PowerShell", "Zsh", "Fish",
    "Vim", "Emacs", "VS Code", "IntelliJ", "WebStorm",
    "Postman", "Insomnia", "Swagger", "OpenAPI"
]

FUZZY_THRESHOLD = 85
EASY_READER = easyocr.Reader(['ru', 'en'], gpu=False)
NON_NAME_PREFIXES = (
    "резюме", "cv", "curriculum vitae", "опыт", "опыт работы", "experience",
    "контакты", "contacts", "навыки", "skills", "образование", "education",
    "о себе", "summary", "цель", "цели", "цель резюме", "profile", "professional"
)

def ensure_dirs():
    SUCCESS_DIR.mkdir(exist_ok=True)
    DENIED_DIR.mkdir(exist_ok=True)

def preprocess_image_basic(img: Image.Image) -> Image.Image:
    img = img.convert("L")
    img = img.filter(ImageFilter.MedianFilter())
    img = ImageEnhance.Contrast(img).enhance(2.0)
    w, h = img.size
    if w < 1500:
        img = img.resize((w * 2, h * 2))
    img = img.point(lambda x: 0 if x < 160 else 255, '1')
    return img

def preprocess_image_advanced(img: Image.Image) -> Image.Image:
    img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    height, width = img_cv.shape[:2]
    if width < 1500:
        scale = 2.0
        new_width = int(width * scale)
        new_height = int(height * scale)
        img_cv = cv2.resize(img_cv, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 3)
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    kernel = np.ones((1, 1), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return Image.fromarray(cleaned)

def preprocess_image_enhanced(img: Image.Image) -> Image.Image:
    img = img.convert("L")
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(2.5)
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(2.0)
    w, h = img.size
    if w < 2000:
        scale = max(2.0, 2000 / w)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    img_array = np.array(img)
    img_array = cv2.GaussianBlur(img_array, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        img_array, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    return Image.fromarray(binary)

def preprocess_image(img: Image.Image) -> Image.Image:
    return preprocess_image_enhanced(img)

def ocr_tesseract_basic(img: Image.Image, lang="rus+eng") -> str:
    try:
        img_processed = preprocess_image_basic(img)
        return pytesseract.image_to_string(img_processed, lang=lang, config="--psm 6").strip()
    except Exception:
        return ""

def ocr_tesseract_advanced(img: Image.Image, lang="rus+eng") -> str:
    try:
        img_processed = preprocess_image_advanced(img)
        configs = ["--psm 6", "--psm 3", "--psm 4", "--psm 1"]
        best_text = ""
        best_score = 0
        for config in configs:
            try:
                text = pytesseract.image_to_string(img_processed, lang=lang, config=config).strip()
                letter_count = len(re.findall(r"[A-Za-zА-Яа-яЁё]", text))
                if letter_count > best_score:
                    best_score = letter_count
                    best_text = text
            except:
                continue
        return best_text
    except Exception:
        return ""

def ocr_tesseract_enhanced(img: Image.Image, lang="rus+eng") -> str:
    try:
        img_processed = preprocess_image_enhanced(img)
        return pytesseract.image_to_string(img_processed, lang=lang, config="--psm 6").strip()
    except Exception:
        return ""

def ocr_easyocr(img: Image.Image) -> str:
    try:
        b = io.BytesIO()
        img.save(b, format="PNG")
        b.seek(0)
        blocks = EASY_READER.readtext(b, detail=0)
        return "\n".join(blocks).strip()
    except Exception:
        return ""

def calculate_text_quality(text: str) -> float:
    if not text:
        return 0.0
    letters = len(re.findall(r"[A-Za-zА-Яа-яЁё]", text))
    words = len(re.findall(r"\b[A-Za-zА-Яа-яЁё]{2,}\b", text))
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    meaningful_lines = len([line for line in lines if len(re.findall(r"[A-Za-zА-Яа-яЁё]", line)) > 3])
    quality = 0.0
    if letters > 0:
        quality += min(letters / 100, 1.0) * 0.4
    if words > 0:
        quality += min(words / 20, 1.0) * 0.3
    if meaningful_lines > 0:
        quality += min(meaningful_lines / 5, 1.0) * 0.3
    return quality

def ocr_image(img: Image.Image) -> str:
    results = []
    text1 = ocr_tesseract_basic(img)
    if text1:
        results.append((text1, calculate_text_quality(text1), "Tesseract Basic"))
    text2 = ocr_tesseract_advanced(img)
    if text2:
        results.append((text2, calculate_text_quality(text2), "Tesseract Advanced"))
    text3 = ocr_tesseract_enhanced(img)
    if text3:
        results.append((text3, calculate_text_quality(text3), "Tesseract Enhanced"))
    if not results or max(results, key=lambda x: x[1])[1] < 0.3:
        print("Fallback: EasyOCR...")
        text4 = ocr_easyocr(img)
        if text4:
            results.append((text4, calculate_text_quality(text4), "EasyOCR"))
    if results:
        best_text, best_quality, method = max(results, key=lambda x: x[1])
        print(f"Лучший OCR: {method} (качество: {best_quality:.2f})")
        return best_text
    return ""

def extract_text_from_pdf(path: Path) -> str:
    text = ""
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                text += t + "\n"
    except Exception as e:
        print(f"PDF text extract error: {e}")
    if len(re.findall(r"[A-Za-zА-Яа-яЁё]", text)) < 15:
        try:
            images = convert_from_path(path)
            for img in images:
                text += "\n" + ocr_image(img)
        except Exception as e:
            print(f"PDF OCR error: {e}")
    return text.strip()

def extract_text_from_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return extract_text_from_pdf(path)
    elif path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
        try:
            img = Image.open(path)
            return ocr_image(img)
        except Exception as e:
            print(f"Image OCR error: {e}")
            return ""
    return ""

def normalize_text(s: str) -> str:
    if not s:
        return ""
    ocr_fixes = {
        "О": "O", "о": "o", "А": "A", "а": "a", "В": "B", "в": "b",
        "Е": "E", "е": "e", "К": "K", "к": "k", "М": "M", "м": "m",
        "Н": "H", "н": "h", "Р": "P", "р": "p", "С": "C", "с": "c",
        "Т": "T", "т": "t", "Х": "X", "х": "x", "І": "I", "і": "i",
        "Ь": "b", "ь": "b", "З": "3", "з": "3", "У": "Y", "у": "y",
        "Ч": "4", "ч": "4", "Я": "R", "я": "r", "Ю": "IO", "ю": "io",
        "Щ": "W", "щ": "w", "Ж": "X", "ж": "x", "Э": "E", "э": "e",
        "Ы": "bl", "ы": "bl", "Ъ": "b", "ъ": "b",
        "0": "O", "1": "l", "5": "S", "8": "B", "6": "G", "9": "g",
        "|": "l", "l": "I", "I": "l", "S": "5", "B": "8", "G": "6",
        "—": "-", "–": "-", "…": "...", "«": '"', "»": '"',
        "„": '"', "‚": "'", "‹": "<", "›": ">", "§": "S",
    }
    for old, new in ocr_fixes.items():
        s = s.replace(old, new)
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[^\w\s.,:+@/()\-\|&]", " ", s, flags=re.UNICODE)
    s = re.sub(r'\b([A-Za-z])\s+([A-Za-z])\b', r'\1\2', s)
    s = re.sub(r'\b([A-Za-z])\s*([0-9])\s*([A-Za-z])\b', r'\1\2\3', s)
    s = re.sub(r'\s+', ' ', s)
    s = s.strip()
    return s

def clean_ocr_text(text: str) -> str:
    if not text:
        return ""
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        letter_count = len(re.findall(r"[A-Za-zА-Яа-яЁё]", line))
        if letter_count < 2:
            continue
        symbol_count = len(re.findall(r"[^\w\s]", line))
        if symbol_count > len(line) * 0.7:
            continue
        cleaned_lines.append(line)
    return '\n'.join(cleaned_lines)

def split_lines_clean(s: str):
    lines = [normalize_text(l) for l in re.split(r"[\r\n]+", s)]
    return [l for l in lines if l.strip()]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

def name_from_email(email: str) -> str | None:
    local = email.split("@")[0]
    local = re.sub(r"[._\-]+", " ", local)
    local = re.sub(r"(^\d+|\d+$)", "", local).strip()
    parts = [p for p in local.split() if len(p) > 1]
    if 1 <= len(parts) <= 3:
        return " ".join(w.capitalize() for w in parts)
    return None

def looks_like_name(line: str) -> bool:
    if not line: return False
    low = line.lower()
    if any(low.startswith(p) for p in NON_NAME_PREFIXES):
        return False
    tokens = [t for t in re.findall(r"[A-Za-zА-Яа-яЁё]{2,}", line)]
    return 1 <= len(tokens) <= 4 and len(" ".join(tokens)) <= 40

def smart_pick_name(text: str) -> str | None:
    lines = split_lines_clean(text)
    emails = EMAIL_RE.findall(text)
    for em in emails:
        candidate = name_from_email(em)
        if candidate and looks_like_name(candidate):
            return candidate
    m = re.search(r"\b([A-ZА-ЯЁ][a-zа-яё]+ [A-ZА-ЯЁ][a-zа-яё]+)\b", text)
    if m and looks_like_name(m.group(1)):
        return m.group(1)
    for line in lines[:8]:
        if looks_like_name(line):
            if not any(h in line.lower() for h in ("опыт", "работ", "practicum", "praktikum", "резюме", "resume", "react", "python", "full stack", "backend", "frontend")):
                return line
    if emails:
        return name_from_email(emails[0])
    return None

AGE_PATTERNS = [
    r"(?:Возраст|Age)\s*[:\-]?\s*([1-9][0-9])",
    r"\b([1-9][0-9])\s*(?:лет|года|год|years old|y\.o\.|yo)\b",
    r"\b([1-9][0-9])\s*(?:лет|года|год)\b",
    r"(?:age|возраст)\s*[:\-]?\s*([1-9][0-9])",
    r"(?:Дата рождения|Date of birth|Born|Родился)\s*[:\-]?\s*(?:(\d{1,2})\s*(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря|янв|фев|мар|апр|май|июн|июл|авг|сен|окт|ноя|дек)\s*(\d{4})|(\d{1,2})[./](\d{1,2})[./](\d{4}))",
    r"(?:(\d{1,2})\s*(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря|янв|фев|мар|апр|май|июн|июл|авг|сен|окт|ноя|дек)\s*(\d{4})\s*г\.?)",
]

EXP_PATTERNS = [
    r"\b([1-9][0-9]?)\s*(?:лет опыта|года опыта|год опыта|years of experience|yrs of exp|years experience)\b",
    r"(?:Опыт|Experience)\s*(?:работы)?\s*[:\-]?\s*([1-9][0-9]?)\b",
    r"\b([1-9][0-9]?)\s*(?:years|yrs)\s*(?:exp|experience)\b",
    r"(?:опыт|experience)\s*[:\-]?\s*([1-9][0-9]?)\s*(?:лет|года|год|years|yrs)\b",
    r"\b([1-9][0-9]?)\s*(?:лет|года|год|years|yrs)\s*(?:опыта|experience|exp)\b",
    r"(?:опыт работы|experience|опыт)\s*(?:в сфере|в области|в|in)?\s*(?:IT|разработке|программировании)?\s*(?:более|свыше|более чем|over|more than)?\s*([1-9][0-9]?)\s*(?:лет|года|год|years|yrs)",
    r"\b([1-9][0-9]?)\s*(?:лет|года|год|years|yrs)\s*(?:опыта работы|опыта|experience)\s*(?:в сфере|в области|в|in)?\s*(?:IT|разработке|программировании)",
    r"(?:более|свыше|более чем|over|more than)\s*([1-9][0-9]?)\s*(?:лет|года|год|years|yrs)\s*(?:опыта|experience)",
]

YEAR_RANGE = re.compile(r"\b(20\d{2}|19\d{2})\s*[-–—]\s*(20\d{2}|19\d{2})\b")
DATE_RANGE_PATTERNS = [
    r"\b(20\d{2,4})\s*[-–—]\s*(?:НАСТОЯЩЕЕ\s*ВРЕМЯ|настоящее\s*время|present|now|current)\b",
    r"\b(20\d{2,4})\s*[-–—]\s*(20\d{2,4})\b",
    r"\b(январь|февраль|март|апрель|май|июнь|июль|август|сентябрь|октябрь|ноябрь|декабрь)\s*(20\d{2,4})\s*[-–—]\s*(?:НАСТОЯЩЕЕ\s*ВРЕМЯ|настоящее\s*время|present|now|current)\b",
    r"\b(январь|февраль|март|апрель|май|июнь|июль|август|сентябрь|октябрь|ноябрь|декабрь)\s*(20\d{2,4})\s*[-–—]\s*(январь|февраль|март|апрель|май|июнь|июль|август|сентябрь|октябрь|ноябрь|декабрь)\s*(20\d{2,4})\b",
    r"\b(20\d{2})\d*\s*[-–—]\s*(?:НАСТОЯЩЕЕ\s*ВРЕМЯ|настоящее\s*время|present|now|current)\b",
    r"\b(январь|февраль|март|апрель|май|июнь|июль|август|сентябрь|октябрь|ноябрь|декабрь)\s*(20\d{2})\d*\s*[-–—]\s*(?:НАСТОЯЩЕЕ\s*ВРЕМЯ|настоящее\s*время|present|now|current)\b",
]

def extract_age(text: str) -> int | None:
    for p in AGE_PATTERNS:
        m = re.search(p, text, flags=re.I)
        if m:
            if len(m.groups()) == 1:
                age = int(m.group(1))
                if 14 <= age <= 70:
                    return age
            elif len(m.groups()) >= 2:
                birth_year = None
                for group in m.groups():
                    if group and group.isdigit() and len(group) == 4:
                        birth_year = int(group)
                        break
                if birth_year and 1950 <= birth_year <= 2010:
                    current_year = 2024
                    age = current_year - birth_year
                    if 18 <= age <= 70:
                        return age
    age_candidates = re.findall(r'\b([1-9][0-9])\b', text)
    for candidate in age_candidates:
        age = int(candidate)
        if 18 <= age <= 70:
            context_pattern = rf'\b(?:возраст|age|лет|года|год|years?)\s*[:\-]?\s*{candidate}\b'
            if re.search(context_pattern, text, flags=re.I):
                return age
    return None

def extract_experience(text: str) -> int | None:
    for p in EXP_PATTERNS:
        m = re.search(p, text, flags=re.I)
        if m:
            yrs = int(m.group(1))
            if 0 <= yrs <= 50:
                return yrs
    current_year = 2024
    for pattern in DATE_RANGE_PATTERNS:
        matches = re.findall(pattern, text, flags=re.I)
        for match in matches:
            if isinstance(match, tuple):
                if len(match) == 2:
                    start_year, end_year = match
                    start_year_clean = re.sub(r'(\d{4})\d+', r'\1', start_year)
                    end_year_clean = re.sub(r'(\d{4})\d+', r'\1', end_year)
                    if end_year_clean.upper() in ['НАСТОЯЩЕЕ ВРЕМЯ', 'НАСТОЯЩЕЕВРЕМЯ', 'PRESENT', 'NOW', 'CURRENT']:
                        exp_years = current_year - int(start_year_clean)
                    else:
                        exp_years = int(end_year_clean) - int(start_year_clean)
                    if 0 < exp_years <= 50:
                        return exp_years
            elif isinstance(match, str):
                if 'настоящее' in match.lower() or 'present' in match.lower():
                    year_match = re.search(r'\b(20\d{2})\d*\b', match)
                    if year_match:
                        year_clean = re.sub(r'(\d{4})\d+', r'\1', year_match.group())
                        exp_years = current_year - int(year_clean)
                        if 0 < exp_years <= 50:
                            return exp_years
    spans = YEAR_RANGE.findall(text)
    if spans:
        diffs = [int(b) - int(a) for a, b in spans if int(b) >= int(a)]
        if diffs:
            yrs = max(diffs)
            if 0 < yrs <= 50:
                return yrs
    exp_candidates = re.findall(r'\b([1-9][0-9]?)\s*(?:лет|года|год|years?|yrs?)\s*(?:опыта|experience|exp|работы|work)\b', text, flags=re.I)
    for candidate in exp_candidates:
        yrs = int(candidate)
        if 0 <= yrs <= 50:
            return yrs
    exp_context = re.findall(r'(?:опыт|experience)\s*(?:работы|work)?\s*[:\-]?\s*([1-9][0-9]?)\s*(?:лет|года|год|years?|yrs?)', text, flags=re.I)
    for candidate in exp_context:
        yrs = int(candidate)
        if 0 <= yrs <= 50:
            return yrs
    experience_years = calculate_experience_from_periods(text)
    if experience_years:
        return experience_years
    return None

def calculate_experience_from_periods(text: str) -> int | None:
    import datetime
    period_patterns = [
        r'(\w+)\s+(\d{4})\s*[-–—]\s*(\w+)\s+(\d{4})',
        r'(\w+)\s+(\d{4})\s*[-–—]\s*(\d{4})',
        r'(\d{1,2})\.(\d{4})\s*[-–—]\s*(\d{1,2})\.(\d{4})',
        r'(\d{4})\s*[-–—]\s*(\d{4})',
    ]
    months_worked = 0
    current_year = 2024
    month_names = {
        'январь': 1, 'февраль': 2, 'март': 3, 'апрель': 4, 'май': 5, 'июнь': 6,
        'июль': 7, 'август': 8, 'сентябрь': 9, 'октябрь': 10, 'ноябрь': 11, 'декабрь': 12,
        'january': 1, 'february': 2, 'march': 3, 'april': 4, 'may': 5, 'june': 6,
        'july': 7, 'august': 8, 'september': 9, 'october': 10, 'november': 11, 'december': 12
    }
    for pattern in period_patterns:
        matches = re.findall(pattern, text, flags=re.I)
        for match in matches:
            try:
                if len(match) == 4:
                    start_month, start_year, end_month, end_year = match
                    if start_month.isdigit():
                        start_m = int(start_month)
                    else:
                        start_m = month_names.get(start_month.lower(), 1)
                    if end_month.isdigit():
                        end_m = int(end_month)
                    else:
                        end_m = month_names.get(end_month.lower(), 1)
                    start_year = int(start_year)
                    end_year = int(end_year)
                    months = (end_year - start_year) * 12 + (end_m - start_m) + 1
                    months_worked += months
                elif len(match) == 2:
                    start_year, end_year = int(match[0]), int(match[1])
                    months = (end_year - start_year + 1) * 12
                    months_worked += months
            except (ValueError, KeyError):
                continue
    if months_worked > 0:
        years = months_worked // 12
        if years > 0 and years <= 50:
            return years
    return None

def fuzzy_stack(text: str) -> set:
    found = set()
    original_lower = text.lower()
    for tech in TECH_CANON:
        if re.search(rf"\b{re.escape(tech.lower())}\b", original_lower, flags=re.I):
            found.add(tech)
    norm = normalize_text(text).lower()
    for tech in TECH_CANON:
        if re.search(rf"\b{re.escape(tech.lower())}\b", norm, flags=re.I):
            found.add(tech)
    tokens = set(re.findall(r"[A-Za-z0-9][A-Za-z0-9\+\#\.\-]{1,14}", norm))
    for tech in TECH_CANON:
        best = process.extractOne(
            tech.lower(),
            tokens,
            scorer=fuzz.WRatio
        )
        if best and best[1] >= FUZZY_THRESHOLD:
            found.add(tech)
    cyrillic_tokens = set(re.findall(r"[A-Za-zА-Яа-яЁё0-9][A-Za-zА-Яа-яЁё0-9\+\#\.\-]{1,14}", original_lower))
    for tech in TECH_CANON:
        best = process.extractOne(
            tech.lower(),
            cyrillic_tokens,
            scorer=fuzz.WRatio
        )
        if best and best[1] >= FUZZY_THRESHOLD:
            found.add(tech)
    return found

def verify(data: dict) -> tuple[bool, list[str]]:
    reasons = []
    if data["age"] is None:
        reasons.append("не найден возраст")
    elif data["age"] < 25:
        reasons.append(f"возраст < 25 ({data['age']})")
    if data["experience"] is None:
        reasons.append("не найден опыт")
    elif data["experience"] < 3:
        reasons.append(f"опыт < 3 лет ({data['experience']})")
    if len(data["tech"]) < 4:
        reasons.append(f"техстек слишком узкий ({len(data['tech'])})")
    return (len(reasons) == 0, reasons)

def process_file(file: Path):
    print(f"\nПроверка файла: {file.name}")
    text = extract_text_from_file(file)
    text = clean_ocr_text(text)
    (DEBUG_DIR / f"{file.stem}.txt").write_text(text, encoding="utf-8")
    if not text or len(re.findall(r"[A-Za-zА-Яа-яЁё]", text)) < 10:
        print("Не удалось извлечь текст.")
        shutil.move(file, DENIED_DIR / file.name)
        return
    norm_text = normalize_text(text)
    data = {
        "name": smart_pick_name(text) or "Неопознанное имя",
        "age": extract_age(text),
        "experience": extract_experience(text),
        "tech": fuzzy_stack(text),
    }
    ok, reasons = verify(data)
    if ok:
        try:
            shutil.move(file, SUCCESS_DIR / file.name)
            print(f"Одобрено: {data['name']} (Возраст: {data['age']}, Опыт: {data['experience']} лет)")
            print(f"   Tech stack: {', '.join(sorted(data['tech']))}")
        except Exception as e:
            print(f"Ошибка перемещения файла: {e}")
    else:
        try:
            shutil.move(file, DENIED_DIR / file.name)
            print(f"Отклонено: {data['name']} (Возраст: {data['age']}, Опыт: {data['experience']})")
            print("   Причины: " + "; ".join(reasons))
            if data["tech"]:
                print("   Найден tech stack (частичный): " + ", ".join(sorted(data['tech'])))
        except Exception as e:
            print(f"Ошибка перемещения файла: {e}")
            print(f"Отклонено: {data['name']} (Возраст: {data['age']}, Опыт: {data['experience']})")
            print("   Причины: " + "; ".join(reasons))
            if data["tech"]:
                print("   Найден tech stack (частичный): " + ", ".join(sorted(data['tech'])))

def main():
    ensure_dirs()
    for file in UNVERIFIED_DIR.iterdir():
        if file.suffix.lower() not in [".pdf", ".png", ".jpg", ".jpeg"]:
            continue
        process_file(file)

if __name__ == "__main__":
    main()