"""Create DRAFT data/private/skill_dictionary_v1.csv and role_labels_v1.csv.

Both files are first drafts for the team to review by hand:
  * the dictionary is a seed list of common IT/BA skills with bilingual aliases;
  * role labels come from transparent title keyword rules (IT / BA / Other).

Usage:  python src/data_preprocessing/bootstrap_private_inputs.py
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

# canonical: (category, [extra aliases]); the canonical name is always an alias.
SKILLS: dict[str, tuple[str, list[str]]] = {
    # programming languages
    "Python": ("programming_language", []),
    "Java": ("programming_language", []),
    "JavaScript": ("programming_language", ["JS", "Javascript"]),
    "TypeScript": ("programming_language", ["TS"]),
    "C#": ("programming_language", ["C Sharp", "CSharp"]),
    "C++": ("programming_language", ["CPP"]),
    "Go": ("programming_language", ["Golang"]),
    "PHP": ("programming_language", []),
    "Kotlin": ("programming_language", []),
    "Swift": ("programming_language", []),
    "Ruby": ("programming_language", []),
    "Rust": ("programming_language", []),
    "Scala": ("programming_language", []),
    "Dart": ("programming_language", []),
    "R": ("programming_language", []),
    # frameworks
    "React": ("framework", ["ReactJS", "React.js"]),
    "Angular": ("framework", ["AngularJS"]),
    "Vue.js": ("framework", ["Vue", "VueJS"]),
    "Next.js": ("framework", ["NextJS"]),
    "Node.js": ("framework", ["NodeJS", "Node JS"]),
    "Spring Boot": ("framework", ["Spring"]),
    ".NET": ("framework", ["dotnet", ".NET Core", "ASP.NET"]),
    "Django": ("framework", []),
    "Flask": ("framework", []),
    "FastAPI": ("framework", []),
    "Laravel": ("framework", []),
    "Flutter": ("framework", []),
    "React Native": ("framework", []),
    "Android": ("framework", []),
    "iOS": ("framework", []),
    "TensorFlow": ("data_ai", []),
    "PyTorch": ("data_ai", []),
    "Scikit-learn": ("data_ai", ["sklearn", "scikit learn"]),
    "Pandas": ("data_ai", []),
    "NumPy": ("data_ai", []),
    # data / AI
    "Machine Learning": ("data_ai", ["ML", "Học máy"]),
    "Deep Learning": ("data_ai", ["Học sâu"]),
    "NLP": ("data_ai", ["Natural Language Processing", "Xử lý ngôn ngữ tự nhiên"]),
    "Computer Vision": ("data_ai", []),
    "LLM": ("data_ai", ["Large Language Model", "Large Language Models"]),
    "Data Analysis": ("data_ai", ["Phân tích dữ liệu"]),
    "ETL": ("data_ai", []),
    "Spark": ("data_ai", ["Apache Spark", "PySpark"]),
    "Hadoop": ("data_ai", []),
    "Kafka": ("data_ai", ["Apache Kafka"]),
    "Airflow": ("data_ai", ["Apache Airflow"]),
    # databases
    "SQL": ("database", ["Structured Query Language"]),
    "MySQL": ("database", []),
    "PostgreSQL": ("database", ["Postgres"]),
    "SQL Server": ("database", ["MSSQL", "MS SQL"]),
    "Oracle": ("database", ["Oracle Database"]),
    "MongoDB": ("database", []),
    "Redis": ("database", []),
    "Elasticsearch": ("database", []),
    "NoSQL": ("database", []),
    # cloud / devops
    "AWS": ("cloud_devops", ["Amazon Web Services"]),
    "Azure": ("cloud_devops", ["Microsoft Azure"]),
    "GCP": ("cloud_devops", ["Google Cloud", "Google Cloud Platform"]),
    "Docker": ("cloud_devops", []),
    "Kubernetes": ("cloud_devops", ["K8s"]),
    "CI/CD": ("cloud_devops", ["CICD"]),
    "Jenkins": ("cloud_devops", []),
    "Terraform": ("cloud_devops", []),
    "Ansible": ("cloud_devops", []),
    "Linux": ("cloud_devops", []),
    "GitLab CI": ("cloud_devops", []),
    "GitHub Actions": ("cloud_devops", []),
    # testing / security
    "Selenium": ("testing", []),
    "Postman": ("testing", []),
    "JMeter": ("testing", ["Apache JMeter"]),
    "Cypress": ("testing", []),
    "Automation Testing": ("testing", ["Automation Test", "Kiểm thử tự động"]),
    "Manual Testing": ("testing", ["Manual Test", "Kiểm thử thủ công"]),
    "Test Case": ("testing", ["Testcase", "Test cases"]),
    "Penetration Testing": ("security", ["Pentest"]),
    "Cybersecurity": ("security", ["An ninh mạng", "An toàn thông tin"]),
    # tools
    "Git": ("developer_tool", ["GitHub", "GitLab"]),
    "Jira": ("project_tool", []),
    "Confluence": ("project_tool", []),
    "Trello": ("project_tool", []),
    "Figma": ("design_tool", []),
    "Power BI": ("analytics_tool", ["PowerBI"]),
    "Tableau": ("analytics_tool", []),
    "Excel": ("analytics_tool", ["Microsoft Excel", "MS Excel"]),
    "Looker": ("analytics_tool", []),
    "REST API": ("developer_tool", ["RESTful", "RESTful API", "REST"]),
    "GraphQL": ("developer_tool", []),
    "Microservices": ("developer_tool", ["Microservice"]),
    "SAP": ("enterprise_system", []),
    "Salesforce": ("enterprise_system", []),
    # BA methods / process
    "BPMN": ("ba_method", []),
    "UML": ("ba_method", []),
    "User stories": ("ba_method", ["User story"]),
    "Use case": ("ba_method", ["Use cases"]),
    "Requirements gathering": ("ba_method", [
        "Requirement gathering", "Requirements elicitation", "Thu thập yêu cầu",
    ]),
    "Business analysis": ("ba_method", ["Phân tích nghiệp vụ"]),
    "SRS": ("ba_method", ["Software Requirement Specification"]),
    "BRD": ("ba_method", ["Business Requirement Document"]),
    "Wireframe": ("ba_method", ["Wireframes", "Wireframing"]),
    "Process modeling": ("ba_method", ["Process mapping", "Mô hình hóa quy trình"]),
    "UAT": ("ba_method", ["User Acceptance Testing"]),
    "Gap analysis": ("ba_method", []),
    "SWOT": ("ba_method", ["SWOT analysis"]),
    "Agile": ("methodology", []),
    "Scrum": ("methodology", []),
    "Kanban": ("methodology", []),
    "Waterfall": ("methodology", []),
    "DevOps": ("methodology", []),
    # soft skills
    "Communication": ("soft_skill", ["Giao tiếp", "Communication skills", "Kỹ năng giao tiếp"]),
    "Teamwork": ("soft_skill", ["Làm việc nhóm", "Team work"]),
    "Problem solving": ("soft_skill", ["Giải quyết vấn đề"]),
    "Stakeholder management": ("soft_skill", ["Stakeholder engagement"]),
    "Presentation": ("soft_skill", ["Thuyết trình", "Presentation skills"]),
    "Leadership": ("soft_skill", ["Lãnh đạo"]),
    "English": ("language", ["Tiếng Anh"]),
}

_BA = (
    r"business analyst|\bba\b|phân tích nghiệp vụ|system analyst|systems analyst|"
    r"business system|process analyst|functional analyst|nghiệp vụ"
)
_IT = (
    r"developer|engineer|software|\bdev\b|programmer|lập trình|devops|\bqa\b|\bqc\b|"
    r"tester|testing|kiểm thử|data |\bai\b|machine learning|\bml\b|backend|back-end|"
    r"frontend|front-end|full[- ]?stack|mobile|android|ios|\.net|java|python|php|golang|"
    r"cloud|security|an ninh|network|mạng|sysadmin|system admin|database|\bdba\b|"
    r"embedded|firmware|sre|architect|scrum master|tech lead|it support|helpdesk|"
    r"product owner|ui/ux|ux|automation|unity|game|\bsap\b|\berp\b|crm|odoo|blockchain"
)


def classify(title: str) -> str:
    t = f" {title.lower()} "
    if re.search(_BA, t):
        return "BA"
    if re.search(_IT, t):
        return "IT"
    return "Other"


def write_dictionary(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["canonical", "aliases", "category"])
        for canonical, (category, extra) in SKILLS.items():
            aliases = list(dict.fromkeys([canonical, *extra]))
            writer.writerow([canonical, "|".join(aliases), category])
    return len(SKILLS)


def write_roles(postings: Path, path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    with postings.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        rows = [(r["posting_id"], classify(r.get("title", ""))) for r in reader]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["posting_id", "role"])
        for pid, role in rows:
            writer.writerow([pid, role])
            counts[role] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postings", type=Path, default=Path("data/processed/postings.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/private"))
    args = parser.parse_args()
    n = write_dictionary(args.out_dir / "skill_dictionary_v1.csv")
    counts = write_roles(args.postings, args.out_dir / "role_labels_v1.csv")
    print(f"Wrote {n} dictionary entries and role labels: {dict(counts)}")


if __name__ == "__main__":
    main()
