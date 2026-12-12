JD_CSV_PATH = "/workspaces/AI_Hackathon/Datset/Dataset/[Usecase 5] /job_description.csv"
RESUME_FOLDER = "/workspaces/AI_Hackathon/Datset/Dataset/[Usecase 5] /CVs1"
MATCH_THRESHOLD = 80


# sqlite version issue

__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import sqlite3

print(sqlite3.sqlite_version)

#----------------------------------------------------

import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
import os
from crewai import Agent, Task, Crew
from langchain_community.llms import Ollama




df = pd.read_csv(JD_CSV_PATH, encoding='windows-1252')
print(df.columns)
jd_text = df.iloc[0]['Job Description']


def extract_text_from_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    return "\n".join([p.page_content for p in pages])

def load_all_resumes_text(folder):
    resume_texts = {}
    for filename in os.listdir(folder):
        if filename.endswith(".pdf"):
            path = os.path.join(folder, filename)
            text = extract_text_from_pdf(path)
            resume_texts[filename] = text
    return resume_texts





llm = Ollama(model="llama2", api_base="http://localhost:11434")


# --- AGENTS ---
jd_agent = Agent(
    role="Job Description Analyst",
    goal="Extract key skills and candidate requirements from the job description",
    backstory="You're an expert HR analyst who understands job requirements deeply.",
    verbose=True,
    llm=llm
)

jd_task = Task(
    description=(
        f"From the following job description, extract a list of core job requirements and skills:"
    ),

    agent=jd_agent,

    expected_output="list of core job requirements and skills"
)


crew1 = Crew(
        agents=[jd_agent],
        tasks=[jd_task],
        verbose=True
    )
jd_output = crew1.kickoff({"job description":jd_text})
print(jd_output)




