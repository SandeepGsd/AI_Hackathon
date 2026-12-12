import os
import pandas as pd
from crewai import Agent, Task, Crew
from langchain.llms import Ollama
from langchain.document_loaders import PyPDFLoader

# --- CONFIG ---
JD_CSV_PATH = "/workspaces/AI_Hackathon/Datset/Dataset/[Usecase 5] /job_description.csv"
RESUME_FOLDER = "/workspaces/AI_Hackathon/Datset/Dataset/[Usecase 5] /CVs1"
MATCH_THRESHOLD = 80

# --- HELPERS ---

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

def load_job_description_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    return df.iloc[0]['Description']

# --- LLM SETUP ---
llm = Ollama(model="llama2")

# --- AGENTS ---
jd_agent = Agent(
    role="Job Description Analyst",
    goal="Extract key skills and candidate requirements from the job description",
    backstory="You're an expert HR analyst who understands job requirements deeply.",
    verbose=True,
    llm=llm
)

resume_agent = Agent(
    role="Resume Evaluator",
    goal="Evaluate resumes based on job requirements and score them from 0 to 100",
    backstory="You are a recruitment specialist experienced in scoring resumes based on specific job needs.",
    verbose=True,
    llm=llm
)

# --- TASKS ---

jd_text = load_job_description_from_csv(JD_CSV_PATH)

jd_task = Task(
    description=(
        f"From the following job description, extract a list of core job requirements and skills:\n\n{jd_text}"
    ),
    agent=jd_agent
)

resume_task_description_template = """
Compare each of the following resumes to the extracted job requirements below.
Give a numeric score from 0 to 100 for each, based on relevance.
Return only those resumes that score 80 or higher.

Job Requirements:
{jd_output}

Resumes:
{resume_texts}
"""

def create_resume_task(jd_output, resume_texts):
    resume_blobs = ""
    for name, text in resume_texts.items():
        resume_blobs += f"\n--- Resume: {name} ---\n{text}\n"

    final_desc = resume_task_description_template.format(
        jd_output=jd_output.strip(),
        resume_texts=resume_blobs.strip()
    )

    return Task(
        description=final_desc,
        agent=resume_agent
    )

# --- CREW EXECUTION ---

def run_crew():
    print("📥 Loading resumes...")
    resumes = load_all_resumes_text(RESUME_FOLDER)

    print("🚀 Running Job Description Agent...")
    crew1 = Crew(
        agents=[jd_agent],
        tasks=[jd_task],
        verbose=True
    )
    jd_output = crew1.run()

    print("🧠 JD Agent Output:\n", jd_output[:300], "...\n")

    print("🤖 Creating Resume Task based on JD output...")
    resume_task = create_resume_task(jd_output, resumes)

    print("🚀 Running Resume Evaluation Agent...")
    crew2 = Crew(
        agents=[resume_agent],
        tasks=[resume_task],
        verbose=True
    )
    result = crew2.run()

    print("\n✅ Matching Resumes:\n", result)

if __name__ == "__main__":
    run_crew()
