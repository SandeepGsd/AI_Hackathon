
import pandas as pd

# Load with your custom encoding
df = pd.read_csv("/workspaces/AI_Hackathon/Datset/Dataset/[Usecase 5] /job_description_utf.csv", encoding="windows-1252")
print(df.iloc[1]['Job Description'])
# Optional: preview/clean/fix column names if needed
# df.columns = [col.strip() for col in df.columns]


resume_filter_agent_task:
  description: >
    extract the resume from pdf tool
  expected_output: >
    print how many resumes were given
    extracted resume data
    
    
  agent: resume_filter_agent



resume_filter_agent:
  role: >
    Resume Evaluator
  goal: >
    Evaluate resumes based on job requirements from the jd_analyst_task output and score them from 0 to 100
  backstory: >
    You are a recruitment specialist experienced in scoring resumes based on specific job needs.