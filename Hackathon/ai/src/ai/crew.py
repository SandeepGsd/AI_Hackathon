from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai_tools import PDFSearchTool, TXTSearchTool, CSVSearchTool
import pandas as pd


#customizinf pdfsearchtool

pdfTool = PDFSearchTool(
    pdf="/workspaces/AI_Hackathon/Datset/Dataset/[Usecase 5] /CVs1/C8564.pdf",
    config=dict(
        llm=dict(
            provider="ollama", # or google, openai, anthropic, llama2, ...
            config=dict(
                model="llama3.1",
                # temperature=0.5,
                # top_p=1,
                # stream=true,
            ),
        ),
        embedder=dict(
            provider="ollama", # or openai, ollama, ...
            config=dict(
                model="mxbai-embed-large",
                #task_type="retrieval_document",
                # title="Embeddings",
            ),
        ),
    )
)


# Customizing csvSearchTool

csvTool = CSVSearchTool(
    csv="/workspaces/AI_Hackathon/Datset/Dataset/[Usecase 5] /job_description_utf.csv",
    config=dict(
        llm=dict(
            provider="ollama", # or google, openai, anthropic, llama2, ...
            config=dict(
                model="llama3.1:8b",
                # temperature=0.5,
                # top_p=1,
                # stream=true,
            ),
        ),
        embedder=dict(
            provider="ollama", # or openai, ollama, ...
            config=dict(
                model="mxbai-embed-large",
                #task_type="retrieval_document",
                # title="Embeddings",
            ),
        ),
    )
)



# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators

@CrewBase
class AiHackathon():
    """AiHackathon crew"""

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    agents_config = 'config/agents.yaml'
    tasks_config = 'config/tasks.yaml'

    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def jd_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['jd_analyst'],
            verbose=True,
            tools = [csvTool]
        )

    """@agent
    def resume_filter_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['resume_filter_agent'],
            verbose=True
            #tools=[pdfTool]
            
        )"""

    # To learn more about structured task outputs,
    # task dependencies, and task callbacks, check out the documentation:
    # https://docs.crewai.com/concepts/tasks#overview-of-a-task
    @task
    def jd_analyst_task(self) -> Task:
        return Task(
            config=self.tasks_config['jd_analyst_task'],
            output_file='jd_report.md'
        )

    """@task
    def resume_filter_agent_task(self) -> Task:
        return Task(
            config=self.tasks_config['resume_filter_agent_task'],
            output_file='report.md'
        )"""

    @crew
    def crew(self) -> Crew:
        """Creates the AiHackathon crew"""
        # To learn how to add knowledge sources to your crew, check out the documentation:
        # https://docs.crewai.com/concepts/knowledge#what-is-knowledge

        return Crew(
            agents=self.agents, # Automatically created by the @agent decorator
            tasks=self.tasks, # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
            # process=Process.hierarchical, # In case you wanna use that instead https://docs.crewai.com/how-to/Hierarchical/
        )




from langchain_community.document_loaders import PyPDFLoader
import pandas as pd
import os

class Parser:
    JD_CSV_PATH = "/workspaces/AI_Hackathon/Datset/Dataset/[Usecase 5] /job_description.csv"
    RESUME_FOLDER = "/workspaces/AI_Hackathon/Datset/Dataset/[Usecase 5] /CVs1"
    MATCH_THRESHOLD = 80

# --- HELPERS ---
    @classmethod
    def extract_text_from_pdf(pdf_path):
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        return "\n".join([p.page_content for p in pages])
    @classmethod
    def load_all_resumes_text(cls):
        resume_texts = {}
        for filename in os.listdir(cls.RESUME_FOLDER):
            if filename.endswith(".pdf"):
                path = os.path.join(cls.RESUME_FOLDER, filename)
                text = cls.extract_text_from_pdf(path)
                resume_texts[filename] = text
        return resume_texts
    @classmethod
    def load_job_description_from_csv(cls):
        df = pd.read_csv(cls.JD_CSV_PATH, encoding = 'windows-1252')
        return df.iloc[0]['Job Description']