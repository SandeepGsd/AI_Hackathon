import pandas as pd
from sentence_transformers import SentenceTransformer

class JobDescriptionAgent:
    def __init__(self, filepath):
        self.filepath = filepath
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.job_descriptions = self.load_descriptions()

    def load_descriptions(self):
        df = pd.read_csv(self.filepath, encoding='ISO-8859-1')
        return df['Job Description'].tolist()

    def get_embeddings(self):
        return self.model.encode(self.job_descriptions, convert_to_tensor=True)  # Tensor output
