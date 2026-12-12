import os
import pdfplumber
from sentence_transformers import SentenceTransformer

class ResumeAgent:
    def __init__(self, resume_folder):
        self.resume_folder = resume_folder
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def extract_text(self, path):
        text = ""
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                if page.extract_text():
                    text += page.extract_text() + "\n"
        return text

    def get_embeddings(self):
        embeddings = []
        for filename in os.listdir(self.resume_folder):
            if filename.endswith('.pdf'):
                full_path = os.path.join(self.resume_folder, filename)
                text = self.extract_text(full_path)
                if text:
                    emb = self.model.encode(text, convert_to_tensor=True)
                    embeddings.append((filename, emb))
        return embeddings
