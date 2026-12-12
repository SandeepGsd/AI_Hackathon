import os
import pdfplumber
import torch
from transformers import DistilBertTokenizer, DistilBertModel

class ResumeParser:
    def __init__(self, resume_dir):
        self.resume_dir = resume_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.model = DistilBertModel.from_pretrained('distilbert-base-uncased').to(self.device)
        self.model.eval()

    def extract_text(self, filepath):
        with pdfplumber.open(filepath) as pdf:
            return "\n".join(page.extract_text() for page in pdf.pages if page.extract_text())

    def encode_text(self, text):
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).squeeze().cpu()

    def run(self):
        resume_embeddings = []
        for filename in os.listdir(self.resume_dir):
            if filename.endswith(".pdf"):
                filepath = os.path.join(self.resume_dir, filename)
                text = self.extract_text(filepath)
                if text:
                    embedding = self.encode_text(text)
                    resume_embeddings.append((filename, embedding))
        return resume_embeddings
