# agents/jd_parser.py
import pandas as pd
from transformers import DistilBertTokenizer, DistilBertModel
import torch

class JDParser:
    def __init__(self, jd_path):
        self.jd_path = jd_path
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.model = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def encode_text(self, text):
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).squeeze().cpu()

    def embed(self):
        df = pd.read_csv(self.jd_path, encoding='ISO-8859-1')
        jd_embeddings = [(row['Job Title'], self.encode_text(row['Job Description'])) for _, row in df.iterrows()]
        return jd_embeddings
