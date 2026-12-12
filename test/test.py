import pandas as pd
import torch
from transformers import DistilBertTokenizer, DistilBertModel
import pdfplumber
import os
from torch.nn.functional import cosine_similarity
from collections import defaultdict

# ======= Load Job Descriptions =======
jd_path = "Datset/Dataset/[Usecase 5] /job_description.csv"  # 📄 Update path if needed
df = pd.read_csv(jd_path, encoding='ISO-8859-1')

# ======= Load DistilBERT Model and Tokenizer =======
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
model = DistilBertModel.from_pretrained('distilbert-base-uncased')
model.eval()

# ======= Device Configuration =======
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# ======= Text Encoding Function =======
def encode_text(text):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).squeeze().cpu()

# ======= Embed Job Descriptions =======
jd_embeddings = []
for jd in df['Job Description']:
    embedding = encode_text(jd)
    jd_embeddings.append(embedding)

# ======= Extract and Embed Resumes =======
resume_dir = "Datset/Dataset/[Usecase 5] /CVs1/"  # 📁 Update to your resume folder
resume_embeddings = []

for filename in os.listdir(resume_dir):
    if filename.endswith(".pdf"):
        pdf_path = os.path.join(resume_dir, filename)
        with pdfplumber.open(pdf_path) as pdf:
            text = "\n".join(page.extract_text() for page in pdf.pages if page.extract_text())
        
        if text:
            embedding = encode_text(text)
            resume_embeddings.append((filename, embedding))

# ======= Compare Resumes with JDs =======
results = []

for jd_idx, jd_embed in enumerate(jd_embeddings):
    for resume_name, resume_embed in resume_embeddings:
        score = cosine_similarity(jd_embed.unsqueeze(0), resume_embed.unsqueeze(0)).item()
        results.append({
            "job_description_index": jd_idx,
            "resume": resume_name,
            "similarity": score
        })

# ======= Filter Resumes with ≥ 80% of Max Score =======
grouped = defaultdict(list)
for r in results:
    grouped[r['job_description_index']].append(r)

for jd_idx, matches in grouped.items():
    max_score = max(m['similarity'] for m in matches)
    threshold = 0.8 * max_score

    filtered_matches = [m for m in matches if m['similarity'] >= threshold]
    filtered_matches.sort(key=lambda x: x['similarity'], reverse=True)

    print(f"\n✅ Resumes matching Job #{jd_idx + 1} ({df['Job Title'][jd_idx]}) with ≥ 80% of max score ({threshold:.4f}):")
    for match in filtered_matches:
        print(f"  📄 Resume: {match['resume']} | Similarity: {match['similarity']:.4f}")
