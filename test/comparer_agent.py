import torch
import torch.nn.functional as F

class ComparerAgent:
    def __init__(self, threshold=0.8):
        self.threshold = threshold  # Similarity threshold

    def compare(self, jd_embeddings, resume_embeddings):
        selected_resumes = []

        for jd_idx, jd_emb in enumerate(jd_embeddings):
            max_score = 0
            best_match = None
            matches = []

            for filename, resume_emb in resume_embeddings:
                jd_tensor = jd_emb if isinstance(jd_emb, torch.Tensor) else jd_emb[1]
                resume_tensor = resume_emb if isinstance(resume_emb, torch.Tensor) else resume_emb[1]
                score = F.cosine_similarity(jd_tensor.unsqueeze(0), resume_tensor.unsqueeze(0)).item()

                if score > max_score:
                    max_score = score
                    best_match = (filename, score)
                if score >= self.threshold:
                    matches.append((filename, score))

            selected_resumes.append({
                "job_description_index": jd_idx,
                "best_match": best_match,
                "matches_above_threshold": matches
            })

        return selected_resumes
