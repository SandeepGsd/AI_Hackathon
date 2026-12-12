import torch
import torch.nn.functional as F

class ComparerAgent:
    def __init__(self, threshold=0.8):
        self.threshold = threshold

    def compare(self, jd_embeddings, resume_embeddings):
        selected_resumes = []

        for jd_idx, jd_emb in enumerate(jd_embeddings):
            max_score = 0
            best_match = None
            matches = []

            for filename, resume_emb in resume_embeddings:
                score = F.cosine_similarity(jd_emb.unsqueeze(0), resume_emb.unsqueeze(0)).item()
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
