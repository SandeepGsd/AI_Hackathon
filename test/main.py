from agents.job_description_agent import JobDescriptionAgent
from agents.resume_agent import ResumeAgent
from agents.comparer_agent import ComparerAgent

# Load and embed job descriptions
jd_agent = JobDescriptionAgent('data/job_description.csv')
jd_embeddings = jd_agent.get_embeddings()

# Extract and embed resumes
resume_agent = ResumeAgent('data/CVs1')
resume_embeddings = resume_agent.get_embeddings()

# Compare and match
comparer = ComparerAgent(threshold=0.8)
results = comparer.compare(jd_embeddings, resume_embeddings)

# Print results
for result in results:
    print(f"\nJob Description Index: {result['job_description_index']}")
    print(f"Best Match: {result['best_match']}")
    print("Matches above threshold:")
    for match in result['matches_above_threshold']:
        print(f"  - {match[0]}: {match[1]*100:.2f}%")
