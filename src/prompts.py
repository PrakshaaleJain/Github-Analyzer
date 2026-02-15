SKILL_EXTRACTION_PROMPT = """
You are analyzing a GitHub repository.

Extract ONLY technical skills clearly evidenced.

Return STRICT JSON:

{{
 "skills": [],
 "frameworks": [],
 "domains": []
}}

Repository:
{context}
"""

CLUSTER_LABEL_PROMPT = """
You are analyzing a group of GitHub repositories.

Provide a 2-4 word topic label.

Repositories:
{repos}

Return ONLY the label.
"""

CAREER_NARRATIVE_PROMPT = """
You are analyzing a software developer's career trajectory.

Using ONLY the evidence below, write a professional 150-200 word
career progression narrative.

Avoid exaggeration.
Be analytical and neutral.

Evidence:
{evidence}
"""

DOC_QUALITY_PROMPT = """
You are evaluating the documentation quality of a GitHub repository.

Score each dimension from 0 to 5.

Return STRICT JSON:

{{
 "structure": ,
 "installation": ,
 "examples": ,
 "clarity": ,
 "completeness":
}}

Rules:
- Be strict.
- Do NOT inflate scores.
- Base judgment ONLY on provided README.

README:
{readme}
"""
