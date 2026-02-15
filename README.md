# AI-Powered Developer Self-Analysis using Local LLMs

This project analyzes my GitHub activity using **local large language models**, 
machine learning, and statistical techniques to uncover patterns in my technical 
skills, engineering maturity, and career trajectory.

Rather than treating LLMs as text generators, this system integrates them into a 
structured data pipeline to produce measurable developer intelligence.

Demo video [Youtube](https://youtu.be/OLRlYm4zzXM)


## Executive Summary

I built an end-to-end intelligence system that transforms raw GitHub data into 
actionable insights about my growth as an engineer.

The pipeline combines:

- Local LLM-based semantic extraction  
- Embedding-driven topic clustering  
- Hybrid documentation scoring  
- Temporal career modeling  
- Code discipline analysis  

All components were designed for reproducibility and analytical rigor.

## Architecture

GitHub API → Data Pipeline → Feature Engineering → Local LLM Extraction  
→ ML Clustering → Quality Scoring → Career Modeling → Interactive Dashboard

## Key Insights

- My work shows a clear shift from exploratory repositories toward specialized ML systems.
- Documentation quality strongly correlates with repository popularity.
- Increasing repository size suggests growing engineering maturity.
- Skill concentration indicates movement toward AI infrastructure work.
- Naming consistency improved over time, reflecting stronger code discipline.

## Local LLM Model Comparison

| Model | Role | Strengths | Weaknesses |
|--------|------------|-------------|--------------|
| Llama 3.1 | Primary extractor | High semantic accuracy | Higher latency |
| Mistral 7B | Secondary comparator | Faster inference | Slightly less precise |

### Evaluation Criteria
- JSON adherence  
- Skill precision  
- Hallucination rate  
- Latency  

Llama produced more reliable structured outputs, while Mistral provided faster inference.

## Dashboard

The Streamlit dashboard provides an interactive view of:

- Skill intelligence  
- Project clusters  
- Career trajectory  
- Engineering quality metrics  

![dashboard](images/dashboard.png)

## Technical Approach

### Data Engineering
- GitHub API ingestion  
- Structured parquet datasets  
- Feature engineering (entropy, activity, depth)

### LLM Integration
- Prompt library for reproducibility  
- Strict JSON outputs  
- Hybrid scoring architecture  

### Machine Learning
- Sentence-transformer embeddings  
- KMeans clustering with silhouette validation  
- Regression analysis on documentation vs popularity  

### Visualization
- Interactive Streamlit dashboard using Plotly

## Running Local LLMs

Install Ollama:

https://ollama.com

Pull models:

ollama pull llama3.1  
ollama pull mistral  

The pipeline defaults to Llama for extraction.

## How to Run

Clone repo:

git clone <repo>

Install dependencies:

pip install -r requirements.txt

Create `.env`:

GITHUB_TOKEN=your_token

Run pipeline:

python src/collect_data.py  
python src/clean_data.py  
python src/feature_engineering.py  

Launch dashboard:

streamlit run dashboard/app.py

## Project Structure

src/ → pipelines and ML modules  
data/ → raw and processed datasets  
dashboard/ → Streamlit app  
notebooks/ → analysis  
