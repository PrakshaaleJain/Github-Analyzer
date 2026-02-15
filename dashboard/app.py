import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="AI Self Analysis",
    layout="wide"
)

st.sidebar.title("Navigation")

section = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "Skills",
        "Topics",
        "Trajectory",
        "Quality"
    ]
)


############################################
# LOAD DATA
############################################

repos = pd.read_parquet("data/processed/repos_featured.parquet")
skills = pd.read_parquet("data/processed/skill_long.parquet")
clusters = pd.read_parquet("data/processed/repos_clustered.parquet")
docs = pd.read_parquet("data/processed/doc_scores.parquet")
naming = pd.read_parquet("data/processed/naming_scores.parquet")
year_features = pd.read_parquet("data/processed/year_features.parquet")

############################################
# HEADER
############################################

st.title("AI-Powered Developer Self-Analysis")
st.header("Key Insights")

st.markdown("""
- Shift from exploratory projects toward specialized ML systems  
- Documentation quality strongly correlates with repository popularity  
- Increasing project size suggests growing engineering maturity  
- Skill graph indicates concentration in AI infrastructure  
""")


st.markdown("""
This dashboard analyzes my GitHub activity using local LLMs,
statistical modeling, and machine learning to uncover patterns
in skills, engineering maturity, and career trajectory.
""")

############################################
# EXECUTIVE METRICS
############################################

col1, col2, col3, col4 = st.columns(4)

col1.metric("Repositories", len(repos))
col2.metric("Unique Skills", skills["skill"].nunique())
col3.metric("Avg Documentation Score", round(docs["final_doc_score"].mean(),2))
col4.metric("Dominant Language", repos["primary_language"].mode()[0])

st.divider()

############################################
# SKILLS SECTION
############################################

st.header("Skill Intelligence")

top_skills = (
    skills["skill"]
    .value_counts()
    .head(15)
    .reset_index()
)

fig = px.bar(
    top_skills,
    x="count",
    y="skill",
    orientation="h",
    title="Top Technical Skills"
)

st.plotly_chart(fig, use_container_width=True)

############################################
# TOPIC CLUSTERS
############################################

st.header("Project Topic Clusters")

cluster_counts = (
    clusters["cluster_label"]
    .value_counts()
    .reset_index()
)

fig = px.pie(
    cluster_counts,
    values="count",
    names="cluster_label",
    title="Project Distribution by Topic"
)

st.plotly_chart(fig, use_container_width=True)

############################################
# CAREER TRAJECTORY
############################################

st.header("Career Trajectory")

fig = px.bar(
    year_features,
    x="year",
    y="repo_count",
    title="Development Velocity"
)

st.plotly_chart(fig, use_container_width=True)

fig = px.line(
    year_features,
    x="year",
    y="avg_size_kb",
    markers=True,
    title="Project Depth Over Time"
)

st.plotly_chart(fig, use_container_width=True)

############################################
# DOCUMENTATION QUALITY
############################################

st.header("Engineering Quality")

fig = px.scatter(
    docs,
    x="final_doc_score",
    y="stars",
    title="Documentation Quality vs Popularity"
)

st.plotly_chart(fig, use_container_width=True)

############################################
# NAMING + DOC RELATIONSHIP
############################################

merged = naming.merge(
    docs,
    left_on="repo",
    right_on="repo"
)

fig = px.scatter(
    merged,
    x="naming_score",
    y="final_doc_score",
    title="Code Discipline Relationship"
)

st.plotly_chart(fig, use_container_width=True)

############################################
# RAW DATA EXPLORER
############################################

st.header("Explore Repository Data")

st.dataframe(
    repos[[
        "repo_name",
        "primary_language",
        "stars",
        "size_kb"
    ]]
)
