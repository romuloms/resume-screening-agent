"""Small skill taxonomy so the agent can search for synonyms and concrete evidence
(e.g. a resume that says "Amazon S3" has AWS experience, even without the word "AWS")."""

RELATED_SKILLS: dict[str, list[str]] = {
    "aws": [
        "amazon web services",
        "s3",
        "ec2",
        "lambda",
        "bedrock",
        "dynamodb",
        "ecs",
        "sagemaker",
    ],
    "gcp": ["google cloud", "bigquery", "vertex ai", "cloud run", "gke"],
    "azure": ["microsoft azure", "azure openai", "azure ml", "azure functions", "aks"],
    "llm": [
        "large language model",
        "gpt",
        "openai",
        "claude",
        "anthropic",
        "gemini",
        "llama",
        "bedrock",
    ],
    "agents": [
        "langgraph",
        "tool calling",
        "function calling",
        "agent",
        "crewai",
        "autogen",
        "react",
    ],
    "langchain": ["langgraph", "lcel", "langsmith"],
    "rag": [
        "retrieval",
        "retrieval-augmented generation",
        "vector database",
        "embeddings",
        "reranking",
        "hybrid search",
        "pgvector",
        "pinecone",
        "opensearch",
        "faiss",
    ],
    "evaluation": ["evals", "ragas", "llm-as-a-judge", "golden dataset", "benchmark", "a/b test"],
    "python": ["fastapi", "django", "flask", "pandas", "pydantic", "pytest"],
    "fastapi": ["starlette", "uvicorn", "pydantic"],
    "docker": ["container", "kubernetes", "docker compose", "ecs"],
    "kubernetes": ["k8s", "eks", "gke", "aks", "helm"],
    "sql": ["postgresql", "mysql", "sql server", "sqlite"],
    "ci/cd": ["github actions", "gitlab ci", "jenkins", "pipelines"],
}


def related_skills(skill: str) -> list[str]:
    key = skill.strip().lower()
    if key in RELATED_SKILLS:
        return RELATED_SKILLS[key]
    # Reverse lookup: "s3" -> ["aws"], plus the siblings under that parent.
    parents = [parent for parent, children in RELATED_SKILLS.items() if key in children]
    return sorted(
        {p for p in parents} | {c for p in parents for c in RELATED_SKILLS[p] if c != key}
    )
