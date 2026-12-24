"""Small skill taxonomy so the agent can search for synonyms and concrete evidence
(e.g. a resume that says "Amazon S3" has AWS experience, even without the word "AWS")."""

from screening_agent.resume_index import contains_phrase, normalize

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
    "cloud": [
        "aws",
        "amazon web services",
        "gcp",
        "google cloud",
        "azure",
        "microsoft azure",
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


_TERMS = {
    normalize(t): t for parent, children in RELATED_SKILLS.items() for t in (parent, *children)
}


def _related_to(term: str) -> set[str]:
    if term in RELATED_SKILLS:
        return set(RELATED_SKILLS[term])
    # Reverse lookup: "s3" -> "aws", plus the siblings under that parent.
    parents = [parent for parent, children in RELATED_SKILLS.items() if term in children]
    return {*parents, *(c for p in parents for c in RELATED_SKILLS[p])}


def known_skills(text: str) -> set[str]:
    """Skills of the taxonomy named in the text."""
    text = normalize(text)
    found = [t for t in _TERMS if contains_phrase(text, t)]
    # Keep the longest match: "azure openai" is one skill, not "azure" plus "openai".
    found = [t for t in found if not any(t != o and contains_phrase(o, t) for o in found)]
    return {_TERMS[t] for t in found}


def related_skills(skill: str) -> list[str]:
    """Related terms for every known skill named in the text, which can be a whole phrase:
    models pass "AWS GCP Azure" or "retrieval-augmented generation (RAG)" as one skill."""
    names = known_skills(skill)
    return sorted({r for name in names for r in _related_to(name)} - names)
