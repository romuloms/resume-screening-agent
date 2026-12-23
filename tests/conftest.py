import pytest
from langchain_core.runnables import RunnableLambda

SAMPLE_RESUME = """Jane Doe
jane.doe@example.com | +1 (555) 123-4567 | linkedin.com/in/janedoe

EXPERIENCE

Senior Backend Engineer, Acme Corp (2021-03 to present)
- Built FastAPI services for an internal LLM assistant used by 500 employees.
- Deployed services on AWS using ECS and S3.

Backend Engineer, Beta Inc (2019-01 to 2021-02)
- Developed Django REST APIs and PostgreSQL schemas.

INTERESTS
- Want to learn Kubernetes.
"""


@pytest.fixture
def sample_resume() -> str:
    return SAMPLE_RESUME


class ScriptedLLM:
    """Stands in for a chat model: returns pre-written responses in order.

    Exposes only what build_graph uses (bind_tools and with_structured_output).
    """

    def __init__(self, agent_responses, structured_outputs):
        self._agent_responses = iter(agent_responses)
        self._structured = structured_outputs
        self.agent_calls = 0
        self.prompts = []  # the messages of every call, in order

    def bind_tools(self, tools):
        def respond(messages):
            self.agent_calls += 1
            self.prompts.append(messages)
            # A fresh copy each time, like a real model: add_messages replaces messages
            # that share an id instead of appending them.
            return next(self._agent_responses).model_copy(update={"id": None})

        return RunnableLambda(respond)

    def with_structured_output(self, schema):
        def respond(messages):
            self.prompts.append(messages)
            return self._structured[schema]

        return RunnableLambda(respond)
