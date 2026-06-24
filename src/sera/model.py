from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from sera.config import Settings


def make_model(settings: Settings) -> BaseChatModel:
    """The single fixed model M used for agents, judge, and proposer."""
    if settings.mock:
        # Deterministic stand-in; real callers in mock mode should inject scripted
        # fakes via make_fake_model. This default avoids accidental network use.
        return FakeListChatModel(responses=["mock-response"])
    if not settings.openrouter_api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required for non-mock runs")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.model_id,
        base_url=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key,
        temperature=0.0,
    )


def make_fake_model(responses: list[str]) -> BaseChatModel:
    """A fake chat model that cycles `responses` as message content."""
    return FakeListChatModel(responses=responses)
