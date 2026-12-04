from app.ai import rag
from app.ai.providers import ProviderRateLimited, ProviderUnavailable
from app.core.config import get_settings


class DownEmbedder:
    """Stands in for an embedding service that is rate-limited, rejecting the key, or down."""
    name = "down"
    cache_id = "down"

    def embed(self, texts):
        raise ProviderUnavailable("AI provider returned 400")


class LimitedEmbedder(DownEmbedder):
    def embed(self, texts):
        raise ProviderRateLimited("AI provider rate limit reached", 30)


def _kb(embedder):
    return rag.KnowledgeBase(get_settings().knowledge_dir, None, embedder)


def test_hindi_question_still_finds_guides_when_embeddings_fail():
    hits = _kb(DownEmbedder()).search("धान में बुवाई कब करें?", 4)
    assert hits, "guides should still answer when the embedding service is down"
    assert any("धान" in h.chunk_text or "Paddy" in h.chunk_text or "paddy" in h.chunk_text.lower() for h in hits)


def test_rate_limited_embeddings_fall_back_too():
    assert _kb(LimitedEmbedder()).search("wheat sowing time", 4)


def test_unrelated_question_returns_nothing_rather_than_noise():
    assert _kb(DownEmbedder()).search("zzzz qqqq", 4) == []
