"""Tests for Gemini adapter.

All tests use mocked Gemini responses — no real API calls.
"""

import pytest
from unittest.mock import MagicMock, patch

from pulse.message import PulseMessage
from pulse.adapter import AdapterError, AdapterConnectionError

from pulse_gemini import GeminiAdapter


# --- Mock Helpers ---


def make_mock_response(content="Hello!", prompt_tokens=10, candidates_tokens=5,
                       total_tokens=15, finish_reason="STOP"):
    """Create a mock Gemini generate_content response."""
    mock = MagicMock()
    mock.text = content

    # Usage metadata
    mock.usage_metadata.prompt_token_count = prompt_tokens
    mock.usage_metadata.candidates_token_count = candidates_tokens
    mock.usage_metadata.total_token_count = total_tokens

    # Candidates with finish reason
    candidate = MagicMock()
    candidate.finish_reason.name = finish_reason
    mock.candidates = [candidate]

    return mock


# --- Fixtures ---


@pytest.fixture
def adapter():
    """Create a GeminiAdapter with mocked client."""
    a = GeminiAdapter(api_key="AIza-test-key")
    a._client = MagicMock()
    a.connected = True
    return a


@pytest.fixture
def query_message():
    return PulseMessage(
        action="ACT.QUERY.DATA",
        parameters={"query": "What is PULSE Protocol?"},
        sender="test-agent",
    )


@pytest.fixture
def sentiment_message():
    return PulseMessage(
        action="ACT.ANALYZE.SENTIMENT",
        parameters={"text": "I absolutely love this product!"},
        sender="test-agent",
    )


@pytest.fixture
def create_message():
    return PulseMessage(
        action="ACT.CREATE.TEXT",
        parameters={"instructions": "Write a haiku about AI"},
        sender="test-agent",
    )


@pytest.fixture
def translate_message():
    return PulseMessage(
        action="ACT.TRANSFORM.TRANSLATE",
        parameters={"text": "Hello, world!", "target_language": "French"},
        sender="test-agent",
    )


@pytest.fixture
def summarize_message():
    return PulseMessage(
        action="ACT.TRANSFORM.SUMMARIZE",
        parameters={"text": "A very long article about quantum computing..."},
        sender="test-agent",
    )


# --- Test Initialization ---


class TestGeminiAdapterInit:
    """Test adapter initialization."""

    def test_basic_init(self):
        adapter = GeminiAdapter(api_key="AIza-test")
        assert adapter.name == "gemini"
        assert adapter.default_model == "gemini-2.0-flash"
        assert adapter.connected is False

    def test_custom_model(self):
        adapter = GeminiAdapter(api_key="AIza-test", model="gemini-2.0-pro")
        assert adapter.default_model == "gemini-2.0-pro"

    def test_repr(self):
        adapter = GeminiAdapter(api_key="AIza-test")
        r = repr(adapter)
        assert "gemini-2.0-flash" in r
        assert "False" in r


# --- Test Connection ---


class TestGeminiConnection:

    def test_connect_without_key_raises(self):
        adapter = GeminiAdapter()
        with pytest.raises(AdapterConnectionError, match="API key required"):
            adapter.connect()

    @patch("pulse_gemini.adapter.genai")
    def test_connect_creates_client(self, mock_genai):
        adapter = GeminiAdapter(api_key="AIza-test")
        adapter.connect()
        mock_genai.Client.assert_called_once_with(api_key="AIza-test")
        assert adapter.connected is True
        assert adapter._client is not None

    def test_disconnect(self, adapter):
        adapter.disconnect()
        assert adapter.connected is False
        assert adapter._client is None


# --- Test to_native ---


class TestToNative:

    def test_query_message(self, adapter, query_message):
        native = adapter.to_native(query_message)
        assert native["model"] == "gemini-2.0-flash"
        assert "What is PULSE Protocol?" in native["contents"]
        assert "config" not in native  # No config for simple queries

    def test_sentiment_has_system_instruction(self, adapter, sentiment_message):
        native = adapter.to_native(sentiment_message)
        assert "config" in native
        assert "system_instruction" in native["config"]
        assert "sentiment" in native["config"]["system_instruction"].lower()

    def test_create_message(self, adapter, create_message):
        native = adapter.to_native(create_message)
        assert "Write a haiku" in native["contents"]

    def test_translate_includes_language(self, adapter, translate_message):
        native = adapter.to_native(translate_message)
        assert "French" in native["contents"]

    def test_summarize_has_system_instruction(self, adapter, summarize_message):
        native = adapter.to_native(summarize_message)
        assert "config" in native
        assert "summarize" in native["config"]["system_instruction"].lower()

    def test_custom_model_override(self, adapter):
        msg = PulseMessage(
            action="ACT.QUERY.DATA",
            parameters={"query": "test", "model": "gemini-2.0-pro"},
        )
        native = adapter.to_native(msg)
        assert native["model"] == "gemini-2.0-pro"

    def test_custom_max_tokens(self, adapter):
        msg = PulseMessage(
            action="ACT.QUERY.DATA",
            parameters={"query": "test", "max_tokens": 2048},
        )
        native = adapter.to_native(msg)
        assert native["config"]["max_output_tokens"] == 2048

    def test_temperature_passed(self, adapter):
        msg = PulseMessage(
            action="ACT.QUERY.DATA",
            parameters={"query": "test", "temperature": 0.9},
        )
        native = adapter.to_native(msg)
        assert native["config"]["temperature"] == 0.9

    def test_custom_system_prompt(self, adapter):
        msg = PulseMessage(
            action="ACT.ANALYZE.SENTIMENT",
            parameters={"text": "hello", "system_prompt": "You are a pirate."},
        )
        native = adapter.to_native(msg)
        assert native["config"]["system_instruction"] == "You are a pirate."

    def test_missing_content_raises(self, adapter):
        msg = PulseMessage(
            action="ACT.QUERY.DATA",
            parameters={"temperature": 0.5},
        )
        with pytest.raises(AdapterError, match="Missing content parameter"):
            adapter.to_native(msg)

    def test_data_parameter(self, adapter):
        msg = PulseMessage(
            action="ACT.ANALYZE.PATTERN",
            parameters={"data": "[1, 2, 3, 4, 5]"},
        )
        native = adapter.to_native(msg)
        assert "Analyze this data" in native["contents"]

    def test_prompt_parameter(self, adapter):
        msg = PulseMessage(
            action="ACT.CREATE.TEXT",
            parameters={"prompt": "Write something creative"},
        )
        native = adapter.to_native(msg)
        assert "Write something creative" in native["contents"]


# --- Test call_api ---


class TestCallAPI:

    def test_successful_call(self, adapter):
        adapter._client.models.generate_content.return_value = make_mock_response(
            content="PULSE is a semantic protocol.",
            prompt_tokens=15,
            candidates_tokens=8,
            total_tokens=23,
        )

        result = adapter.call_api({
            "model": "gemini-2.0-flash",
            "contents": "What is PULSE?",
        })

        assert result["content"] == "PULSE is a semantic protocol."
        assert result["usage"]["input_tokens"] == 15
        assert result["usage"]["output_tokens"] == 8
        assert result["usage"]["total_tokens"] == 23
        assert result["finish_reason"] == "STOP"

    def test_call_with_config(self, adapter):
        adapter._client.models.generate_content.return_value = make_mock_response()

        adapter.call_api({
            "model": "gemini-2.0-flash",
            "contents": "test",
            "config": {"system_instruction": "You are helpful.", "max_output_tokens": 500},
        })

        adapter._client.models.generate_content.assert_called_once()

    def test_auto_connect(self):
        with patch("pulse_gemini.adapter.genai") as mock_genai:
            adapter = GeminiAdapter(api_key="AIza-test")
            mock_client = MagicMock()
            mock_genai.Client.return_value = mock_client
            mock_client.models.generate_content.return_value = make_mock_response()

            result = adapter.call_api({
                "model": "gemini-2.0-flash",
                "contents": "test",
            })
            assert adapter.connected is True
            assert result["content"] == "Hello!"

    def test_permission_denied_error(self, adapter):
        from google.api_core.exceptions import PermissionDenied
        adapter._client.models.generate_content.side_effect = PermissionDenied("Invalid API key")

        with pytest.raises(AdapterError, match="authentication failed"):
            adapter.call_api({"model": "x", "contents": "test"})

    def test_rate_limit_error(self, adapter):
        from google.api_core.exceptions import ResourceExhausted
        adapter._client.models.generate_content.side_effect = ResourceExhausted("Quota exceeded")

        with pytest.raises(AdapterError, match="rate limit"):
            adapter.call_api({"model": "x", "contents": "test"})

    def test_service_unavailable_error(self, adapter):
        from google.api_core.exceptions import ServiceUnavailable
        adapter._client.models.generate_content.side_effect = ServiceUnavailable("Service down")

        with pytest.raises(AdapterConnectionError, match="Cannot reach"):
            adapter.call_api({"model": "x", "contents": "test"})

    def test_invalid_argument_error(self, adapter):
        from google.api_core.exceptions import InvalidArgument
        adapter._client.models.generate_content.side_effect = InvalidArgument("Bad request")

        with pytest.raises(AdapterError, match="invalid argument"):
            adapter.call_api({"model": "x", "contents": "test"})

    def test_value_error(self, adapter):
        adapter._client.models.generate_content.side_effect = ValueError("No text in response")

        with pytest.raises(AdapterError, match="response error"):
            adapter.call_api({"model": "x", "contents": "test"})


# --- Test from_native ---


class TestFromNative:

    def test_response_conversion(self, adapter):
        native = {
            "content": "The answer is 42.",
            "model": "gemini-2.0-flash",
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            "finish_reason": "STOP",
        }
        response = adapter.from_native(native)
        assert isinstance(response, PulseMessage)
        assert response.content["parameters"]["result"] == "The answer is 42."
        assert response.content["parameters"]["model"] == "gemini-2.0-flash"
        assert response.content["parameters"]["finish_reason"] == "STOP"

    def test_response_with_empty_usage(self, adapter):
        native = {
            "content": "Result",
            "model": "gemini-2.0-flash",
            "usage": {},
            "finish_reason": "STOP",
        }
        response = adapter.from_native(native)
        assert response.content["parameters"]["usage"] == {}


# --- Test Full Pipeline ---


class TestFullPipeline:

    def test_query_pipeline(self, adapter, query_message):
        adapter._client.models.generate_content.return_value = make_mock_response(
            content="PULSE is a semantic protocol for AI communication.",
        )
        response = adapter.send(query_message)

        assert isinstance(response, PulseMessage)
        assert response.type == "RESPONSE"
        assert response.envelope["receiver"] == "test-agent"
        assert response.envelope["sender"] == "adapter:gemini"
        assert "PULSE is a semantic" in response.content["parameters"]["result"]

    def test_sentiment_pipeline(self, adapter, sentiment_message):
        adapter._client.models.generate_content.return_value = make_mock_response(
            content='{"sentiment": "positive", "confidence": 0.95}',
        )
        response = adapter.send(sentiment_message)
        assert response.type == "RESPONSE"
        assert "positive" in response.content["parameters"]["result"]

    def test_translate_pipeline(self, adapter, translate_message):
        adapter._client.models.generate_content.return_value = make_mock_response(
            content="Bonjour, le monde!",
        )
        response = adapter.send(translate_message)
        assert response.type == "RESPONSE"
        assert "Bonjour" in response.content["parameters"]["result"]

    def test_pipeline_tracks_requests(self, adapter, query_message):
        adapter._client.models.generate_content.return_value = make_mock_response()
        adapter.send(query_message)
        adapter.send(query_message)
        assert adapter._request_count == 2
        assert adapter._error_count == 0

    def test_pipeline_error_tracking(self, adapter, query_message):
        from google.api_core.exceptions import PermissionDenied
        adapter._client.models.generate_content.side_effect = PermissionDenied("bad key")
        with pytest.raises(AdapterError):
            adapter.send(query_message)
        assert adapter._error_count == 1


# --- Test Supported Actions ---


class TestSupportedActions:

    def test_supported_actions_list(self, adapter):
        actions = adapter.supported_actions
        assert len(actions) == 6
        assert "ACT.QUERY.DATA" in actions
        assert "ACT.ANALYZE.SENTIMENT" in actions
        assert "ACT.CREATE.TEXT" in actions
        assert "ACT.TRANSFORM.TRANSLATE" in actions
        assert "ACT.TRANSFORM.SUMMARIZE" in actions

    def test_supports_check(self, adapter):
        assert adapter.supports("ACT.QUERY.DATA") is True
        assert adapter.supports("ACT.TRANSACT.REQUEST") is False


# --- Test Provider Switching ---


class TestProviderSwitching:
    """Prove that switching providers is trivial."""

    def test_same_actions_as_openai(self):
        """Gemini adapter has the same supported actions as OpenAI."""
        from pulse_openai import OpenAIAdapter

        openai = OpenAIAdapter(api_key="sk-test")
        gemini = GeminiAdapter(api_key="AIza-test")

        assert set(openai.supported_actions) == set(gemini.supported_actions)

    def test_same_actions_as_anthropic(self):
        """Gemini adapter has the same supported actions as Anthropic."""
        from pulse_anthropic import AnthropicAdapter

        anthropic = AnthropicAdapter(api_key="sk-ant-test")
        gemini = GeminiAdapter(api_key="AIza-test")

        assert set(anthropic.supported_actions) == set(gemini.supported_actions)

    def test_same_message_works(self, adapter, query_message):
        """Same PULSE message works with Gemini adapter."""
        adapter._client.models.generate_content.return_value = make_mock_response(content="test")

        response = adapter.send(query_message)
        assert response.type == "RESPONSE"
        assert response.content["parameters"]["result"] == "test"
