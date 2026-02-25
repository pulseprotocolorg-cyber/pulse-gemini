"""Google Gemini adapter for PULSE Protocol.

Translates PULSE semantic messages to Google Gemini API and back.
Same interface as OpenAIAdapter and AnthropicAdapter — swap provider in one line.

Uses the new google-genai SDK (recommended by Google, replaces google-generativeai).

Example:
    >>> adapter = GeminiAdapter(api_key="AIza...")
    >>> msg = PulseMessage(
    ...     action="ACT.QUERY.DATA",
    ...     parameters={"query": "Explain quantum computing"}
    ... )
    >>> response = adapter.send(msg)
    >>> print(response.content["parameters"]["result"])
"""

from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types
from google.api_core import exceptions as google_exceptions

from pulse.message import PulseMessage
from pulse.adapter import PulseAdapter, AdapterError, AdapterConnectionError


# Map PULSE actions to Gemini system instructions
ACTION_PROMPTS = {
    "ACT.ANALYZE.SENTIMENT": (
        "Analyze the sentiment of the following text. "
        "Respond with a JSON object: "
        '{"sentiment": "positive|negative|neutral|mixed", '
        '"confidence": 0.0-1.0, "explanation": "brief reason"}'
    ),
    "ACT.ANALYZE.PATTERN": (
        "Analyze the following data for patterns and trends. "
        "Respond with a JSON object: "
        '{"patterns": ["pattern1", ...], "summary": "brief summary"}'
    ),
    "ACT.CREATE.TEXT": (
        "Generate text based on the following instructions."
    ),
    "ACT.TRANSFORM.TRANSLATE": (
        "Translate the following text. "
        "Output only the translation, nothing else."
    ),
    "ACT.TRANSFORM.SUMMARIZE": (
        "Summarize the following text concisely."
    ),
}

# Default model for each action type
DEFAULT_MODELS = {
    "ACT.ANALYZE.SENTIMENT": "gemini-2.0-flash",
    "ACT.ANALYZE.PATTERN": "gemini-2.0-flash",
    "ACT.CREATE.TEXT": "gemini-2.0-flash",
    "ACT.QUERY.DATA": "gemini-2.0-flash",
    "ACT.TRANSFORM.TRANSLATE": "gemini-2.0-flash",
    "ACT.TRANSFORM.SUMMARIZE": "gemini-2.0-flash",
}


class GeminiAdapter(PulseAdapter):
    """PULSE adapter for Google Gemini API.

    Translates PULSE semantic actions to Google Gemini API calls.
    Same interface as OpenAIAdapter and AnthropicAdapter — switching
    providers is one line change.

    Uses the new google-genai SDK with client-based architecture.

    Supported PULSE actions:
        - ACT.QUERY.DATA — ask a question, get an answer
        - ACT.CREATE.TEXT — generate text from instructions
        - ACT.ANALYZE.SENTIMENT — analyze text sentiment
        - ACT.ANALYZE.PATTERN — find patterns in data
        - ACT.TRANSFORM.TRANSLATE — translate text
        - ACT.TRANSFORM.SUMMARIZE — summarize text

    Example:
        >>> # Same code as OpenAI/Anthropic — just change the adapter
        >>> # adapter = OpenAIAdapter(api_key="sk-...")
        >>> # adapter = AnthropicAdapter(api_key="sk-ant-...")
        >>> adapter = GeminiAdapter(api_key="AIza...")
        >>> msg = PulseMessage(
        ...     action="ACT.ANALYZE.SENTIMENT",
        ...     parameters={"text": "I love this product!"}
        ... )
        >>> response = adapter.send(msg)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.0-flash",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            name="gemini",
            base_url="https://generativelanguage.googleapis.com",
            config=config or {},
        )
        self.default_model = model
        self._api_key = api_key
        self._client: Optional[genai.Client] = None

    def connect(self) -> None:
        """Initialize Gemini client.

        Raises:
            AdapterConnectionError: If API key is missing
        """
        if not self._api_key:
            raise AdapterConnectionError(
                "Google API key required. Pass api_key= or set GOOGLE_API_KEY env var."
            )

        try:
            self._client = genai.Client(api_key=self._api_key)
            self.connected = True
        except Exception as e:
            raise AdapterConnectionError(f"Failed to initialize Gemini client: {e}") from e

    def disconnect(self) -> None:
        """Reset Gemini client."""
        self._client = None
        self.connected = False

    def to_native(self, message: PulseMessage) -> Dict[str, Any]:
        """Convert PULSE message to Gemini API request.

        Args:
            message: PULSE message with action and parameters

        Returns:
            Dictionary with model name, contents, and config
        """
        action = message.content["action"]
        params = message.content.get("parameters", {})

        # Build user content
        user_content = self._build_user_content(action, params)

        # Build system instruction
        system_instruction = self._build_system_prompt(action, params)

        # Select model
        model = params.get("model", DEFAULT_MODELS.get(action, self.default_model))

        # Build generation config
        config_kwargs = {}
        if "max_tokens" in params:
            config_kwargs["max_output_tokens"] = params["max_tokens"]
        if "temperature" in params:
            config_kwargs["temperature"] = params["temperature"]
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction

        request = {
            "model": model,
            "contents": user_content,
        }

        if config_kwargs:
            request["config"] = config_kwargs

        return request

    def call_api(self, native_request: Dict[str, Any]) -> Dict[str, Any]:
        """Call Google Gemini API.

        Args:
            native_request: Gemini-formatted request dict

        Returns:
            Dictionary with response data
        """
        if not self._client:
            self.connect()

        try:
            # Build config if present
            config = None
            if "config" in native_request:
                config = types.GenerateContentConfig(**native_request["config"])

            # Generate response using new client-based API
            response = self._client.models.generate_content(
                model=native_request["model"],
                contents=native_request["contents"],
                config=config,
            )

            # Extract usage metadata
            usage = {}
            if hasattr(response, "usage_metadata") and response.usage_metadata:
                usage = {
                    "input_tokens": getattr(
                        response.usage_metadata, "prompt_token_count", 0
                    ),
                    "output_tokens": getattr(
                        response.usage_metadata, "candidates_token_count", 0
                    ),
                    "total_tokens": getattr(
                        response.usage_metadata, "total_token_count", 0
                    ),
                }

            # Extract finish reason
            finish_reason = "UNKNOWN"
            if response.candidates:
                fr = getattr(response.candidates[0], "finish_reason", None)
                if fr is not None:
                    finish_reason = fr.name if hasattr(fr, "name") else str(fr)

            return {
                "content": response.text,
                "model": native_request["model"],
                "usage": usage,
                "finish_reason": finish_reason,
            }

        except google_exceptions.InvalidArgument as e:
            raise AdapterError(f"Gemini invalid argument: {e}") from e
        except google_exceptions.PermissionDenied as e:
            raise AdapterError(
                f"Gemini authentication failed. Check your API key. {e}"
            ) from e
        except google_exceptions.ResourceExhausted as e:
            raise AdapterError(
                f"Gemini rate limit exceeded. Retry later. {e}"
            ) from e
        except google_exceptions.ServiceUnavailable as e:
            raise AdapterConnectionError(
                f"Cannot reach Gemini API: {e}"
            ) from e
        except google_exceptions.GoogleAPIError as e:
            raise AdapterError(f"Gemini API error: {e}") from e
        except ValueError as e:
            raise AdapterError(f"Gemini response error: {e}") from e

    def from_native(self, native_response: Dict[str, Any]) -> PulseMessage:
        """Convert Gemini response to PULSE message.

        Args:
            native_response: Response dict from call_api()

        Returns:
            PULSE response message with result and metadata
        """
        return PulseMessage(
            action="ACT.RESPOND",
            parameters={
                "result": native_response["content"],
                "model": native_response["model"],
                "usage": native_response.get("usage", {}),
                "finish_reason": native_response.get("finish_reason"),
            },
            validate=False,
        )

    @property
    def supported_actions(self) -> List[str]:
        """Actions this adapter supports."""
        return [
            "ACT.QUERY.DATA",
            "ACT.CREATE.TEXT",
            "ACT.ANALYZE.SENTIMENT",
            "ACT.ANALYZE.PATTERN",
            "ACT.TRANSFORM.TRANSLATE",
            "ACT.TRANSFORM.SUMMARIZE",
        ]

    def _build_user_content(self, action: str, params: Dict[str, Any]) -> str:
        """Build user message content from PULSE parameters."""
        if "query" in params:
            return params["query"]

        if "text" in params:
            text = params["text"]
            if action == "ACT.TRANSFORM.TRANSLATE":
                target_lang = params.get("target_language", "English")
                return f"Translate to {target_lang}:\n\n{text}"
            return text

        if "instructions" in params:
            return params["instructions"]

        if "data" in params:
            return f"Analyze this data:\n\n{params['data']}"

        if "prompt" in params:
            return params["prompt"]

        raise AdapterError(
            f"Missing content parameter. For {action}, provide one of: "
            "'query', 'text', 'instructions', 'data', or 'prompt'."
        )

    def _build_system_prompt(self, action: str, params: Dict[str, Any]) -> Optional[str]:
        """Build system instruction based on PULSE action."""
        if "system_prompt" in params:
            return params["system_prompt"]

        if action in ACTION_PROMPTS:
            return ACTION_PROMPTS[action]

        return None

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"GeminiAdapter(model='{self.default_model}', "
            f"connected={self.connected})"
        )
