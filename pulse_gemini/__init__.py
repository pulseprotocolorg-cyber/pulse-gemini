"""
PULSE-Gemini Adapter.

Bridge PULSE Protocol messages to Google Gemini API.
Same interface as pulse-openai and pulse-anthropic — swap provider in one line.

Example:
    >>> from pulse_gemini import GeminiAdapter
    >>> adapter = GeminiAdapter(api_key="AIza...")
    >>> from pulse import PulseMessage
    >>> msg = PulseMessage(action="ACT.QUERY.DATA", parameters={"query": "What is PULSE?"})
    >>> response = adapter.send(msg)
    >>> print(response.content["parameters"]["result"])
"""

from pulse_gemini.adapter import GeminiAdapter
from pulse_gemini.version import __version__

__all__ = ["GeminiAdapter", "__version__"]
