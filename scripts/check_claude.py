"""Do the Anthropic key and models work? Two tiny requests, no DB.

    PYTHONPATH=. python scripts/check_claude.py
"""

import asyncio
import sys

from agora.backend.infrastructure.config import settings
from agora.backend.infrastructure.llm.providers import AnthropicProvider


async def _check(model: str) -> bool:
    try:
        data = await AnthropicProvider(model).parse_json(
            "Concert by Ana Ruiz on 3 May at Sala Sol.",
            system='Return ONLY JSON: {"title": "...", "location": "..."}',
            max_tokens=256,
        )
        print(model, "OK", data)
        return True
    except Exception as e:
        print(model, "FAIL", type(e).__name__, str(e)[:200])
        return False


async def main() -> None:
    models = dict.fromkeys([settings.anthropic_model, settings.anthropic_light_model])
    if not all([await _check(m) for m in models]):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
