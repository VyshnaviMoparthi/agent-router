"""Entry points.

python -m agent_router serve          # start the API
python -m agent_router ask "..."      # one-off question from the terminal
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os

from agent_router.config import get_settings


def _ask(message: str, as_json: bool) -> None:
    from agent_router.orchestrator import ChatRequest, Orchestrator

    async def run() -> None:
        orch = Orchestrator.from_settings(get_settings())
        try:
            resp = await orch.handle(ChatRequest(message=message))
        finally:
            await orch.aclose()
        if as_json:
            print(json.dumps(resp.model_dump(), indent=2, default=str))
        else:
            print(f"[{resp.agent} via {resp.route.method}] {resp.answer}")

    asyncio.run(run())


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent-router")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))  # noqa: S104
    serve.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("message")
    ask.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.cmd == "serve":
        import uvicorn

        from agent_router.api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port, log_config=None)
    else:
        _ask(args.message, args.json)


if __name__ == "__main__":
    main()
