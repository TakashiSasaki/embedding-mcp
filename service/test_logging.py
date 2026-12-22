import json
import unittest
from unittest.mock import patch

from mcp.types import CallToolRequest, CallToolRequestParams, CallToolResult, ServerResult, TextContent

import main


class _FakeTool:
    def __init__(self, name):
        self.name = name
        self.parameters = {"properties": {"model": {}}}


class _FakeToolManager:
    def list_tools(self):
        return [_FakeTool("embed"), _FakeTool("embed_batch")]


class _FakeRequestContext:
    request = None


class _FakeServer:
    def __init__(self, handler):
        self.request_handlers = {CallToolRequest: handler}
        self.request_context = _FakeRequestContext()


class _FakeMCP:
    def __init__(self, handler):
        self._mcp_server = _FakeServer(handler)
        self._tool_manager = _FakeToolManager()


class ErrorCodeLogging(unittest.TestCase):
    def test_safe_error_code_allowlist(self):
        self.assertEqual(main.safe_error_code("invalid_input"), "invalid_input")
        self.assertEqual(main.safe_error_code("limit_exceeded"), "limit_exceeded")
        self.assertIsNone(main.safe_error_code("secret user text"))
        self.assertIsNone(main.safe_error_code("INVALID"))
        self.assertIsNone(main.safe_error_code("a" * 65))
        self.assertIsNone(main.safe_error_code(None))

    def test_extract_error_code_sources(self):
        structured = CallToolResult(
            isError=True,
            content=[TextContent(type="text", text="secret")],
            structuredContent={"error": {"code": "limit_exceeded", "message": "secret text"}},
        )
        self.assertEqual(main.extract_error_code(structured), "limit_exceeded")

        tool_error_json = CallToolResult(
            isError=True,
            content=[TextContent(type="text", text='Error executing tool embed: {"code":"invalid_input","message":"secret text"}')],
        )
        self.assertEqual(main.extract_error_code(tool_error_json), "invalid_input")

        unexpected = CallToolResult(
            isError=True,
            content=[TextContent(type="text", text="Error executing tool embed: Unexpected argument. Put text, task and title inside the input object.")],
        )
        self.assertEqual(main.extract_error_code(unexpected), "unexpected_argument")

        validation = CallToolResult(
            isError=True,
            content=[TextContent(type="text", text="1 validation error for embedArguments\ntext\n  secret payload")],
        )
        self.assertEqual(main.extract_error_code(validation), "validation_error")

        unknown = CallToolResult(
            isError=True,
            content=[TextContent(type="text", text="some arbitrary secret text")],
        )
        self.assertEqual(main.extract_error_code(unknown), "tool_error")


class ToolCallLogger(unittest.IsolatedAsyncioTestCase):
    async def _run(self, tool_name, result):
        async def handler(_request):
            return ServerResult(result)

        mcp = _FakeMCP(handler)
        main.log_tool_calls(mcp)
        logged = []
        with patch.object(main.logger, "info", side_effect=lambda fmt, payload: logged.append(json.loads(payload))):
            await mcp._mcp_server.request_handlers[CallToolRequest](
                CallToolRequest(params=CallToolRequestParams(name=tool_name, arguments={"model": "embeddinggemma2"}))
            )
        self.assertEqual(len(logged), 1)
        return logged[0]

    async def test_ok_omits_error_fields(self):
        event = await self._run("embed", CallToolResult(isError=False, content=[], structuredContent={"ok": True}))
        self.assertEqual(event["outcome"], "ok")
        self.assertNotIn("error_code", event)
        self.assertNotIn("item_error_codes", event)

    async def test_tool_error_logs_code_without_text(self):
        res = CallToolResult(
            isError=True,
            content=[TextContent(type="text", text='Error executing tool embed: {"code":"context_exceeded","message":"TOP_SECRET_TEXT"}')],
        )
        event = await self._run("embed", res)
        self.assertEqual(event["outcome"], "tool_error")
        self.assertEqual(event["error_code"], "context_exceeded")
        self.assertNotIn("TOP_SECRET_TEXT", json.dumps(event))

    async def test_item_errors_log_code_counts(self):
        res = CallToolResult(
            isError=False,
            content=[],
            structuredContent={
                "items": [
                    {"vector": [0.1]},
                    {"error": {"code": "invalid_input", "message": "TOP_SECRET_1"}},
                    {"error": {"code": "invalid_input", "message": "TOP_SECRET_2"}},
                    {"error": {"code": "Bad Secret Code"}},
                ]
            },
        )
        event = await self._run("embed_batch", res)
        self.assertEqual(event["outcome"], "item_errors")
        self.assertEqual(event["items"], 4)
        self.assertEqual(event["item_errors"], 3)
        self.assertEqual(event["item_error_codes"], {"invalid_input": 2, "unknown": 1})
        self.assertNotIn("TOP_SECRET", json.dumps(event))


if __name__ == "__main__":
    unittest.main()
