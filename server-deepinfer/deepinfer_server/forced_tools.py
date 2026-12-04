"""A tool call forced in thinking mode: the model thinks first, then must call a tool, as on DeepSeek's API.

The recipe refuses a named or required `tool_choice` in thinking mode. DeepSeek's API takes it: its prompt is the
thinking-mode prompt with `tool_choice` auto, holding only the named tool when one is named, and the answer is a tool
call (12-04 vendor comparison: 299 prompt tokens for a named choice among two tools, 348 for required). This module
rewrites such a body into that auto request and writes the grammar that, once the thinking block ends, admits only the
model's DSML tool-call block over the allowed tools.
"""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class ForcedTool:
    """One tool a forced call may use.

    Attributes:
        name: the function name the model writes in the call
        list_parameters: the parameter names its schema declares, empty when it declares none
    """

    name: str
    list_parameters: list[str]


@dataclass(frozen=True)
class ForcedToolChoice:
    """A body whose forced `tool_choice` was turned into auto, and the calls the grammar allows.

    Attributes:
        body: the rewritten request body
        list_tools: the tools a call may use
        is_parallel: whether the block may hold more than one call
    """

    body: bytes
    list_tools: list[ForcedTool]
    is_parallel: bool

    DSML = "｜DSML｜"

    @classmethod
    def from_body(cls, protocol_name: str, body: bytes) -> "ForcedToolChoice | None":
        """The auto request and allowed tools of a body with a named or required `tool_choice`, or None.

        Args:
            protocol_name: "chat_completions", "responses" or "messages"
            body: the request body the recipe refused
        """
        try:
            map_body = json.loads(body)
        except ValueError:
            return None
        if not isinstance(map_body, dict) or not isinstance(map_body.get("tools"), list):
            return None
        tool_choice = map_body.get("tool_choice")
        if protocol_name == "chat_completions":
            result = cls._rewrite_chat(map_body, tool_choice)
        elif protocol_name == "responses":
            result = cls._rewrite_responses(map_body, tool_choice)
        elif protocol_name == "messages":
            result = cls._rewrite_messages(map_body, tool_choice)
        else:
            result = None
        if result is None:
            return None
        list_tools, is_parallel = result
        if not list_tools:
            return None
        return cls(json.dumps(map_body, ensure_ascii=False).encode(), list_tools, is_parallel)

    @classmethod
    def _rewrite_chat(cls, map_body: dict, tool_choice) -> tuple[list[ForcedTool], bool] | None:
        list_defined = [
            (tool.get("function") or {}) for tool in map_body["tools"]
            if isinstance(tool, dict) and tool.get("type") == "function"
        ]
        if tool_choice == "required":
            name = None
        elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            name = (tool_choice.get("function") or {}).get("name")
            map_body["tools"] = [
                tool for tool in map_body["tools"]
                if isinstance(tool, dict) and tool.get("type") == "function"
                and (tool.get("function") or {}).get("name") == name
            ]
        else:
            return None
        map_body["tool_choice"] = "auto"
        list_tools = cls._tools(list_defined, "parameters", name)
        return list_tools, map_body.get("parallel_tool_calls") is not False

    @classmethod
    def _rewrite_responses(cls, map_body: dict, tool_choice) -> tuple[list[ForcedTool], bool] | None:
        list_defined = [tool for tool in map_body["tools"] if isinstance(tool, dict) and tool.get("type") == "function"]
        if tool_choice == "required":
            # a call may only name the function tools, so another kind of tool keeps the recipe's refusal
            if len(list_defined) != len(map_body["tools"]):
                return None
            name = None
        elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            name = tool_choice.get("name")
            map_body["tools"] = [tool for tool in list_defined if tool.get("name") == name]
        else:
            return None
        map_body["tool_choice"] = "auto"
        list_tools = cls._tools(list_defined, "parameters", name)
        return list_tools, map_body.get("parallel_tool_calls") is not False

    @classmethod
    def _rewrite_messages(cls, map_body: dict, tool_choice) -> tuple[list[ForcedTool], bool] | None:
        if not isinstance(tool_choice, dict):
            return None
        # the recipe reads `any` as auto in every mode, so only a named tool is refused in thinking mode
        if tool_choice.get("type") != "tool":
            return None
        list_defined = [
            tool for tool in map_body["tools"] if isinstance(tool, dict) and tool.get("type") in (None, "custom")
        ]
        name = tool_choice.get("name")
        map_body["tools"] = [tool for tool in list_defined if tool.get("name") == name]
        is_parallel = not tool_choice.get("disable_parallel_tool_use", False)
        map_body["tool_choice"] = {"type": "auto", **({} if is_parallel else {"disable_parallel_tool_use": True})}
        list_tools = cls._tools(list_defined, "input_schema", name)
        return list_tools, is_parallel

    @staticmethod
    def _tools(list_defined: list[dict], schema_key: str, name: str | None) -> list[ForcedTool]:
        list_tools = []
        for tool in list_defined:
            if not isinstance(tool.get("name"), str) or (name is not None and tool["name"] != name):
                continue
            schema = tool.get(schema_key)
            map_properties = schema.get("properties") if isinstance(schema, dict) else None
            list_parameters = list(map_properties) if isinstance(map_properties, dict) else []
            list_tools.append(ForcedTool(tool["name"], list_parameters))
        return list_tools

    def grammar(self) -> str:
        """The EBNF (xgrammar) of the answer after the thinking block: one DSML tool-call block, nothing else.

        It is the block the V4.1 encoding renders for an assistant's tool calls, so the recipe's parser reads it
        back as tool calls. A parameter whose schema names none takes any name; a value is any text without "</".
        """
        dsml = self.DSML
        list_rules = [
            f'root ::= {self._literal(f"\n\n<{dsml} calls>\n")} invokes {self._literal(f"\n</{dsml} calls>")}',
            "invokes ::= invoke" + (' ("\\n" invoke)*' if self.is_parallel else ""),
            "invoke ::= " + " | ".join(f"invoke_{index}" for index in range(len(self.list_tools))),
            'value ::= ([^<] | "<" [^/])*',
            'any_name ::= [^"]+',
            f'parameter_tail ::= "\\" string=\\"" ("true" | "false") "\\">" value {self._literal(f"</{dsml} parameter>")}',
        ]
        for index, tool in enumerate(self.list_tools):
            opening = self._literal(f'<{dsml} invoke name="{tool.name}">\n')
            closing = self._literal(f"\n</{dsml} invoke>")
            list_rules.append(f"invoke_{index} ::= {opening} (parameter_{index} (\"\\n\" parameter_{index})*)? {closing}")
            names = " | ".join(self._literal(name) for name in tool.list_parameters) or "any_name"
            list_rules.append(
                f"parameter_{index} ::= {self._literal(f'<{dsml} parameter name=\"')} ({names}) parameter_tail"
            )
        return "\n".join(list_rules) + "\n"

    @staticmethod
    def _literal(text: str) -> str:
        """`text` as an EBNF string literal."""
        return json.dumps(text, ensure_ascii=False)
