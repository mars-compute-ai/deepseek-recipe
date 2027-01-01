"""A tool call forced in thinking mode: the model thinks first, then must call a tool, as on DeepSeek's API.

The recipe refuses a named or required `tool_choice` in thinking mode. DeepSeek's API takes it: its prompt is the
thinking-mode prompt with `tool_choice` auto, holding only the named tool when one is named, and the answer is a tool
call (12-04 vendor comparison: 299 prompt tokens for a named choice among two tools, 348 for required). This module
rewrites such a body into that auto request and writes the grammar that, once the thinking block ends, admits only the
model's DSML tool-call block over the allowed tools.
"""

import json
from dataclasses import dataclass

# a JSON string's letters (no "<"; after "<" no "/"; after "</" no "｜") and an escape, as the string rules write them
_PLAIN = '[^"\\\\\\x00-\\x1f<]'
_PLAIN_NO_SLASH = '[^"\\\\\\x00-\\x1f</]'
_PLAIN_NO_BAR = '[^"\\\\\\x00-\\x1f<｜]'
_ESCAPE = '("\\\\" (["\\\\/bfnrt] | "u" hex hex hex hex))'


@dataclass(frozen=True)
class ForcedParameter:
    """One parameter a tool's schema declares.

    Attributes:
        name: its name
        value_rule: the grammar rule of its value and `string` attribute, from its schema's type
        is_required: whether the schema's `required` names it
    """

    name: str
    value_rule: str
    is_required: bool


@dataclass(frozen=True)
class ForcedTool:
    """One tool a forced call may use.

    Attributes:
        name: the function name the model writes in the call
        list_parameters: the parameters its schema declares, in the schema's order
        allows_any_parameter: whether it takes parameters of any name: its schema declares none and does not set
            `additionalProperties` to false
    """

    name: str
    list_parameters: list[ForcedParameter]
    allows_any_parameter: bool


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
        # ASCII escapes: a lone surrogate the body could hold stays an escape, as it came
        return cls(json.dumps(map_body).encode(), list_tools, is_parallel)

    @classmethod
    def from_messages_any(cls, body: bytes) -> "ForcedToolChoice | None":
        """A Messages body with `tool_choice` any, as a call forced over all its client tools, or None.

        DeepSeek's documents say `any` "forces a tool call in non-thinking mode"; the recipe reads it as auto in every
        mode, so the model may answer text. The caller uses this outside thinking mode only, where the answer starts
        after the prompt's `</think>`, so the grammar holds from the first token. The body is not rewritten: the
        recipe's auto prompt is the prompt. A body with a tool other than a client tool is left to the recipe. The
        block may hold several calls: DeepSeek's guide says `disable_parallel_tool_use` is ignored for `any`.

        Args:
            body: the request body
        """
        try:
            map_body = json.loads(body)
        except ValueError:
            return None
        if not isinstance(map_body, dict) or not isinstance(map_body.get("tools"), list):
            return None
        tool_choice = map_body.get("tool_choice")
        if not isinstance(tool_choice, dict) or tool_choice.get("type") != "any":
            return None
        list_defined = [
            tool for tool in map_body["tools"] if isinstance(tool, dict) and tool.get("type") in (None, "custom")
        ]
        if len(list_defined) != len(map_body["tools"]):
            return None
        list_tools = cls._tools(list_defined, "input_schema", None)
        if not list_tools:
            return None
        return cls(body, list_tools, True)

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
        # the recipe reads `any` as auto in every mode, so only a named tool is refused in thinking mode (`any`
        # outside thinking mode is forced by `from_messages_any`)
        if tool_choice.get("type") != "tool":
            return None
        list_defined = [
            tool for tool in map_body["tools"] if isinstance(tool, dict) and tool.get("type") in (None, "custom")
        ]
        name = tool_choice.get("name")
        map_body["tools"] = [tool for tool in list_defined if tool.get("name") == name]
        # DeepSeek's guide: `disable_parallel_tool_use` is ignored for `auto`, `any` and `tool`, as the recipe does
        map_body["tool_choice"] = {"type": "auto"}
        list_tools = cls._tools(list_defined, "input_schema", name)
        return list_tools, True

    # the value rule of each JSON Schema type: a string is text (string="true"), anything else JSON (string="false")
    MAP_TYPE_RULES = {
        "string": "text_value",
        "integer": "integer_value",
        "number": "number_value",
        "boolean": "boolean_value",
        "null": "null_value",
        "array": "array_value",
        "object": "object_value",
    }

    @classmethod
    def _tools(cls, list_defined: list[dict], schema_key: str, name: str | None) -> list[ForcedTool]:
        list_tools = []
        for tool in list_defined:
            if not isinstance(tool.get("name"), str) or (name is not None and tool["name"] != name):
                continue
            schema = tool.get(schema_key)
            schema = schema if isinstance(schema, dict) else {}
            map_properties = schema.get("properties")
            map_properties = map_properties if isinstance(map_properties, dict) else {}
            list_required = schema.get("required")
            set_required = set(list_required) if isinstance(list_required, list) else set()
            list_parameters = [
                ForcedParameter(name_parameter, cls._value_rule(map_schema), name_parameter in set_required)
                for name_parameter, map_schema in map_properties.items()
            ]
            # a name `required` lists but `properties` does not declare is still written, with any value
            list_parameters += [
                ForcedParameter(name_parameter, "any_value", True)
                for name_parameter in (list_required if isinstance(list_required, list) else [])
                if isinstance(name_parameter, str) and name_parameter not in map_properties
            ]
            allows_any = not list_parameters and schema.get("additionalProperties") is not False
            list_tools.append(ForcedTool(tool["name"], list_parameters, allows_any))
        return list_tools

    @classmethod
    def _value_rule(cls, map_schema) -> str:
        """The value rule of a parameter's schema; any value when its type is absent, a list or unknown."""
        type_name = map_schema.get("type") if isinstance(map_schema, dict) else None
        return cls.MAP_TYPE_RULES.get(type_name, "any_value") if isinstance(type_name, str) else "any_value"

    # values as the V4.1 encoding renders them: a string as is, anything else as JSON with spaced separators
    LIST_VALUE_RULES = [
        'text_value ::= "true\\">" text',
        'integer_value ::= "false\\">" ws "-"? int ws',
        'number_value ::= "false\\">" ws number ws',
        'boolean_value ::= "false\\">" ws ("true" | "false") ws',
        'null_value ::= "false\\">" ws "null" ws',
        'array_value ::= "false\\">" ws array ws',
        'object_value ::= "false\\">" ws object ws',
        'any_value ::= text_value | "false\\">" ws json ws',
        # a text value may hold anything but "</｜", the start of the closing tag the parser cuts at: after "<",
        # then after "</", the next character decides, so a "<" right before the closing tag cannot hide it
        'text ::= "" | [^<] text | "<" text_after_lt',
        'text_after_lt ::= "" | "<" text_after_lt | "/" text_after_slash | [^</] text',
        'text_after_slash ::= "" | "<" text_after_lt | [^<｜] text',
        "json ::= object | array | string | number | \"true\" | \"false\" | \"null\"",
        'object ::= "{" ws (string ws ":" ws json ws ("," ws string ws ":" ws json ws)*)? "}"',
        'array ::= "[" ws (json ws ("," ws json ws)*)? "]"',
        # a JSON string, which like a text value may not hold the closing tag: after "<", then "</", "｜" may not follow.
        # Each rule ends at the closing quote and writes its letters and escapes in place: with an empty end and the
        # letters in rules of their own (the same strings), xgrammar took ~50 ms a mask inside a string, not ~0.03 ms
        'string ::= "\\"" string_char',
        f'string_char ::= "\\"" | {_PLAIN} string_char | {_ESCAPE} string_char | "<" string_after_lt',
        (
            f'string_after_lt ::= "\\"" | "<" string_after_lt | "/" string_after_slash | {_PLAIN_NO_SLASH} string_char'
            f" | {_ESCAPE} string_char"
        ),
        f'string_after_slash ::= "\\"" | "<" string_after_lt | {_PLAIN_NO_BAR} string_char | {_ESCAPE} string_char',
        "hex ::= [0-9a-fA-F]",
        'int ::= "0" | [1-9] [0-9]*',
        'number ::= "-"? int ("." [0-9]+)? ([eE] [+-]? [0-9]+)?',
        "ws ::= [ \\t\\n\\r]*",
    ]

    def grammar(self) -> str:
        """The EBNF (xgrammar) of the answer after the thinking block: one DSML tool-call block, nothing else.

        It is the block the V4.1 encoding renders for an assistant's tool calls, so the recipe's parser reads it back
        as tool calls. A tool's declared parameters come in the schema's order, each at most once, the required ones
        always; a string parameter's value is text and any other type's is JSON of that type. A tool whose schema
        declares no parameters takes any names and values, unless `additionalProperties` is false.
        """
        dsml = self.DSML
        list_rules = [
            f'root ::= {self._literal(f"\n\n<{dsml} calls>\n")} invokes {self._literal(f"\n</{dsml} calls>")}',
            "invokes ::= invoke" + (' ("\\n" invoke)*' if self.is_parallel else ""),
            "invoke ::= " + " | ".join(f"invoke_{index}" for index in range(len(self.list_tools))),
            f"parameter_open ::= {self._literal(f'<{dsml} parameter name=\"')}",
            f'parameter_close ::= {self._literal(f"</{dsml} parameter>")}',
            'any_parameter ::= parameter_open [^"]+ "\\" string=\\"" any_value parameter_close',
            *self.LIST_VALUE_RULES,
        ]
        for index, tool in enumerate(self.list_tools):
            opening = self._literal(f'<{dsml} invoke name="{tool.name}">\n')
            closing = self._literal(f"</{dsml} invoke>")
            if tool.allows_any_parameter:
                parameters = '("\\n" | (any_parameter "\\n")+)'
            else:
                list_items = []
                for parameter in tool.list_parameters:
                    item = (
                        f"parameter_open {self._literal(parameter.name + '\" string=\"')} "
                        f'{parameter.value_rule} parameter_close "\\n"'
                    )
                    list_items.append(f"({item})" if parameter.is_required else f"({item})?")
                # with no parameter written, the encoding renders an empty line
                if any(p.is_required for p in tool.list_parameters):
                    parameters = " ".join(list_items)
                elif list_items:
                    # at least one parameter, or none written as the encoding renders it: an empty line
                    list_alternatives = [
                        " ".join([list_items[index].removesuffix("?"), *list_items[index + 1 :]])
                        for index in range(len(list_items))
                    ]
                    parameters = '("\\n" | ' + " | ".join(f"({item})" for item in list_alternatives) + ")"
                else:
                    parameters = '"\\n"'

            list_rules.append(f"invoke_{index} ::= {opening} {parameters} {closing}")
        return "\n".join(list_rules) + "\n"

    @staticmethod
    def _literal(text: str) -> str:
        """`text` as an EBNF string literal."""
        return json.dumps(text, ensure_ascii=False)
