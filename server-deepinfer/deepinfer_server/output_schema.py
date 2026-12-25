"""The JSON Schemas a request's answer is held to: what of them the engine can enforce, and the grammar of strict tools.

DeepInfer compiles a request's constraint with xgrammar and ends the request at once, with an empty answer, when it
does not compile. xgrammar refuses schemas DeepSeek's API takes: regular expressions with `\\b`, `\\p{L}` or a
backreference, an empty `enum`, a `$ref` to nothing. DeepSeek's API answers those, enforcing what it can (12-12 vendor
comparison), so a schema is tried here first and the engine gets only what compiles.

xgrammar is imported on first use, never with this module: the engine's rank processes import the service's modules
before they set up their environment, and xgrammar brings torch with it. `preload` imports it when the service starts.
"""

import json
import logging
import re
from collections.abc import Callable
from functools import lru_cache
from urllib.parse import unquote


class OutputSchema:
    """The enforceable part of a request's JSON Schema."""

    LOGGER_NAME = "deepinfer_server"
    ANY_JSON = "{}"
    # schemas up to this many characters are kept with their result: a conversation sends the same one every turn
    MAX_CACHED_CHARS = 262144
    MAX_CACHED = 128

    # the keywords whose value is a schema, a list of schemas, and a map from names to schemas
    SET_SCHEMA_KEYWORDS = frozenset({
        "additionalProperties", "contains", "else", "if", "items", "not", "propertyNames", "then",
        "unevaluatedItems", "unevaluatedProperties",
    })
    SET_LIST_KEYWORDS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
    SET_MAP_KEYWORDS = frozenset({"$defs", "definitions", "dependentSchemas", "patternProperties", "properties"})

    @staticmethod
    def preload() -> None:
        """Import xgrammar now, so the first request with a schema does not wait for it."""
        import xgrammar  # noqa: F401, PLC0415

    @classmethod
    def enforceable(cls, schema: str) -> str:
        """The schema of a JSON answer as the engine can enforce it.

        Args:
            schema: the schema as JSON text

        Returns:
            the schema as written when it compiles; else without the patterns that do not; else any JSON
        """
        if len(schema) > cls.MAX_CACHED_CHARS:
            return cls._enforceable(schema)
        return cls._enforceable_cached(schema)

    @classmethod
    @lru_cache(maxsize=MAX_CACHED)
    def _enforceable_cached(cls, schema: str) -> str:
        return cls._enforceable(schema)

    @classmethod
    def _enforceable(cls, schema: str) -> str:
        if cls._compiles_as_json(schema):
            return schema
        usable = cls.reduce(json.loads(schema), lambda reduced: cls._compiles_as_json(json.dumps(reduced)))
        return cls.ANY_JSON if usable is True else json.dumps(usable)

    @classmethod
    def reduce(cls, schema: dict | bool, compiles: Callable[[dict | bool], bool]) -> dict | bool:
        """What is left to enforce of a schema that does not compile.

        Args:
            schema: the schema
            compiles: whether the engine can compile a schema

        Returns:
            the schema without the `pattern`s that do not compile when that is enough, else True, which any value meets
        """
        reduced = cls._without_bad_patterns(schema)
        is_reduced_enough = compiles(reduced)
        logging.getLogger(cls.LOGGER_NAME).warning(
            "a request's JSON Schema does not compile; enforcing %s",
            "it without the patterns that do not" if is_reduced_enough else "none of it",
        )
        return reduced if is_reduced_enough else True

    @classmethod
    def _without_bad_patterns(cls, schema):
        """A copy of `schema` without the `pattern`s xgrammar cannot compile, in every schema it holds."""
        if not isinstance(schema, dict):
            return schema
        map_result = {}
        for keyword, value in schema.items():
            if keyword == "pattern" and isinstance(value, str) and not cls._compiles_as_regex(value):
                continue
            if keyword in cls.SET_SCHEMA_KEYWORDS:
                value = cls._without_bad_patterns(value)
            elif keyword in cls.SET_LIST_KEYWORDS and isinstance(value, list):
                value = [cls._without_bad_patterns(item) for item in value]
            elif keyword in cls.SET_MAP_KEYWORDS and isinstance(value, dict):
                value = {name: cls._without_bad_patterns(item) for name, item in value.items()}
            map_result[keyword] = value
        return map_result

    @staticmethod
    def _compiles_as_json(schema: str) -> bool:
        import xgrammar  # noqa: PLC0415

        try:
            # as DeepInfer compiles it; xgrammar raises RuntimeError and its own subclasses of it
            xgrammar.Grammar.from_json_schema(schema, strict_mode=True)
        except RuntimeError:
            return False
        return True

    @staticmethod
    def _compiles_as_regex(pattern: str) -> bool:
        import xgrammar  # noqa: PLC0415

        try:
            xgrammar.Grammar.from_regex(pattern)
        except RuntimeError:
            return False
        return True


class StrictTools:
    """The calls that tools with `strict: true` allow, as a grammar.

    The answer may be text, then at most one DSML tool-call block, as the model writes it without a grammar. Inside the
    block each call names one of the tools and its parameters meet that tool's schema, in the schema's order, except for
    some rules of text (`_loosen_texts`): patterns, and the length limits and some formats of a parameter's own text.
    DeepSeek's `/beta` address enforces strict tools too, but no pattern or length limit; its normal address enforces
    nothing.
    """

    DSML = "｜DSML｜"
    CALLS_BEGIN = f"<{DSML} calls>\n"
    CALLS_END = f"</{DSML} calls>"
    # where the grammar starts: in text, before the block of a forced call, or inside the block the prompt opened
    START_TEXT = "text"
    START_CALLS = "calls"
    START_INSIDE_CALLS = "inside_calls"
    # longer tool lists are not enforced: the engine took 1.6 s to compile the grammar of 164 KB of tools and 7.5 s for
    # 453 KB, and ends a request whose grammar takes it 20 s
    MAX_CHARS = 262144
    # a text limited to more characters than this is counted in the log
    LONG_TEXT = 128
    SET_LENGTH_KEYWORDS = frozenset({"maxLength", "minLength"})
    # the formats a parameter's own text is held to: xgrammar is fast with them, and their text cannot run past its end
    # tag. It reads a format it does not know as any text
    SET_TEXT_FORMATS = frozenset({
        "date", "date-time", "duration", "email", "hostname", "ipv4", "ipv6", "time", "uri", "uri-reference", "uuid",
    })
    # the keywords of a tool's parameters that describe a value or a name standing directly in the call
    SET_DIRECT_KEYWORDS = frozenset({
        "additionalProperties", "items", "patternProperties", "prefixItems", "properties", "propertyNames",
        "unevaluatedItems", "unevaluatedProperties",
    })
    # where a schema stands: it is the parameters together, a value or name in the call, or inside such a value
    PLACE_PARAMETERS, PLACE_TEXT, PLACE_INSIDE = "parameters", "text", "inside"

    @classmethod
    def grammar(cls, tools: str, start: str, is_parallel: bool) -> str | None:
        """The EBNF (xgrammar) of the answer, or None when the tools are too long or it cannot be built.

        Args:
            tools: the request's tools as JSON text, a list of Chat Completions function tools, all strict
            start: where the grammar starts, one of the START_ names
            is_parallel: whether the block may hold more than one call
        """
        if len(tools) > cls.MAX_CHARS:
            logging.getLogger(OutputSchema.LOGGER_NAME).warning("strict tools of %d characters are not enforced", len(tools))
            return None
        return cls._grammar(tools, start, is_parallel)

    @classmethod
    @lru_cache(maxsize=OutputSchema.MAX_CACHED)
    def _grammar(cls, tools: str, start: str, is_parallel: bool) -> str | None:
        import xgrammar  # noqa: PLC0415

        list_tags = []
        num_long, num_patterns = 0, 0
        for tool in json.loads(tools):
            function = tool["function"]
            schema = function["parameters"]
            num_long_here, num_patterns_here = cls._loosen_texts(schema)
            num_long += num_long_here
            num_patterns += num_patterns_here
            if not cls._compiles_as_parameters(schema):
                schema = OutputSchema.reduce(schema, cls._compiles_as_parameters)
            list_tags.append({
                "type": "tag",
                "begin": f'<{cls.DSML} invoke name="{function["name"]}">\n',
                "content": cls._parameters(schema),
                "end": f"</{cls.DSML} invoke>\n",
            })
        if num_long or num_patterns:
            logging.getLogger(OutputSchema.LOGGER_NAME).warning(
                "strict tools with %d texts limited to over %d characters and %d patterns, which are not enforced",
                num_long,
                cls.LONG_TEXT,
                num_patterns,
            )
        calls = {
            "type": "tags_with_separator",
            "tags": list_tags,
            "separator": "",
            "at_least_one": True,
            "stop_after_first": not is_parallel,
        }
        end = {"type": "const_string", "value": cls.CALLS_END}
        if start == cls.START_INSIDE_CALLS:
            answer = {"type": "sequence", "elements": [calls, end]}
        elif start == cls.START_CALLS:
            begin = {"type": "const_string", "value": f"\n\n{cls.CALLS_BEGIN}"}
            answer = {"type": "sequence", "elements": [begin, calls, end]}
        else:
            answer = {
                "type": "triggered_tags",
                "triggers": [cls.CALLS_BEGIN.rstrip("\n")],
                "tags": [{"type": "tag", "begin": cls.CALLS_BEGIN, "content": calls, "end": cls.CALLS_END}],
                "stop_after_first": True,
            }
        try:
            grammar = str(xgrammar.Grammar.from_structural_tag({"type": "structural_tag", "format": answer}))
            # the engine takes the grammar as text, so the text is what must compile
            xgrammar.Grammar.from_ebnf(grammar)
        except (RuntimeError, UnicodeDecodeError):
            # UnicodeDecodeError: on macOS xgrammar can cut a definition's name that is not ASCII inside a letter; on
            # Linux it leaves such letters out, and the schema is enforced
            # the error can quote the request, so it stays out of the log
            logging.getLogger(OutputSchema.LOGGER_NAME).error("a request's strict tools are not enforced: no grammar compiles")
            return None
        return grammar

    @classmethod
    def _loosen_texts(cls, schema: dict | bool) -> tuple[int, int]:
        """Take the rules of text that xgrammar enforces slowly or loosely off a tool's schema, in place.

        No `pattern` is enforced: what one costs xgrammar 0.2.9 does not show in it.

        A parameter's own value and its name stand in the call as plain text, which ends at a tag. There xgrammar is
        slow with a length limit as well (mlc-ai/xgrammar#1094), and lets a text with a limit, or with some formats, run
        past that tag, over the parameters after it: a wrong value passes when a right one follows. Such a text loses
        its limits, and its format unless it is one of SET_TEXT_FORMATS; what follows it is then held to the schema.
        Where `schema` is no object, itself and its items are plain text as well.

        Text further inside is JSON, whose length limits and formats stay, except in a definition that a parameter's own
        text refers to as well. The names under `patternProperties` stay as they are.

        Args:
            schema: the tool's parameters; changed in place

        Returns:
            how many texts had a length limit above LONG_TEXT, and how many patterns were taken off
        """
        num_long, num_patterns = 0, 0
        list_pending = [(schema, cls.PLACE_PARAMETERS)]
        set_seen = set()
        while list_pending:
            node, place = list_pending.pop()
            if not isinstance(node, dict) or (id(node), place) in set_seen:
                continue
            set_seen.add((id(node), place))
            if place != cls.PLACE_INSIDE:
                list_limits = [node.pop(keyword) for keyword in cls.SET_LENGTH_KEYWORDS & node.keys()]
                num_long += any(isinstance(limit, (int, float)) and limit > cls.LONG_TEXT for limit in list_limits)
                if "format" in node and str(node["format"]) not in cls.SET_TEXT_FORMATS:
                    del node["format"]
            num_patterns += node.pop("pattern", None) is not None
            for keyword, value in node.items():
                if keyword in ("allOf", "anyOf", "oneOf"):
                    inner_place = place
                elif place == cls.PLACE_PARAMETERS and keyword in cls.SET_DIRECT_KEYWORDS:
                    inner_place = cls.PLACE_TEXT
                else:
                    inner_place = cls.PLACE_INSIDE
                if keyword in OutputSchema.SET_LIST_KEYWORDS and isinstance(value, list):
                    list_pending += [(member, inner_place) for member in value]
                elif keyword in OutputSchema.SET_MAP_KEYWORDS and isinstance(value, dict):
                    # a definition counts where something refers to it
                    if keyword not in ("$defs", "definitions"):
                        list_pending += [(member, inner_place) for member in value.values()]
                elif keyword in OutputSchema.SET_SCHEMA_KEYWORDS:
                    list_pending.append((value, inner_place))
            list_pending.append((cls._referenced(schema, node.get("$ref")), place))
        return num_long, num_patterns

    @staticmethod
    def _referenced(schema: dict | bool, reference) -> dict | bool | None:
        """The part of `schema` that a `$ref` inside it names (`#` and a JSON pointer), or None."""
        if not isinstance(reference, str) or not (reference == "#" or reference.startswith("#/")):
            return None
        node = schema
        for step in unquote(reference[1:]).split("/")[1:]:
            step = step.replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict) and step in node:
                node = node[step]
            elif isinstance(node, list) and re.fullmatch(r"[0-9]{1,9}", step) and int(step) < len(node):
                node = node[int(step)]
            else:
                return None
        return node

    @classmethod
    def _parameters(cls, schema: dict | bool) -> dict:
        """The format of a call's parameters: DSML parameter tags whose names and values meet `schema`."""
        return {"type": "json_schema", "json_schema": schema, "style": "deepseek_v4_1_xml"}

    @classmethod
    def _compiles_as_parameters(cls, schema: dict | bool) -> bool:
        import xgrammar  # noqa: PLC0415

        try:
            xgrammar.Grammar.from_structural_tag({"type": "structural_tag", "format": cls._parameters(schema)})
        except RuntimeError:
            return False
        return True
