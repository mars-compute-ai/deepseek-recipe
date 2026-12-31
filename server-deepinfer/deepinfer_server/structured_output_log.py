"""What a request's answer is held to, for the access log: a kind, a fingerprint, and once each shape.

The engine's mask work for a constrained request costs from microseconds to hundreds of milliseconds a step,
depending on its grammar. The engine names the request that is slow (`[SO] slow mask: request ...`); its access
line here gives the kind (`so`) and a fingerprint (`so_fingerprint`, the SHA-256 of what the engine compiles, cut to
16 hex digits), and the first time a front process sees a fingerprint it logs the shape: sizes and counts of
keywords. Nothing of the caller's schema itself (names, values, text) is logged.

The kinds follow the backend's `so_args`: `tool_grammar` (a forced or strict tool call's EBNF), `json_schema`,
`json_object` (JSON without a schema) and `regex`.
"""

import hashlib
import json
import logging
import re
from collections import OrderedDict
from typing import TYPE_CHECKING

from deepinfer_server.output_schema import OutputSchema

if TYPE_CHECKING:
    from deepinfer_server.backend import GenerationRequest


class StructuredOutputLog:
    """Adds the structured output's fields to access lines and logs each new shape once."""

    LOGGER_NAME = "deepinfer_server"
    FINGERPRINT_DIGITS = 16
    MAX_SEEN = 4096
    LONG_TEXT = 128
    # formats JSON Schema names; any other value is counted as `other`, so a caller's text never reaches the log
    SET_KNOWN_FORMATS = frozenset({
        "date", "date-time", "duration", "email", "hostname", "idn-email", "idn-hostname", "ipv4", "ipv6", "iri",
        "iri-reference", "json-pointer", "regex", "relative-json-pointer", "time", "uri", "uri-reference",
        "uri-template", "uuid",
    })
    REPETITION = re.compile(r"\{(\d+)(?:,(\d*))?\}")

    def __init__(self) -> None:
        self._seen: OrderedDict[str, None] = OrderedDict()

    def add(self, map_log: dict, request: "GenerationRequest") -> None:
        """Put `so` and `so_fingerprint` into an access line, and log the shape of a fingerprint not seen before."""
        found = self.kind_and_text(request)
        if found is None:
            return
        kind, text = found
        fingerprint = hashlib.sha256(text.encode()).hexdigest()[: self.FINGERPRINT_DIGITS]
        map_log["so"] = kind
        map_log["so_fingerprint"] = fingerprint
        if fingerprint in self._seen:
            self._seen.move_to_end(fingerprint)
            return
        self._seen[fingerprint] = None
        if len(self._seen) > self.MAX_SEEN:
            self._seen.popitem(last=False)
        constraint = request.resolve_output_constraint()
        original = constraint.schema if constraint is not None and kind == "json_schema" else None
        logging.getLogger(self.LOGGER_NAME).warning(
            "structured output %s: %s, %s", fingerprint, kind, json.dumps(self.shape(kind, text, original))
        )

    @staticmethod
    def kind_and_text(request: "GenerationRequest") -> tuple[str, str] | None:
        """The kind and the text the engine compiles, as `DeepInferBackend` builds `so_args`; None when unconstrained."""
        if request.tool_call_grammar is not None:
            return "tool_grammar", request.tool_call_grammar
        constraint = request.resolve_output_constraint()
        if constraint is None:
            return None
        if constraint.kind == "json":
            text = request.enforced_schema or constraint.schema
            return ("json_schema", text) if text else ("json_object", OutputSchema.ANY_JSON)
        if constraint.kind == "regex":
            return "regex", constraint.schema or ""
        return None

    @classmethod
    def shape(cls, kind: str, text: str, original: str | None = None) -> dict:
        """Sizes and keyword counts of what the engine compiles; a JSON schema's patterns are counted in `original`."""
        map_shape: dict = {"chars": len(text)}
        if kind == "json_schema":
            try:
                map_shape.update(cls._schema_shape(json.loads(text)))
                if original is not None and original != text:
                    map_shape["patterns_not_enforced"] = cls._schema_shape(json.loads(original)).get("pattern", 0)
            except (ValueError, RecursionError):
                map_shape["unreadable"] = True
            return map_shape
        bounds = [int(high or low) for low, high in cls.REPETITION.findall(text)]
        map_shape["rules"] = text.count("::=")
        map_shape["repetitions"] = len(bounds)
        map_shape["repetitions_over_128"] = sum(bound > cls.LONG_TEXT for bound in bounds)
        map_shape["largest_repetition"] = max(bounds, default=0)
        return map_shape

    @classmethod
    def _schema_shape(cls, schema: object) -> dict:
        """Counts over every schema a JSON schema holds, walked as `OutputSchema` walks it (references not followed)."""
        counts: dict = {"schemas": 0, "depth": 0, "properties": 0, "enum_values": 0, "largest_enum": 0}
        formats: dict = {}
        list_pending = [(schema, 1)]
        while list_pending:
            node, depth = list_pending.pop()
            if not isinstance(node, dict):
                continue
            counts["schemas"] += 1
            counts["depth"] = max(counts["depth"], depth)
            for keyword, value in node.items():
                if keyword in OutputSchema.SET_LIST_KEYWORDS and isinstance(value, list):
                    cls._count(counts, keyword)
                    list_pending += [(item, depth + 1) for item in value]
                elif keyword in OutputSchema.SET_MAP_KEYWORDS and isinstance(value, dict):
                    cls._count(counts, keyword, len(value))
                    list_pending += [(item, depth + 1) for item in value.values()]
                elif keyword in OutputSchema.SET_SCHEMA_KEYWORDS:
                    if isinstance(value, dict):
                        cls._count(counts, keyword)
                    else:  # `false` and `true` are schemas too; nothing else of the value is named
                        cls._count(counts, f"{keyword}_{str(value).lower() if isinstance(value, bool) else 'other'}")
                    list_pending.append((value, depth + 1))
                elif keyword == "enum" and isinstance(value, list):
                    counts["enum_values"] += len(value)
                    counts["largest_enum"] = max(counts["largest_enum"], len(value))
                elif keyword == "format" and isinstance(value, str):
                    name = value if value in cls.SET_KNOWN_FORMATS else "other"
                    formats[name] = formats.get(name, 0) + 1
                elif keyword in ("minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"):
                    cls._count(counts, keyword)
                    if isinstance(value, int) and value > cls.LONG_TEXT:
                        cls._count(counts, f"{keyword}_over_128")
                elif keyword in ("pattern", "$ref", "const", "required", "type", "minimum", "maximum",
                                 "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "uniqueItems", "default"):
                    if keyword != "pattern" or not isinstance(value, dict):  # an object is a property called pattern
                        cls._count(counts, keyword)
        if formats:
            counts["formats"] = formats
        return counts

    @staticmethod
    def _count(counts: dict, key: str, num: int = 1) -> None:
        counts[key] = counts.get(key, 0) + num
