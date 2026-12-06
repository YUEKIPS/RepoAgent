"""Extract per-file facts and ranges while the declaration parser's AST is alive."""

import bisect
import re
from dataclasses import asdict, dataclass, replace

from repoagent.snapshots.languages import SPECS, parse_source

CALLS = {
    "python": {"call"},
    "java": {"method_invocation", "object_creation_expression"},
    "javascript": {"call_expression", "new_expression"},
    "typescript": {"call_expression", "new_expression"},
    "tsx": {"call_expression", "new_expression"},
    "go": {"call_expression"},
    "csharp": {"invocation_expression", "object_creation_expression"},
    "c": {"call_expression"},
    "cpp": {"call_expression"},
    "rust": {"call_expression"},
    "php": {
        "function_call_expression",
        "member_call_expression",
        "scoped_call_expression",
        "nullsafe_member_call_expression",
        "object_creation_expression",
    },
}
IMPORTS = {
    "python": {"import_statement", "import_from_statement"},
    "java": {"import_declaration"},
    "javascript": {"import_statement", "export_statement"},
    "typescript": {"import_statement", "export_statement"},
    "tsx": {"import_statement", "export_statement"},
    "go": {"import_spec"},
    "csharp": {"using_directive"},
    "c": {"preproc_include"},
    "cpp": {"preproc_include", "using_declaration"},
    "rust": {"use_declaration", "mod_item"},
    "php": {
        "namespace_use_declaration",
        "include_expression",
        "include_once_expression",
        "require_expression",
        "require_once_expression",
    },
}
TYPES = {
    "class",
    "interface",
    "struct",
    "trait",
    "record",
    "enum",
    "module",
    "namespace",
}
CALLABLES = {"function", "method", "constructor", "async_function", "async_method"}
LANGUAGE_FAMILY = {"tsx": "typescript", "c_family": "c"}
QUALIFIED = r"[^\W\d]\w*(?:(?:\.|::|\\)[^\W\d]\w*)*"
IDENTIFIER = re.compile(QUALIFIED + r"\Z")
SINGLE_NAME = re.compile(r"^[^\W\d]\w*$")
LITERAL_PATH = re.compile(r"""["']([^"'\\\r\n]+)["']""")
LOCAL_BINDINGS = {
    "assignment",
    "assignment_expression",
    "variable_declarator",
    "short_var_declaration",
    "let_declaration",
    "parameter",
    "formal_parameter",
    "required_parameter",
    "optional_parameter",
    "default_parameter",
    "typed_parameter",
    "typed_default_parameter",
    "simple_parameter",
    "parameter_declaration",
}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    line: int
    end_line: int
    col: int


@dataclass(frozen=True)
class Definition:
    key: str
    name: str
    kind: str
    owner: str | None
    span: Span
    parent: str | None
    body: bool = True
    arity: int | None = None


@dataclass(frozen=True)
class Reference:
    kind: str
    target: str
    owner: str | None
    span: Span
    alias: str = ""
    imported: str = ""
    arity: int | None = None
    shadowed: bool = False
    declaration: bool = False
    qualifier: str = ""


@dataclass
class FileFacts:
    language: str | None
    state: str
    namespace: str
    definitions: list[Definition]
    references: list[Reference]
    ranges: list[tuple[int, int]]
    parses: int
    exports: tuple[tuple[str, str], ...] = ()

    def serialize(self):
        return asdict(self)

    @classmethod
    def restore(cls, data):
        return cls(
            data["language"],
            data["state"],
            data["namespace"],
            [
                Definition(**(item | {"span": Span(**item["span"])}))
                for item in data["definitions"]
            ],
            [
                Reference(**(item | {"span": Span(**item["span"])}))
                for item in data["references"]
            ],
            [tuple(item) for item in data["ranges"]],
            data["parses"],
            tuple(tuple(item) for item in data.get("exports", ())),
        )


def span(start, end=None):
    end = end or start
    return Span(
        start.start_byte,
        end.end_byte,
        start.start_point.row + 1,
        max(start.start_point.row + 1, end.end_point.row + bool(end.end_point.column)),
        start.start_point.column,
    )


def text(raw, node):
    return raw[node.start_byte : node.end_byte].decode() if node is not None else ""


def field(node, *names):
    for name in names:
        found = node.child_by_field_name(name)
        if found is not None:
            return found
    return None


def walk(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.named_children))


def utf8_boundary(raw, index):
    while 0 < index < len(raw) and raw[index] & 0xC0 == 0x80:
        index -= 1
    return index


def text_ranges(raw, start, stop, size, *, by_line=True):
    while start < stop:
        end = utf8_boundary(raw, min(start + size, stop))
        if by_line and end < stop:
            newline = raw.rfind(b"\n", start + size // 2, end)
            if newline >= 0:
                end = newline + 1
        yield start, end
        start = end


def split_ranges(raw, root=None, *, size=1600, overlap=200, fixed=False):
    if size < 8 or not 0 <= overlap <= size - 4:
        raise ValueError("invalid chunk budget")
    if len(raw) <= size:
        return [(0, len(raw))] if raw else []
    core = size - overlap
    todo, merged = [(0, len(raw), root)], []
    while todo:
        start, end, node = todo.pop()
        if end - start <= core:
            parts = [(start, end)]
        elif node is None or not node.named_children:
            parts = text_ranges(raw, start, end, core, by_line=not fixed)
        else:
            children, cursor = [], start
            for child in node.named_children:
                if child.start_byte < cursor or child.end_byte <= child.start_byte:
                    continue
                if child.start_byte > cursor:
                    children.append((cursor, child.start_byte, None))
                children.append((child.start_byte, child.end_byte, child))
                cursor = child.end_byte
            if cursor < end:
                children.append((cursor, end, None))
            todo.extend(reversed(children))
            continue
        for left, right in parts:
            if merged and merged[-1][1] == left and right - merged[-1][0] <= core:
                merged[-1] = merged[-1][0], right
            else:
                merged.append((left, right))
    ranges = []
    for left, right in merged:
        start = max(0, left - overlap, right - size)
        while start < left and raw[start] & 0xC0 == 0x80:
            start += 1
        ranges.append((start, right))
    return ranges


def import_targets(raw, node, language):
    value = text(raw, node).strip()
    if language == "python":
        if node.type == "import_from_statement":
            match = re.match(r"from\s+([\w.]+)\s+import\s+([\s\S]+)", value)
            if match:
                mod, names = match.groups()
                for name in re.split(
                    r",\s*", names.replace("(", "").replace(")", "").strip()
                ):
                    item, _, alias = name.strip().partition(" as ")
                    if SINGLE_NAME.fullmatch(item):
                        yield mod, alias or item, item
        else:
            for spec in value.removeprefix("import ").split(","):
                item, _, alias = spec.strip().partition(" as ")
                if IDENTIFIER.fullmatch(item):
                    yield (
                        item,
                        alias or item.split(".")[0],
                        "*" if alias or "." not in item else "**",
                    )
    elif language in {"javascript", "typescript", "tsx"}:
        path = text(raw, field(node, "source")).strip("'\"")
        if not path:
            return
        yield path, "", ""
        if node.type == "export_statement" and any(
            child.type == "*" for child in node.children
        ):
            yield path, "*", "*"
        for item in walk(node):
            if item.type in {"import_specifier", "export_specifier"}:
                name = text(raw, field(item, "name"))
                alias = text(raw, field(item, "alias")) or name
                if name:
                    yield path, alias, name
            elif item.type == "namespace_import":
                yield path, text(raw, item.named_children[-1]), "*"
            elif item.type == "import_clause" and item.named_children:
                first = item.named_children[0]
                if first.type == "identifier":
                    yield path, text(raw, first), "default"
    elif language == "go":
        match = LITERAL_PATH.search(value)
        if match:
            path = match[1]
            alias = text(raw, field(node, "name")) or path.rsplit("/", 1)[-1]
            yield path, alias, "*"
    elif language in {"java", "csharp"}:
        value = (
            re.sub(r"^(?:global\s+)?(?:import|using)\s+", "", value).rstrip(";").strip()
        )
        value = value.removeprefix("static ").removeprefix("global::")
        if "=" in value:
            alias, target = map(str.strip, value.split("=", 1))
        else:
            target, alias = value, value.rsplit(".", 1)[-1]
        if IDENTIFIER.fullmatch(target) or target.endswith(".*"):
            yield target, alias, ""
    elif language in {"c", "cpp", "php"} and node.type != "namespace_use_declaration":
        path = LITERAL_PATH.search(value)
        if path:
            yield path[1], "", ""
    elif language in {"rust", "php"}:
        if node.type == "mod_item" and field(node, "body") is not None:
            return
        value = re.sub(r"^(?:pub\s+)?(?:use|mod)\s+", "", value).rstrip(";").strip("\\")
        value, _, alias = re.sub(r"^(?:function|const)\s+", "", value).partition(" as ")
        if IDENTIFIER.fullmatch(value):
            yield value, alias or re.split(r"::|\\", value)[-1], ""


def package(raw, root, language):
    types = {
        "java": {"package_declaration"},
        "go": {"package_clause"},
        "csharp": {"namespace_declaration", "file_scoped_namespace_declaration"},
        "php": {"namespace_definition"},
    }
    for node in root.named_children:
        if node.type in types.get(language, ()):
            value = text(raw, field(node, "name"))
            if not value and node.named_children:
                value = text(raw, node.named_children[0])
            return value.replace("\\", ".")
    return ""


def call_target(raw, node):
    name = field(node, "function", "constructor", "type")
    if name is not None:
        return text(raw, name)
    method = text(raw, field(node, "name"))
    base = text(raw, field(node, "object", "scope"))
    if method:
        return f"{base}.{method}" if base else method
    return text(raw, node.named_children[0]) if node.named_children else ""


def superclass(raw, node):
    for child in node.named_children:
        if child.type in {
            "superclass",
            "super_interfaces",
            "class_heritage",
            "base_list",
            "base_class_clause",
            "base_clause",
            "class_interface_clause",
            "trait_bounds",
        }:
            clauses = [
                part
                for part in child.named_children
                if part.type in {"extends_clause", "implements_clause"}
            ]
            if clauses:
                for clause in clauses:
                    value = re.sub(r"^(?:extends|implements)\s+", "", text(raw, clause))
                    yield from (
                        term.strip() for term in value.split(",") if term.strip()
                    )
                continue
            value = re.sub(
                r"\b(?:extends|implements|public|private|protected|virtual)\b",
                "",
                text(raw, child),
            )
            yield from (
                term.strip() for term in value.lstrip(": ").split(",") if term.strip()
            )
    if node.type == "class_definition":
        args = field(node, "superclasses")
        if args is not None:
            yield from (
                text(raw, arg)
                for arg in args.named_children
                if arg.type != "keyword_argument"
            )


def scope_at(node, scopes):
    while node is not None:
        if node.id in scopes:
            return scopes[node.id]
        node = node.parent
    return None


def js_exports(raw, node):
    if node.child_by_field_name("source") is not None:
        return
    default = any(child.type == "default" for child in node.children)
    declaration = field(node, "declaration", "value")
    if declaration is not None:
        if declaration.type == "identifier":
            name = text(raw, declaration)
            if default:
                yield "default", name
        else:
            candidates = [
                declaration,
                *[
                    part
                    for part in declaration.named_children
                    if part.type == "variable_declarator"
                ],
            ]
            for candidate in candidates:
                name = text(raw, field(candidate, "name"))
                if SINGLE_NAME.fullmatch(name):
                    yield "default" if default else name, name
    for clause in node.named_children:
        if clause.type == "export_clause":
            for specifier in clause.named_children:
                name = text(raw, field(specifier, "name"))
                alias = text(raw, field(specifier, "alias")) or name
                if SINGLE_NAME.fullmatch(name) and SINGLE_NAME.fullmatch(alias):
                    yield alias, name


def extract(path, raw, language):
    captured = []
    if language not in SPECS:
        return FileFacts(language, "text_only", "", [], [], split_ranges(raw), 0)
    parsed = parse_source(
        raw, path, language, capture=lambda *args: captured.extend(args)
    )
    if not captured:
        return FileFacts(
            language, parsed.parse_status, "", [], [], split_ranges(raw), 0
        )
    tree, language, positions = captured
    scopes, definitions, references, shadows, exports = {}, [], [], set(), []
    for declaration, (node, first, end) in zip(parsed.symbols, positions, strict=True):
        parent = scope_at(node.parent, scopes)
        key = declaration.symbol_id
        definition = node.type not in {
            "declaration",
            "field_declaration",
            "method_signature",
            "abstract_method_signature",
            "function_signature_item",
        }
        params = field(node, "parameters")
        if params is None and node.type == "function_definition":
            decl = field(node, "declarator")
            while decl is not None and params is None:
                params, decl = field(decl, "parameters"), field(decl, "declarator")
        arity = len(params.named_children) if params is not None else None
        definitions.append(
            Definition(
                key,
                declaration.name,
                declaration.kind,
                declaration.owner,
                span(first, end),
                parent,
                definition,
                arity,
            )
        )
        scopes.setdefault(node.id, key)
        if params is not None:
            static_method = first.type == "decorated_definition" and any(
                text(raw, part).lstrip("@").split("(")[0].strip().split(".")[-1]
                == "staticmethod"
                for part in first.named_children
                if part.type == "decorator"
            )
            for position, parameter in enumerate(params.named_children):
                if parameter.type in {"identifier", "variable_name"}:
                    name = text(raw, parameter).lstrip("$")
                    if (
                        language == "python"
                        and position == 0
                        and name in {"self", "cls"}
                        and declaration.kind in {"method", "async_method"}
                        and not static_method
                    ):
                        continue
                    shadows.add((key, name))
        if declaration.kind == "variable":
            shadows.add((parent, declaration.name))
        if declaration.kind in TYPES:
            references.extend(
                Reference("INHERITS", target, key, span(node))
                for target in superclass(raw, node)
            )
    for node in walk(tree.root_node):
        if (
            language in {"javascript", "typescript", "tsx"}
            and node.type == "export_statement"
        ):
            exports.extend(js_exports(raw, node))
        if node.type in LOCAL_BINDINGS and node.id not in scopes:
            assigned = field(node, "name", "left", "pattern", "declarator")
            if (
                assigned is None
                and node.type in {"parameter", "typed_parameter"}
                and node.named_children
            ):
                assigned = node.named_children[0]
            owner = scope_at(node, scopes)
            if assigned is not None and assigned.type in {
                "identifier",
                "variable_name",
            }:
                shadows.add((owner, text(raw, assigned).lstrip("$")))
        if node.type in IMPORTS.get(language, ()):
            owner = scope_at(node.parent, scopes)
            for target, alias, imported in import_targets(raw, node, language):
                references.append(
                    Reference(
                        "IMPORTS",
                        target,
                        owner,
                        span(node),
                        alias,
                        imported,
                        declaration=node.type == "mod_item",
                        qualifier="reexport"
                        if node.type == "export_statement"
                        else "",
                    )
                )
        if node.type in CALLS.get(language, ()):
            value = call_target(raw, node)
            args = field(node, "arguments")
            owner = scope_at(node.parent, scopes)
            arity = len(args.named_children) if args is not None else None
            references.append(
                Reference(
                    "CALLS",
                    value,
                    owner,
                    span(node),
                    arity=arity,
                    qualifier="constructor"
                    if "creation" in node.type or node.type == "new_expression"
                    else "",
                )
            )
    result = []
    parents = {definition.key: definition.parent for definition in definitions}
    for ref in references:
        head = re.split(r"\.|::|\\", ref.target.lstrip("$\\"), maxsplit=1)[0]
        current = ref.owner
        shadowed = (current, head) in shadows
        while current is not None and not shadowed:
            current = parents.get(current)
            shadowed = (current, head) in shadows
        result.append(replace(ref, shadowed=shadowed))
    return FileFacts(
        language,
        parsed.parse_status,
        package(raw, tree.root_node, language),
        definitions,
        result,
        split_ranges(raw, tree.root_node),
        1,
        tuple(dict.fromkeys(exports)),
    )


def line_map(raw):
    offsets = [0, *(index + 1 for index, byte in enumerate(raw) if byte == 10)]
    return lambda position: bisect.bisect_right(offsets, position)
