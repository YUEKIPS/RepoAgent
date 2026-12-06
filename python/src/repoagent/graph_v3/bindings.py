"""Conservative project-wide binding of syntactic references."""

import posixpath
from collections import defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath

from .source import digest
from .syntax import CALLABLES, IDENTIFIER, TYPES, FileFacts, Reference, Span

JS = {"javascript", "typescript", "tsx"}
C_FAMILY = {"c", "cpp"}
JS_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts")


@dataclass(frozen=True)
class Node:
    id: str
    path: str
    name: str
    qualified: str
    kind: str
    span: Span
    parent: str | None
    body: bool = True
    arity: int | None = None


@dataclass(frozen=True)
class Binding:
    targets: tuple[Node, ...]
    reason: str
    via: Reference | None = None


def qualify(*parts):
    return ".".join(part for part in parts if part)


def dotted(value):
    return value.replace("::", ".").replace("\\", ".").strip(".")


def under_path(base, value):
    result = posixpath.normpath(posixpath.join(base, value))
    return result if result != ".." and not result.startswith(("../", "/")) else ""


def module_of(path, language):
    mod = str(PurePosixPath(path).with_suffix(""))
    if language in {"python", "rust"}:
        mod = mod.removeprefix("src/")
    names = mod.split("/")
    if language == "python" and names[-1] == "__init__":
        names.pop()
    if language == "rust" and names[-1] in {"mod", "lib", "main"}:
        names.pop()
    return ".".join(names)


class Project:
    def __init__(self, version, files: dict[str, FileFacts], file_lengths, go_modules):
        self.files, self.go_modules = files, go_modules
        self.nodes, self.by_local, self.by_path = {}, {}, defaultdict(list)
        self.by_name, self.by_qualified = defaultdict(list), defaultdict(list)
        self.modules, self.packages, self.includes = (
            defaultdict(list),
            defaultdict(list),
            defaultdict(set),
        )
        self.file_nodes, self.imports = {}, {}
        for path, facts in files.items():
            length, end_line = file_lengths[path]
            module = module_of(path, facts.language)
            root = Node(
                digest(version, path, "file"),
                path,
                PurePosixPath(path).name,
                module or path,
                "file",
                Span(0, length, 1, end_line, 0),
                None,
            )
            self.file_nodes[path] = root
            self.nodes[root.id] = root
            self.modules[(facts.language, module)].append(path)
            if facts.namespace:
                self.packages[(facts.language, facts.namespace)].append(path)
            if facts.language == "go":
                self.modules[("go", self.go_import_path(path))].append(path)
            for definition in facts.definitions:
                identity = digest(version, path, definition.key)
                owner = dotted(definition.owner or "")
                prefix = facts.namespace or (
                    module if facts.language in {"python", "rust"} | JS else ""
                )
                if owner == prefix or owner.startswith(prefix + "."):
                    prefix = ""
                namespace_symbol = definition.kind == "namespace"
                qualified = qualify(
                    "" if namespace_symbol else prefix, owner, dotted(definition.name)
                )
                parent = (
                    digest(version, path, definition.parent)
                    if definition.parent
                    else root.id
                )
                node = Node(
                    identity,
                    path,
                    definition.name,
                    qualified,
                    definition.kind,
                    definition.span,
                    parent,
                    definition.body,
                    definition.arity,
                )
                self.by_local[(path, definition.key)] = node
                self.by_path[path].append(node)
                self.by_name[definition.name].append(node)
                self.by_qualified[qualified].append(node)
                self.nodes[identity] = node
            self.imports[path] = [
                ref for ref in facts.references if ref.kind == "IMPORTS"
            ]
        for path, facts in files.items():
            if facts.language in C_FAMILY:
                for ref in self.imports[path]:
                    self.includes[path].update(self.file_targets(path, ref))
        self.bases: dict[str, list[Node]] = defaultdict(list)
        for path, facts in files.items():
            for ref in facts.references:
                if ref.kind != "INHERITS":
                    continue
                origin = self.by_local.get((path, ref.owner), self.file_nodes[path])
                if origin.kind not in TYPES - {"module", "namespace"}:
                    continue
                resolved = self.resolve(path, ref)
                for target in resolved.targets:
                    if target.id != origin.id and target not in self.bases[origin.id]:
                        self.bases[origin.id].append(target)

    def go_import_path(self, path):
        parent = posixpath.dirname(path)
        matches = [
            root
            for root in self.go_modules
            if not root or parent == root or parent.startswith(root + "/")
        ]
        if not matches:
            return parent
        root = max(matches, key=len)
        relative = parent[len(root) :].lstrip("/")
        return posixpath.join(self.go_modules[root], relative)

    def file_targets(self, path, ref):
        language, value = self.files[path].language, ref.target
        parent = posixpath.dirname(path)
        if language in JS:
            if not value.startswith(("./", "../")):
                return []
            target = under_path(parent, value)
            paths = [target]
            if not PurePosixPath(target).suffix:
                paths += [target + ext for ext in JS_EXTENSIONS]
                paths += [target + "/index" + ext for ext in JS_EXTENSIONS]
            elif target.endswith((".js", ".mjs", ".cjs")):
                paths += [
                    str(PurePosixPath(target).with_suffix(ext))
                    for ext in (".ts", ".tsx")
                ]
            hits = [candidate for candidate in paths if candidate in self.files]
            return hits[:1] if target in hits else hits
        if language == "python":
            if value.startswith("."):
                count = len(value) - len(value.lstrip("."))
                package = module_of(path, language).split(".")
                if PurePosixPath(path).stem != "__init__":
                    package = package[:-1]
                value = qualify(
                    ".".join(package[: len(package) - count + 1]), value.lstrip(".")
                )
            return self.modules[(language, value)]
        if language == "go":
            return self.modules[(language, value)]
        if language in C_FAMILY or (language == "php" and not ref.alias):
            target = under_path(parent, value)
            if target in self.files:
                return [target]
            if language in C_FAMILY:
                matches = [
                    candidate
                    for candidate in self.files
                    if candidate.endswith("/" + value) or candidate == value
                ]
                return matches
        if language == "rust":
            if ref.declaration:
                module = module_of(path, language)
                return self.modules[(language, qualify(module, ref.target))]
            return self.modules[(language, self.rust_name(path, value))]
        return []

    def rust_name(self, path, value):
        value = dotted(value)
        if value.startswith("crate."):
            return value[len("crate.") :]
        if value.startswith(("self.", "super.")):
            prefix, _, tail = value.partition(".")
            mod = module_of(path, "rust")
            if prefix == "super":
                mod = mod.rpartition(".")[0]
            return qualify(mod, tail)
        return value

    def imported_nodes(self, path, ref, tail="", *, _depth=0, _visited=None):
        language = self.files[path].language
        files = self.file_targets(path, ref)
        if tail:
            if ref.imported in {"", "*"}:
                name = tail
            elif ref.imported == "**":
                prefix, _, name = tail.rpartition(".")
                if prefix != ref.target.partition(".")[2]:
                    return []
            else:
                name = qualify(ref.imported, tail)
        else:
            name = ref.imported
        if files and name and name not in {"*", "**"}:
            if language in JS:
                direct = [
                    node
                    for f in files
                    for export, local in self.files[f].exports
                    if export == name
                    for node in self.by_path[f]
                    if node.name == local and node.parent == self.file_nodes[f].id
                ]
                if direct or _depth >= 3:
                    return direct
                visited = set() if _visited is None else set(_visited)
                reexported = []
                for f in files:
                    visit_key = (f, name)
                    if visit_key in visited:
                        continue
                    visited.add(visit_key)
                    exported_locals = {
                        local
                        for export, local in self.files[f].exports
                        if export == name
                    }
                    for imp in self.imports.get(f, ()):
                        if imp.owner:
                            continue
                        if imp.qualifier == "reexport":
                            if imp.alias == name:
                                reexported.extend(
                                    self.imported_nodes(
                                        f, imp, _depth=_depth + 1, _visited=visited
                                    )
                                )
                            elif imp.alias == "*" and imp.imported == "*":
                                reexported.extend(
                                    self.imported_nodes(
                                        f,
                                        imp,
                                        tail=name,
                                        _depth=_depth + 1,
                                        _visited=visited,
                                    )
                                )
                        elif imp.alias in exported_locals:
                            reexported.extend(
                                self.imported_nodes(
                                    f, imp, _depth=_depth + 1, _visited=visited
                                )
                            )
                return reexported
            direct = [
                node
                for f in files
                for node in self.by_path[f]
                if node.qualified == qualify(module_of(f, self.files[f].language), name)
                or node.name == name
                and node.parent == self.file_nodes[f].id
            ]
            if direct or language != "python" or _depth >= 3:
                return direct
            visited = set() if _visited is None else set(_visited)
            head_name, _, rest_tail = name.partition(".")
            reexported = []
            for f in files:
                visit_key = (f, name)
                if visit_key in visited:
                    continue
                visited.add(visit_key)
                # Follow explicit top-level re-exports (e.g. pkg/__init__.py: from .sub import Cls).
                for imp in self.imports.get(f, ()):
                    if imp.owner:
                        continue
                    if imp.alias == head_name:
                        reexported.extend(
                            self.imported_nodes(
                                f, imp, rest_tail, _depth=_depth + 1, _visited=visited
                            )
                        )
                # Also resolve submodule imports (e.g. from pkg import submod -> pkg/submod.py).
                if not reexported:
                    sub_files = self.modules.get(
                        ("python", qualify(module_of(f, "python"), head_name)), ()
                    )
                    if sub_files and rest_tail:
                        reexported.extend(
                            node
                            for sf in sub_files
                            for node in self.by_path[sf]
                            if node.qualified == qualify(module_of(sf, "python"), rest_tail)
                            or node.name == rest_tail
                            and node.parent == self.file_nodes[sf].id
                        )
                    elif sub_files:
                        reexported.extend(self.file_nodes[sf] for sf in sub_files)
            return reexported
        if files:
            return [self.file_nodes[f] for f in files]
        if language == "rust":
            names = [qualify(self.rust_name(path, ref.target), tail)]
        elif language in {"java", "csharp", "cpp", "php"}:
            names = [qualify(dotted(ref.target), tail)]
        else:
            return []
        found = [
            item
            for name in names
            for item in self.by_qualified[name]
            if self.files[item.path].language == language
        ]
        if not found and language in {"java", "csharp", "php"} and not tail:
            found = [
                self.file_nodes[f]
                for f in self.packages[(language, names[0].removesuffix(".*"))]
            ]
        return found

    def lineage(self, origin):
        while origin is not None:
            yield origin
            origin = self.nodes.get(origin.parent)

    def select(self, candidates, ref):
        unique = {node.id: node for node in candidates}
        if ref.kind == "CALLS":
            allowed = {"constructor"} if ref.qualifier == "constructor" else CALLABLES
            unique = {
                key: node
                for key, node in unique.items()
                if node.kind in allowed and node.body
            }
            if len(unique) > 1 and ref.arity is not None:
                language = self.files[next(iter(unique.values())).path].language
                if language in {"java", "csharp", "cpp"}:
                    known = [
                        node
                        for node in unique.values()
                        if node.arity in {ref.arity, None}
                    ]
                    if known:
                        unique = {node.id: node for node in known}
        if ref.kind == "INHERITS":
            unique = {
                key: node
                for key, node in unique.items()
                if node.kind in TYPES and node.kind != "namespace"
            }
        return tuple(
            sorted(
                unique.values(), key=lambda node: (node.path, node.span.start, node.id)
            )
        )

    def resolve(self, path, ref):
        origin = self.by_local.get((path, ref.owner), self.file_nodes[path])
        if not ref.target:
            return Binding((), "empty_target")
        if ref.kind == "IMPORTS":
            return Binding(
                self.select(self.imported_nodes(path, ref), ref), "import_path", ref
            )
        if ref.shadowed:
            return Binding((), "shadowed_or_dynamic")
        raw = ref.target.strip()
        if not IDENTIFIER.fullmatch(raw.lstrip("\\:")):
            return Binding((), "dynamic_expression")
        name = dotted(raw)
        language, namespace = self.files[path].language, self.files[path].namespace
        lineage = list(self.lineage(origin))
        head, dot, tail = name.partition(".")
        receiver = (
            head in {"self", "cls"}
            and language == "python"
            or head in {"self", "Self"}
            and language == "rust"
            or head == "this"
            and language in JS | {"java", "csharp"}
        )
        if receiver and dot:
            owners = [
                node for node in lineage if node.kind in TYPES - {"module", "namespace"}
            ]
            if not owners:
                return Binding((), "enclosing_type")
            candidates = self.select(
                self.by_qualified[qualify(owners[0].qualified, tail)], ref
            )
            if candidates:
                return Binding(candidates, "enclosing_type")
            # Walk resolved INHERITS base classes / mixins breadth-first (nearest ancestor wins).
            frontier = list(self.bases.get(owners[0].id, ()))
            seen_bases = {owners[0].id}
            explored = 0
            while frontier and explored < 32:
                next_frontier = []
                level_hits = []
                for base in frontier:
                    if base.id in seen_bases:
                        continue
                    seen_bases.add(base.id)
                    explored += 1
                    level_hits.extend(
                        self.by_qualified[qualify(base.qualified, tail)]
                    )
                    next_frontier.extend(self.bases.get(base.id, ()))
                selected = self.select(level_hits, ref)
                if selected:
                    return Binding(selected, "inherited_type")
                frontier = next_frontier
            return Binding((), "enclosing_type")
        if not dot:
            for scope in lineage:
                candidates = [
                    node
                    for node in self.by_path[path]
                    if node.parent == scope.id and node.name == name
                ]
                hit = self.select(candidates, ref)
                if hit:
                    return Binding(hit, "lexical_scope")
        owners = {node.id for node in lineage}
        imports = [
            item
            for item in self.imports[path]
            if item.alias == head
            and (not item.owner or self.by_local[(path, item.owner)].id in owners)
        ]
        if imports:
            candidates = self.select(
                (
                    node
                    for item in imports
                    for node in self.imported_nodes(path, item, tail)
                ),
                ref,
            )
            if candidates or len(imports) > 1:
                return Binding(
                    candidates,
                    "import_alias",
                    imports[0] if len(imports) == 1 else None,
                )
            if language not in C_FAMILY:
                return Binding((), "import_target_unavailable", imports[0])
        if language == "rust" and dot:
            name = self.rust_name(path, raw)
        if dot:
            names = {
                name,
                qualify(namespace, name),
                qualify(module_of(path, language), name),
            }
            candidates = self.select(
                (
                    node
                    for item in names
                    for node in self.by_qualified[item]
                    if self.files[node.path].language == language
                    and (node.path == path or language not in JS | {"python", "go"})
                ),
                ref,
            )
            if candidates:
                return Binding(candidates, "qualified_name")
        if not dot and ref.kind == "INHERITS" and language in {"java", "csharp"}:
            visible = []
            for item in self.imports[path]:
                package = item.target.removesuffix(".*")
                if item.target.endswith(".*") or (
                    language == "csharp" and (language, package) in self.packages
                ):
                    visible.extend(self.by_qualified[qualify(package, name)])
            candidates = self.select(visible, ref)
            if candidates:
                return Binding(candidates, "imported_namespace")
        if not dot and language in {"go", "java", "csharp", "php", "rust"}:
            if language == "go":
                paths = self.modules[("go", self.go_import_path(path))]
            elif language == "rust":
                paths = self.modules[(language, module_of(path, language))]
            else:
                paths = self.packages[(language, namespace)] if namespace else [path]
            candidates = self.select(
                (
                    node
                    for other in paths
                    for node in self.by_path[other]
                    if node.name == name
                    and (
                        node.parent == self.file_nodes[other].id
                        or self.nodes[node.parent].kind == "namespace"
                    )
                ),
                ref,
            )
            if candidates:
                return Binding(candidates, "package_scope")
        if language in C_FAMILY:
            headers = self.includes[path]
            for header in sorted(headers):
                declarations = [
                    node
                    for node in self.by_path[header]
                    if node.name == name or node.qualified == name
                ]
                if declarations:
                    implementations = [
                        node
                        for declaration in declarations
                        for node in self.by_name[declaration.name]
                        if header in self.includes[node.path]
                        and node.qualified == declaration.qualified
                    ]
                    hit = self.select(declarations + implementations, ref)
                    if hit:
                        return Binding(
                            hit,
                            "included_declaration",
                            next(
                                (
                                    item
                                    for item in self.imports[path]
                                    if header in self.file_targets(path, item)
                                ),
                                None,
                            ),
                        )
        return Binding((), "static_target_unresolved")
