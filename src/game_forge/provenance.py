"""Evaluator-only provenance for frozen source families and student windows."""
from __future__ import annotations

import hashlib
import json
import math
import posixpath
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from html.parser import HTMLParser
from itertools import combinations
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

Split = Literal["train", "val_unseen_family", "wild_holdout"]
SPLITS: tuple[Split, ...] = ("train", "val_unseen_family", "wild_holdout")
_HASH = re.compile(r"[0-9a-f]{64}")
_UNKNOWN = frozenset({"", "unknown", "missing", "unverified", "none", "null", "n/a", "tbd", "?"})
_JS_SUFFIXES = {".js", ".mjs", ".cjs"}
_HTML_SUFFIXES = {".html", ".htm"}
_JS_TYPES = {"", "module", "text/javascript", "application/javascript", "text/ecmascript", "application/ecmascript"}
_JS_TOKEN = re.compile(
    r"(?P<comment>//[^\r\n]*|/\*[\s\S]*?\*/)|(?P<space>\s+)"
    r"|(?P<string>\"(?:\\[\s\S]|[^\"\\])*\"|'(?:\\[\s\S]|[^'\\])*'|`(?:\\[\s\S]|[^`\\])*`)"
    r"|(?P<identifier>[$_a-zA-Z][$_\w]*)|\d[\w.]*|===|!==|=>|\+\+|--|\*\*|&&|\|\||\?\?|\S"
)
_JS_KEYWORDS = frozenset((
    "async await break case catch class const continue debugger default delete do else export extends false "
    "finally for function if import in instanceof let new null of return super switch this throw true try "
    "typeof undefined var void while with yield"
).split())
_CSS_REFERENCE = re.compile(r"url\(\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s)]+))\s*\)|@import\s+(?:\"([^\"]*)\"|'([^']*)')", re.I)
_PRIVATE_FIELDS = frozenset((
    "gameid sourcegameid entryid title gametitle sourcetitle path sourcepath filepath imagepath sourcefile upstreamurl "
    "domstate domtruth privilegedstate adapterstate adaptervariables sourcevariables provenance familycomponentid "
    "identitycluster templatelineage enginelineage"
).split())


@dataclass(frozen=True)
class _SourceIdentity:
    entry_id: str
    upstream_url: str
    revision: str
    runtime_tree_sha256: str
    entry_sha256: str
    identity_cluster: str
    engine_lineage: str
    template_lineage: str
    mechanics: tuple[str, ...]
    license_id: str
    adapter_sha256: str
    clock_contract_sha256: str
    normalization_sha256: str


@dataclass(frozen=True)
class SourceProvenance(_SourceIdentity):
    """The R14 manifest row, emitted after a source component has a split."""

    family_component_id: str
    split: Split


@dataclass(frozen=True)
class SourceNode(_SourceIdentity):
    entry_path: str
    file_sha256: tuple[tuple[str, str], ...]
    js_sha256: tuple[str, ...]
    html_sha256: tuple[str, ...]
    css_sha256: tuple[str, ...]
    asset_sha256: tuple[str, ...]
    family_asset_sha256: tuple[str, ...]
    js_shingles: tuple[frozenset[tuple[str, ...]], ...]
    upstream_ancestors: tuple[str, ...]


@dataclass(frozen=True)
class SourceEdge:
    left: str
    right: str
    kind: str
    evidence: str


@dataclass(frozen=True)
class SourceGraph:
    nodes: Mapping[str, SourceNode]
    edges: tuple[SourceEdge, ...]
    family_components: Mapping[str, str]


@dataclass(frozen=True)
class SplitAssignment:
    by_entry: Mapping[str, Split]

    def __post_init__(self) -> None:
        object.__setattr__(self, "by_entry", MappingProxyType(dict(self.by_entry)))

    def manifest(self, graph: SourceGraph) -> tuple[SourceProvenance, ...]:
        report = validate_no_leakage(graph, self)
        if not report.passed:
            raise ValueError("; ".join(report.violations))
        return tuple(
            SourceProvenance(**{field.name: getattr(node, field.name) for field in fields(_SourceIdentity)},
                             family_component_id=graph.family_components[entry_id], split=self.by_entry[entry_id])
            for entry_id, node in graph.nodes.items()
        )


@dataclass(frozen=True)
class LeakageReport:
    violations: tuple[str, ...]
    strict: bool

    @property
    def passed(self) -> bool:
        return not self.violations


def _known(value: Any) -> bool:
    return isinstance(value, str) and value.strip().casefold() not in _UNKNOWN


def _label(value: Any, field: str) -> str:
    if not _known(value):
        raise ValueError(f"Unknown or missing {field}")
    return value.strip()


def _hash(value: Any, field: str) -> str:
    digest = value.strip().lower().removeprefix("sha256:") if isinstance(value, str) else ""
    if not _HASH.fullmatch(digest) or len(set(digest)) == 1:
        raise ValueError(f"Unknown, missing, or malformed hash for {field}")
    return digest


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _labels(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)):
        raise ValueError(f"{field} must be a sequence of known values")
    return tuple(_label(item, field) for item in value)


def _path(value: Any) -> str:
    raw = _label(value, "runtime path").replace("\\", "/")
    path = PurePosixPath(raw)
    if path.is_absolute() or path == PurePosixPath(".") or ".." in path.parts or ":" in raw or "\0" in raw:
        raise ValueError(f"Invalid relative runtime path {value!r}")
    return path.as_posix()


def _upstream(value: Any) -> str:
    parsed = urlsplit(_label(value, "upstream_url"))
    if not parsed.scheme or not parsed.netloc:
        raise ValueError("upstream_url must identify an absolute source origin")
    # Revisions and transport differences do not make separate source families.
    return (parsed.netloc.casefold() + parsed.path.rstrip("/").removesuffix(".git")).casefold()


class _HTMLSource(HTMLParser):
    def __init__(self, text: str):
        super().__init__(convert_charrefs=False)
        self.shell: list[str] = []
        self.scripts: list[str] = []
        self.styles: list[str] = []
        self.references: list[str] = []
        self._body: list[str] = self.shell
        self.feed(text)
        self.close()
        if self._body is not self.shell or self.rawdata:
            raise ValueError("Unclosed script, stylesheet, or markup in runtime HTML")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        fields = dict(attrs)
        if tag == "base" and fields.get("href"):
            raise ValueError("Runtime HTML must use paths relative to its bundle")
        if tag == "script" and (fields.get("type") or "").strip().lower() in _JS_TYPES:
            self._body = self.scripts
            if fields.get("src"):
                self.references.append(fields["src"])
        if tag == "style":
            self._body = self.styles
        if tag == "link" and "stylesheet" in (fields.get("rel") or "").lower().split() and fields.get("href"):
            self.references.append(fields["href"])
        if tag in {"audio", "embed", "iframe", "img", "source", "track", "video"} and fields.get("src"):
            self.references.append(fields["src"])
        shell_fields = []
        for key, value in attrs:
            if key.startswith("on") and value:
                self.scripts.append(value)
                value = None
            elif key == "style" and value:
                self.styles.append(value)
                value = None
            shell_fields.append((key, value))
        self.shell.append(f"<{tag}{_canonical_json(sorted(shell_fields, key=lambda item: item[0])).decode('ascii')}>")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"}:
            self._body = self.shell
        self.shell.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        self._body.append(data)

    def handle_entityref(self, name: str) -> None:
        self.handle_data(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self.handle_data(f"&#{name};")


def _reference(path: str, value: str) -> str | None:
    url = urlsplit(value.strip())
    if url.scheme == "data" or not (url.path or url.netloc):
        return None
    if url.scheme or url.netloc:
        raise ValueError(f"Unpinned external dependency in {path}: {value!r}")
    target = unquote(url.path).replace("\\", "/")
    parent = posixpath.dirname(path) if not target.startswith("/") else ""
    return _path(posixpath.normpath(posixpath.join(parent, target.lstrip("/"))))


def _check_references(path: str, references: Iterable[str], runtime: Mapping[str, bytes]) -> None:
    for value in references:
        target = _reference(path, value)
        if target is not None and target not in runtime:
            raise ValueError(f"Missing runtime dependency {target!r} referenced from {path!r}")


def _css_references(css: str) -> Iterable[str]:
    for match in _CSS_REFERENCE.finditer(re.sub(r"/\*[\s\S]*?\*/", "", css)):
        yield next(value for value in match.groups() if value is not None)


def _script_tokens(js: str) -> list[tuple[str | None, str]]:
    return [(match.lastgroup, match[0]) for match in _JS_TOKEN.finditer(js)
            if match.lastgroup not in {"space", "comment"}]


def _js_references(tokens: list[tuple[str | None, str]]) -> Iterable[str]:
    for index, (_, token) in enumerate(tokens):
        if token not in {"import", "from"} or index + 1 == len(tokens):
            continue
        if index and tokens[index - 1][1] in {".", "?"}:
            continue
        target = index + 1
        if token == "import" and tokens[target][1] == "(":
            target += 1
        if target < len(tokens) and tokens[target][0] == "string":
            specifier = tokens[target][1]
            if specifier.startswith("`") and "${" in specifier:
                continue  # Computed references are covered by the captured dependency list.
            yield specifier[1:-1]


def _shingles(source_tokens: list[tuple[str | None, str]]) -> frozenset[tuple[str, ...]]:
    tokens = []
    for kind, token in source_tokens:
        if kind == "identifier" and token not in _JS_KEYWORDS and tokens[-1:] != ["."]:
            token = "<identifier>"
        tokens.append(token)
    return frozenset(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:]))


def _source_node(entry: Mapping[str, Any]) -> SourceNode:
    entry_id = _label(entry.get("entry_id"), "entry_id")
    entry_path = _path(entry.get("entry_path"))
    files = entry.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError(f"{entry_id}: missing runtime files")
    runtime = {}
    for raw_path, content in files.items():
        path = _path(raw_path)
        if path in runtime or not isinstance(content, (bytes, str)):
            raise ValueError(f"{entry_id}: duplicate runtime path or missing bytes for {path}")
        runtime[path] = content if isinstance(content, bytes) else content.encode("utf-8")
    if entry_path not in runtime or PurePosixPath(entry_path).suffix.lower() not in _HTML_SUFFIXES:
        raise ValueError(f"{entry_id}: missing HTML entry dependency {entry_path}")
    digests = {path: _sha(data) for path, data in sorted(runtime.items())}
    tree_hash = _sha(_canonical_json(tuple(digests.items())))
    for field, digest in (("runtime_tree_sha256", tree_hash), ("entry_sha256", digests[entry_path])):
        if field in entry and _hash(entry[field], field) != digest:
            raise ValueError(f"{entry_id}: {field} does not match runtime bytes")

    engine_paths = {_path(path) for path in _labels(entry.get("engine_dependencies", ()), "engine_dependencies")}
    family_assets = {_path(path) for path in _labels(entry.get("family_assets", ()), "family_assets")}
    missing = (engine_paths | family_assets) - runtime.keys()
    if missing:
        raise ValueError(f"{entry_id}: missing runtime dependencies {sorted(missing)!r}")
    scripts: dict[str, frozenset[tuple[str, ...]]] = {}
    html, css, assets = set(), set(), {}

    def add_script(path: str, digest: str, js: str) -> None:
        tokens = _script_tokens(js)
        _check_references(path, _js_references(tokens), runtime)
        if tokens and path not in engine_paths:
            scripts[digest] = _shingles(tokens)

    for path, digest in digests.items():
        suffix = PurePosixPath(path).suffix.lower()
        if suffix in _HTML_SUFFIXES:
            parts = _HTMLSource(runtime[path].decode("utf-8-sig"))
            _check_references(path, parts.references, runtime)
            html.add(_sha("".join(parts.shell).encode("utf-8")))
            for style in parts.styles:
                _check_references(path, _css_references(style), runtime)
                if style.strip():
                    css.add(_sha(style.encode("utf-8")))
            for js in parts.scripts:
                add_script(path, _sha(js.encode("utf-8")), js)
        elif suffix in _JS_SUFFIXES:
            add_script(path, digest, runtime[path].decode("utf-8-sig"))
        elif suffix == ".css":
            _check_references(path, _css_references(runtime[path].decode("utf-8-sig")), runtime)
            css.add(digest)
        else:
            assets[path] = digest
    if not scripts:
        raise ValueError(f"{entry_id}: missing core JavaScript")
    if not family_assets <= assets.keys() - engine_paths:
        raise ValueError(f"{entry_id}: family_assets must identify non-engine runtime assets")
    upstream_url = _label(entry.get("upstream_url"), "upstream_url")
    ancestors = {_upstream(value) for value in _labels(entry.get("upstream_ancestors", ()), "upstream_ancestors")}
    return SourceNode(
        entry_id=entry_id, upstream_url=upstream_url, revision=_label(entry.get("revision"), "revision"),
        runtime_tree_sha256=tree_hash, entry_sha256=digests[entry_path],
        identity_cluster=_label(entry.get("identity_cluster"), "identity_cluster"),
        engine_lineage=_label(entry.get("engine_lineage"), "engine_lineage"),
        template_lineage=_label(entry.get("template_lineage"), "template_lineage"),
        mechanics=_labels(entry.get("mechanics"), "mechanics"), license_id=_label(entry.get("license_id"), "license_id"),
        adapter_sha256=_hash(entry.get("adapter_sha256"), "adapter_sha256"),
        clock_contract_sha256=_hash(entry.get("clock_contract_sha256"), "clock_contract_sha256"),
        normalization_sha256=_hash(entry.get("normalization_sha256"), "normalization_sha256"),
        entry_path=entry_path, file_sha256=tuple(digests.items()), js_sha256=tuple(sorted(scripts)),
        html_sha256=tuple(sorted(html)), css_sha256=tuple(sorted(css)), asset_sha256=tuple(sorted(set(assets.values()))),
        family_asset_sha256=tuple(sorted({assets[path] for path in family_assets})),
        js_shingles=tuple(scripts[digest] for digest in sorted(scripts)),
        upstream_ancestors=tuple(sorted(ancestors | {_upstream(upstream_url)})),
    )


def _source_edges(nodes: Iterable[SourceNode]) -> tuple[SourceEdge, ...]:
    edges = []
    for left, right in combinations(nodes, 2):
        for field in ("runtime_tree_sha256", "identity_cluster", "template_lineage"):
            value = getattr(left, field).casefold()
            if value == getattr(right, field).casefold():
                edges.append(SourceEdge(left.entry_id, right.entry_id, field, value))
        for kind, lhs, rhs in (
            ("upstream_ancestor", left.upstream_ancestors, right.upstream_ancestors),
            ("shared_js", left.js_sha256, right.js_sha256),
            ("shared_family_asset", left.family_asset_sha256, right.asset_sha256),
            ("shared_family_asset", left.asset_sha256, right.family_asset_sha256),
        ):
            shared = set(lhs).intersection(rhs)
            if shared:
                edges.append(SourceEdge(left.entry_id, right.entry_id, kind, min(shared)))
        if not set(left.js_sha256).intersection(right.js_sha256):
            # Compare whole core scripts. A few common statements are weak evidence.
            score = max((len(a & b) / len(a | b) for a in left.js_shingles for b in right.js_shingles
                         if min(len(a), len(b)) >= 8), default=0.)
            if score >= .82:
                edges.append(SourceEdge(left.entry_id, right.entry_id, "js_shingle", f"{score:.4f}"))
    return tuple(dict.fromkeys(edges))


def _components(nodes: Mapping[str, SourceNode], edges: tuple[SourceEdge, ...]) -> dict[str, str]:
    parent = dict.fromkeys(nodes)

    def root(entry_id: str) -> str:
        while parent[entry_id] is not None:
            entry_id = parent[entry_id]
        return entry_id

    for edge in edges:
        left, right = root(edge.left), root(edge.right)
        if left != right:
            parent[right] = left
    members = defaultdict(list)
    for entry_id in nodes:
        members[root(entry_id)].append(entry_id)
    components = {}
    for group in members.values():
        components.update(dict.fromkeys(group, _sha(_canonical_json(group))))
    return components


def build_source_graph(entries: Iterable[Mapping[str, Any]]) -> SourceGraph:
    """Build from locked evaluator entries and their complete runtime file snapshots.

    Each entry supplies the R14 identity fields, an ``entry_path`` and a ``files``
    mapping of relative paths to bytes or UTF-8 text. Runtime-tree and entry hashes
    are derived from those bytes and verified if supplied. The tree digest hashes
    the sorted JSON sequence of (path, SHA-256) pairs. Family and split are assigned
    after graph construction. ``upstream_ancestors``, ``family_assets`` (distinctive
    assets) and ``engine_dependencies`` (shared JS libraries) are optional evidence.
    Static references are checked against the snapshot. The collector must capture
    dependencies selected at runtime as well.
    """
    nodes, claims = {}, {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("Source entry must supply a runtime manifest")
        node = _source_node(entry)
        if node.entry_id in nodes:
            raise ValueError(f"Duplicate entry_id {node.entry_id!r}")
        nodes[node.entry_id] = node
        if "family_component_id" in entry:
            claims[node.entry_id] = _hash(entry["family_component_id"], "family_component_id")
    if not nodes:
        raise ValueError("Empty source graph")
    nodes = dict(sorted(nodes.items()))
    edges = _source_edges(nodes.values())
    components = _components(nodes, edges)
    for entry_id, component in claims.items():
        if components[entry_id] != component:
            raise ValueError(f"{entry_id}: family_component_id does not match the source component")
    return SourceGraph(MappingProxyType(nodes), edges, MappingProxyType(components))


def assign_grouped_splits(
    graph: SourceGraph, *, ratios: tuple[float, float, float] = (.70, .15, .15), seed: int = 0,
) -> SplitAssignment:
    """Allocate whole components against target entry counts in canonical split order."""
    if (len(ratios) != len(SPLITS) or any(type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio < 0
                                          for ratio in ratios) or not any(ratios)):
        raise ValueError("Expected three finite nonnegative split ratios with positive total")
    scale = max(ratios)
    weights = [ratio / scale for ratio in ratios]
    quotas = {split: len(graph.nodes) * weight / sum(weights) for split, weight in zip(SPLITS, weights) if weight}
    components = defaultdict(list)
    for entry_id, component in graph.family_components.items():
        components[component].append(entry_id)
    groups = [components[key] for key in sorted(components)]
    random.Random(seed).shuffle(groups)
    by_entry = {}
    for group in sorted(groups, key=len, reverse=True):
        split = max(quotas, key=quotas.__getitem__)
        by_entry.update(dict.fromkeys(group, split))
        quotas[split] -= len(group)
    return SplitAssignment(by_entry)


def _private_keys(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, field in value.items():
            if isinstance(key, str) and re.sub(r"[^a-z0-9]", "", key.casefold()) in _PRIVATE_FIELDS:
                yield key
            yield from _private_keys(field)
    elif isinstance(value, (list, tuple)):
        for field in value:
            yield from _private_keys(field)


def _student_violations(record: Mapping[str, Any], label: str) -> Iterable[str]:
    features = record.get("student_features", {})
    canary = record.get("student_features_canary", features)
    if not isinstance(features, Mapping) or not isinstance(canary, Mapping):
        yield f"{label} student features must be mappings"
        return
    for key in sorted(set(_private_keys(features)) | set(_private_keys(canary))):
        yield f"{label} student features contain private field {key!r}"
    if "student_features_canary" in record:
        try:
            if "student_features" not in record or _canonical_json(dict(features)) != _canonical_json(dict(canary)):
                yield f"{label} student features changed under the private-field canary"
        except (TypeError, ValueError):
            yield f"{label} canary requires JSON student features"


def _window_violations(
    windows: Iterable[Mapping[str, Any]], assignment: SplitAssignment, strict: bool,
) -> Iterable[str]:
    groups: dict[tuple[str, str], Split] = {}
    seen = {}
    links = []
    for window in windows:
        if not isinstance(window, Mapping):
            yield "Invalid window record"
            continue
        window_id, entry_id, split = (window.get(field) for field in ("window_id", "entry_id", "split"))
        if not _known(window_id) or window_id in seen:
            yield f"Missing or duplicate window_id {window_id!r}"
            continue
        if not _known(entry_id) or entry_id not in assignment.by_entry or split not in SPLITS:
            yield f"Window {window_id!r} has unknown entry_id or split"
            continue
        seen[window_id] = split
        if assignment.by_entry[entry_id] != split:
            yield f"Window {window_id!r} split disagrees with source {entry_id!r}"
        for field in ("episode_id", "checkpoint_id", "replay_prefix_sha256", "counterfactual_group_id"):
            if field not in window and (field != "episode_id" or not strict):
                continue
            try:
                key = _hash(window.get(field), field) if field.endswith("_sha256") else _label(window.get(field), field)
            except ValueError as exc:
                yield f"Window {window_id!r}: {exc}"
                continue
            if groups.setdefault((field, key), split) != split:
                yield f"Window {field} {key!r} spans multiple splits"
        for field in ("adjacent_window_ids", "counterfactual_sibling_ids"):
            try:
                links.extend((window_id, other, field) for other in _labels(window.get(field, ()), field))
            except ValueError as exc:
                yield f"Window {window_id!r}: {exc}"
        if strict:
            yield from _student_violations(window, f"Window {window_id!r}")
    for window_id, other, field in links:
        if other not in seen:
            yield f"Window {window_id!r} has unknown {field} reference {other!r}"
        elif seen[other] != seen[window_id]:
            yield f"Windows {window_id!r} and {other!r} linked by {field} span multiple splits"


def validate_no_leakage(
    graph: SourceGraph, assignment: SplitAssignment, *, windows: Iterable[Mapping[str, Any]] = (), strict: bool = True,
) -> LeakageReport:
    """Audit a frozen graph, a proposed split, and optional evaluator window records.

    Window IDs and relation keys are globally scoped. Supply the actual student
    projection under ``student_features`` and optionally the projection after a
    private metadata mutation under ``student_features_canary``. Non-strict mode
    checks grouping only and does not certify private fields or manifest hashes.
    """
    violations = []
    by_entry = assignment.by_entry
    if not graph.nodes:
        violations.append("Empty source graph")
    for entry_id in sorted(graph.nodes.keys() - by_entry.keys()):
        violations.append(f"Missing split assignment for {entry_id!r}")
    for entry_id in sorted(by_entry.keys() - graph.nodes.keys(), key=repr):
        violations.append(f"Split assignment contains unknown entry_id {entry_id!r}")
    for entry_id, split in by_entry.items():
        if split not in SPLITS:
            violations.append(f"Invalid split for {entry_id!r}: {split!r}")
    for edge in graph.edges:
        if edge.left in by_entry and edge.right in by_entry and by_entry[edge.left] != by_entry[edge.right]:
            violations.append(f"Source edge {edge.kind} links {edge.left!r} and {edge.right!r} across splits")
    component_splits = {}
    for entry_id, node in graph.nodes.items():
        component = graph.family_components.get(entry_id)
        if _known(component) and entry_id in by_entry:
            split = by_entry[entry_id]
            if component_splits.setdefault(component, split) != split:
                violations.append(f"Source family component {component!r} spans multiple splits")
        if strict:
            try:
                for field in ("runtime_tree_sha256", "entry_sha256", "adapter_sha256", "clock_contract_sha256",
                              "normalization_sha256"):
                    _hash(getattr(node, field), field)
                _hash(component, "family_component_id")
                _label(node.revision, "revision")
                if not node.file_sha256 or not node.js_sha256 or not node.html_sha256:
                    raise ValueError("Missing runtime file, HTML, or core JS hashes")
                for field in ("js_sha256", "html_sha256", "css_sha256", "asset_sha256", "family_asset_sha256"):
                    for digest in getattr(node, field):
                        _hash(digest, field)
                for path, digest in node.file_sha256:
                    _hash(digest, path)
                if (node.entry_sha256 != dict(node.file_sha256).get(node.entry_path)
                        or node.runtime_tree_sha256 != _sha(_canonical_json(node.file_sha256))):
                    raise ValueError("Frozen tree or entry hash disagrees with the runtime file hashes")
            except ValueError as exc:
                violations.append(f"Source {entry_id!r}: {exc}")
    violations.extend(_window_violations(windows, assignment, strict))
    return LeakageReport(tuple(dict.fromkeys(violations)), strict)
