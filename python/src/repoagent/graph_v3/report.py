"""Render the saved answer and exact citation previews as a local HTML report."""

from html import escape
from importlib.resources import files

from repoagent.tools.search import source_lines

from .answer import citation_label


def render_body(result):
    paragraphs = result.get("paragraphs")
    if not paragraphs:
        return f'<div class="answer-markdown"><pre>{escape(result.get("answer") or result["error"])}</pre></div>'

    citations = {item["evidence_id"]: item for item in result["citations"]}
    sections = []
    for paragraph in paragraphs:
        links = []
        for identifier in paragraph["evidence_ids"]:
            label = escape(citation_label(citations[identifier]))
            anchor = escape(identifier)
            links.append(f'<a class="citation" href="#{anchor}">{label}</a>')
        sections.append(
            f'<section class="answer-section"><div class="answer-markdown"><pre>{escape(paragraph["markdown"])}</pre></div>'
            f'<div class="citation-footer">{" · ".join(links)}</div></section>'
        )
    sections.extend(
        f'<div class="answer-markdown"><pre>{escape(limitation)}</pre></div>'
        for limitation in result["limitations"]
    )
    return "".join(sections)


def markdown_scripts():
    static = files("repoagent.web").joinpath("static")
    # These are packaged renderer assets. Answer text lives only in escaped HTML nodes.
    scripts = "".join(
        f'<script>{static.joinpath(name).read_text(encoding="utf-8")}</script>'
        for name in ("marked.umd.js", "markdown.js")
    )
    return scripts + """<script>
for (const body of document.querySelectorAll('.answer-markdown')) {
  body.replaceChildren(RepoMarkdown.render(body.textContent));
}
for (const link of document.querySelectorAll('a.citation')) {
  link.addEventListener('click', () => {
    const source = document.getElementById(link.hash.slice(1));
    if (source) source.open = true;
  });
}
</script>"""


def render_report(answers, result):
    cards = []
    for index, citation in enumerate(result["citations"]):
        source = answers.preview(result["turn_id"], index)
        label = citation_label(citation)
        lines = "".join(
            f"{source['start_line'] + offset}  {line}"
            for offset, line in enumerate(source_lines(source["text"]))
        )
        link = (
            f'<a href="{escape(source["source_url"])}">打开固定版本源码</a>'
            if source["source_url"]
            else ""
        )
        state = " · 截断片段" if source["truncated"] else ""
        cards.append(
            f'<details class="source-card" id="{escape(citation["evidence_id"])}">'
            f"<summary>{escape(citation['evidence_id'])} · {escape(label)}{state}</summary>"
            f"<p>{escape(citation['commit'])}</p>"
            f"<pre>{escape(lines)}</pre>{link}</details>"
        )
    return (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>RepoAgent 回答与源码引用</title>"
        "<style>body{font:16px system-ui;margin:2rem auto;max-width:52rem;padding:0 1rem}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f5f7;padding:1rem}"
        "details{border:1px solid #c8ccd2;border-radius:.5rem;padding:.8rem;margin:.6rem 0}"
        "summary{cursor:pointer;font-weight:600}"
        ".answer-section{margin-bottom:1.25rem}.markdown-body>:last-child{margin-bottom:0}"
        ".citation-footer{font-size:.875rem;margin-top:.45rem;overflow-wrap:anywhere}"
        ".table-scroll{overflow-x:auto}td,th{padding:.3rem .7rem;text-align:left}</style>"
        f"<main><h1>回答</h1>{render_body(result)}<h2>源码引用</h2>"
        f"{''.join(cards) or '<p>当前回答没有源码引用。</p>'}</main>{markdown_scripts()}</html>"
    )
