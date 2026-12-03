"""One publication boundary for validated answers."""

from repoagent.execution.contracts import (
    Answer,
    Evidence,
    materialize_answer,
    origin_fields,
)


class CitationValidationError(ValueError):
    """位置/关联校验错误；仅暴露固定code，避免模型内容随异常泄露。"""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def validate_citations(answer: Answer, evidence: list[Evidence]) -> None:
    """检查answer中的结论ID和引用是否属于本次evidence。

    返回None表示机器可检查的位置/关联条件通过；失败抛CitationValidationError。
    不分析引用是否支持语义，也不自动修补或删除非法引用。
    """
    answer = materialize_answer(answer, evidence)
    by_id = {item.evidence_id: item for item in evidence}
    claims = {item.claim_id for item in answer.claims}
    if len(claims) != len(answer.claims):
        raise CitationValidationError("duplicate_claim_id")
    if not evidence and answer.claims:
        raise CitationValidationError("claims_without_source_evidence")
    covered = set()
    for citation in answer.citations:
        item = by_id.get(citation.evidence_id)
        if item is None:
            raise CitationValidationError("unknown_evidence_id")
        if origin_fields(citation) != origin_fields(item):
            raise CitationValidationError("citation_source_mismatch")
        if (citation.commit, citation.path, citation.repo_id, citation.snapshot_id) != (
            item.commit,
            item.path,
            item.repo_id,
            item.snapshot_id,
        ):
            raise CitationValidationError("citation_source_mismatch")
        if (
            not item.start_line
            <= citation.start_line
            <= citation.end_line
            <= item.end_line
        ):
            raise CitationValidationError("citation_range_outside_evidence")
        if not set(citation.claim_ids) <= claims:
            raise CitationValidationError("unknown_claim_id")
        covered.update(citation.claim_ids)
    if (answer.answer_status == "answered" and not claims) or covered != claims:
        raise CitationValidationError("answered_claims_without_citations")
