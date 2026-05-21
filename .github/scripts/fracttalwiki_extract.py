from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError, field_validator


PROMPT_V = "v1.0.0"
GITHUB_MODELS_BASE = "https://models.inference.ai.azure.com"
DEFAULT_MODEL = "gpt-4o-mini"
MAX_DIFF_BYTES = 50 * 1024
MAX_AGENTS_BYTES = 4 * 1024


class _SourceRef(BaseModel):
    type: str
    repo: str
    path: str
    commit_sha: str
    line_start: int | None = None
    line_end: int | None = None
    jira_ticket: str | None = None


class _ExtractorNode(BaseModel):
    slug: str
    title: str
    node_type: str
    body_md: str
    snippet: str
    source_refs: list[_SourceRef] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)

    @field_validator("snippet")
    @classmethod
    def _snippet_len(cls, v: str) -> str:
        if len(v) > 600:
            raise ValueError(f"snippet too long: {len(v)} chars > 600")
        return v


class _ExtractorEdge(BaseModel):
    source_slug: str
    target_slug: str
    edge_type: str
    confidence: float
    label: str | None = None


class _ExtractorOutput(BaseModel):
    domain: str
    nodes: list[_ExtractorNode]
    edges: list[_ExtractorEdge]


def compute_source_fingerprint(commit_sha: str, file_paths: list[str]) -> str:
    sorted_csv = ",".join(sorted(file_paths))
    return hashlib.sha256(f"{commit_sha}:{sorted_csv}".encode("utf-8")).hexdigest()


def _run(cmd: list[str]) -> str:
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print(f"command failed: {' '.join(cmd)}", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        sys.exit(1)
    return result.stdout


def _git_changed_files(before: str, sha: str) -> list[str]:
    if not before or set(before) == {"0"}:
        return [f for f in _run(["git", "log", "-1", "--name-only", "--format=", sha]).splitlines() if f.strip()]
    return [f for f in _run(["git", "diff", "--name-only", before, sha]).splitlines() if f.strip()]


def _git_diff_text(before: str, sha: str) -> str:
    if not before or set(before) == {"0"}:
        text = _run(["git", "show", "--no-color", sha])
    else:
        text = _run(["git", "diff", "--no-color", before, sha])
    return text[:MAX_DIFF_BYTES]


def _read_agents_md() -> str:
    path = Path("AGENTS.md")
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")[:MAX_AGENTS_BYTES]


def _load_prompts() -> tuple[str, str]:
    system_prompt = (
        "You are a technical documentation extractor. When given source code "
        "artifacts, you produce ONLY a valid JSON object matching the schema "
        "provided. No prose, no markdown fences, no commentary. Return strictly "
        "the JSON object and nothing else."
    )
    user_template = (
        "<ARTIFACTS>\n"
        "## Repository\n{repo}: {commit_sha}\n\n"
        "## Changed Files\n{files_list}\n\n"
        "## Commit Title\n{pr_title}\n\n"
        "## Diff\n```diff\n{diff_text}\n```\n\n"
        "## AGENTS.md Scope\n{agents_md_scope}\n"
        "</ARTIFACTS>\n\n"
        "<INSTRUCTIONS>\n"
        "Extract the technical knowledge from the artifacts above and produce ONLY "
        "valid JSON matching this exact schema. Do not add text before or after the JSON.\n\n"
        "Schema:\n"
        "{{\n"
        "  \"domain\": \"{domain}\",\n"
        "  \"nodes\": [\n"
        "    {{\n"
        "      \"slug\": \"<url-safe>\",\n"
        "      \"title\": \"<concise>\",\n"
        "      \"node_type\": \"module|function|concept|decision|package\",\n"
        "      \"body_md\": \"<markdown>\",\n"
        "      \"snippet\": \"<≤600 chars>\",\n"
        "      \"source_refs\": [{{\"type\": \"code\", \"repo\": \"{repo}\", \"path\": \"...\", \"commit_sha\": \"{commit_sha}\", \"line_start\": null, \"line_end\": null, \"jira_ticket\": null}}],\n"
        "      \"metadata\": {{}}\n"
        "    }}\n"
        "  ],\n"
        "  \"edges\": [\n"
        "    {{\n"
        "      \"source_slug\": \"<slug>\",\n"
        "      \"target_slug\": \"<slug>\",\n"
        "      \"edge_type\": \"depends_on|implements|tested_by|deprecated_by|related_to|part_of\",\n"
        "      \"confidence\": <float 0-1>,\n"
        "      \"label\": \"<optional>\"\n"
        "    }}\n"
        "  ]\n"
        "}}\n\n"
        "Rules:\n"
        "- snippet MUST be ≤600 characters (≤150 tokens)\n"
        "- Every edge MUST include a confidence float between 0.0 and 1.0\n"
        "- edge_type MUST be one of: depends_on, implements, tested_by, deprecated_by, related_to, part_of\n"
        "- node_type MUST be one of: module, function, concept, decision, package\n"
        "- slug MUST be URL-safe (lowercase, hyphens, forward slashes for hierarchy)\n"
        "- Return ONLY the JSON object — no fences, no prose\n"
        "</INSTRUCTIONS>"
    )
    return system_prompt, user_template


def _extract_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    import re
    m = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    if m:
        return json.loads(m.group(1))
    m = re.search(r"\{[\s\S]+\}", text)
    if m:
        return json.loads(m.group(0))
    raise RuntimeError(f"no JSON found in model response: {text[:200]}")


def main() -> int:
    github_token = os.environ["GITHUB_TOKEN"]
    wiki_url = os.environ["WIKI_INGEST_URL"].rstrip("/")
    wiki_token = os.environ["WIKI_INGEST_TOKEN"]
    repo = os.environ["GITHUB_REPOSITORY"]
    sha = os.environ["GITHUB_SHA"]
    before = os.environ.get("GITHUB_EVENT_BEFORE", "")
    branch = os.environ.get("GITHUB_REF_NAME", "main")
    commit_message = os.environ.get("COMMIT_MESSAGE", "")
    model = os.environ.get("FRACTTALWIKI_MODEL", DEFAULT_MODEL)
    domain = os.environ.get("FRACTTALWIKI_DOMAIN", "fracttal-packages")

    files_changed = _git_changed_files(before, sha)
    if not files_changed:
        print("no files changed; nothing to ingest", file=sys.stderr)
        return 0

    diff_text = _git_diff_text(before, sha)
    agents_md_scope = _read_agents_md()
    source_fingerprint = compute_source_fingerprint(sha, files_changed)

    system_prompt, user_template = _load_prompts()
    user_prompt = user_template.format(
        repo=repo,
        commit_sha=sha,
        files_list="\n".join(f"- {p}" for p in files_changed),
        pr_title=commit_message.split("\n")[0] if commit_message else "",
        diff_text=diff_text,
        agents_md_scope=agents_md_scope,
        domain=domain,
    )

    client = OpenAI(base_url=GITHUB_MODELS_BASE, api_key=github_token)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=4000,
    )
    raw_text = response.choices[0].message.content or ""
    parsed = _extract_json(raw_text)

    try:
        extracted = _ExtractorOutput.model_validate(parsed)
    except ValidationError as ve:
        print("extractor output failed validation:", file=sys.stderr)
        print(ve.json(indent=2), file=sys.stderr)
        print("raw_text was:", file=sys.stderr)
        print(raw_text, file=sys.stderr)
        return 2

    payload = {
        "source_fingerprint": source_fingerprint,
        "domain": domain,
        "source_ref": {
            "commit_sha": sha,
            "repo": repo,
            "branch": branch,
            "files_changed": files_changed,
            "pr_title": commit_message.split("\n")[0] if commit_message else None,
            "pr_body": commit_message,
            "jira_refs": [],
            "diff_text": diff_text,
            "agents_md_scope": agents_md_scope,
        },
        "extracted": extracted.model_dump(),
        "extractor_model": model,
        "extractor_prompt_v": PROMPT_V,
    }

    with httpx.Client(timeout=30.0) as http:
        r = http.post(
            f"{wiki_url}/ingest/github-action",
            json=payload,
            headers={"Authorization": f"Bearer {wiki_token}"},
        )
    print(f"API response: {r.status_code}", file=sys.stderr)
    print(r.text, file=sys.stderr)
    if r.status_code not in (200, 202):
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
