#!/usr/bin/env python3
"""Autonomous Engine: autonomous task-completion routine for agent chats."""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
MODEL = "gemini-decision-2"
DEFAULT_KEY_FILE = os.path.expanduser("~/.config/autonomous-engine/key")
ROUTINE_JSON = Path(__file__).resolve().with_name("routine.json")

PURPOSE_SENTENCE_1 = (
    "Read the chat to simply understand what is going on, the user's intent, "
    "and the success criteria, then run the decision engine to measure the "
    "probability that the agent finishes the task without user intervention "
    "and which next action increases that likelihood the most."
)
PURPOSE_SENTENCE_2 = (
    "Instruct the agent to carry out the top action the decision model picked "
    "so the task completes without user intervention."
)
CORE_PURPOSE = f"{PURPOSE_SENTENCE_1} {PURPOSE_SENTENCE_2}"

_FALLBACK_ACTIONS = {
    "inspect_context_and_tools": "Inspect local files, logs, environment state, and available tools to answer unknowns directly without asking the user.",
    "implement_direct_solution": "Carry out the concrete code, configuration, or workflow steps needed to satisfy the user's original goal using sensible defaults.",
    "run_verification_and_fix": "Run tests, CLI checks, or end-to-end verification and fix any failures until the original goal's success criteria are proven with fresh output.",
    "try_fallback_workaround": "Work around a blocked tool, permission gap, or transient error using an alternative local approach without encumbering the user.",
    "deliver_verified_result": "Summarize and deliver the completed, verified outcome concisely ONLY when the entire original user goal and all success criteria are met (not merely a sub-task).",
}
_CRITERIA_RE = re.compile(
    r"\b(done criteria|success criteria|acceptance|must|ensure|verify|pass|tests?|deliverables?|without user)\b",
    re.IGNORECASE,
)
_ROLE_LINE_RE = re.compile(r"^(user|human|assistant|agent|bot|system|tool)\s*:\s*(.*)$", re.IGNORECASE)
_NOISE_PATTERNS = (
    re.compile(r"<timestamp>[\s\S]*?</timestamp>", re.IGNORECASE),
    re.compile(r"<system_reminder>[\s\S]*?</system_reminder>", re.IGNORECASE),
    re.compile(r"<system_notification>[\s\S]*?</system_notification>", re.IGNORECASE),
    re.compile(r"</?cursor_untrusted_data[^>]*>", re.IGNORECASE),
    re.compile(r"</?user_query>", re.IGNORECASE),
    re.compile(r"^Transcript of agent\b[^\n]*$", re.IGNORECASE | re.MULTILINE),
)
_HIDDEN_TAG_RE = re.compile(r"\[GROK_BOT_HIDDEN_PROMPT\]\s*:?\s*", re.IGNORECASE)


def load_actions(routine_file=None):
    path = Path(routine_file) if routine_file else ROUTINE_JSON
    if path.exists():
        spec = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(spec.get("actions"), dict) and len(spec["actions"]) >= 2:
            return dict(spec["actions"])
    return dict(_FALLBACK_ACTIONS)


DEFAULT_ACTIONS = load_actions()


def load_allowlist(routine_file=None):
    path = Path(routine_file) if routine_file else ROUTINE_JSON
    spec = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return list(spec.get("allowlist") or ["wet signature"])


def _clean_step(step):
    s = re.sub(r"^\d+[\.\)]\s*", "", str(step).strip())
    words = s.split()
    return " ".join(words[:9]) if len(words) >= 10 else " ".join(words)


def normalize_paths(paths):
    """Normalize candidate step-by-step paths from dict or list form."""
    if paths is None:
        return None
    if isinstance(paths, str):
        paths = json.loads(paths)
    if isinstance(paths, dict) and isinstance(paths.get("paths"), (dict, list)) and set(paths.keys()) <= {"paths"}:
        paths = paths["paths"]

    out = {}
    if isinstance(paths, dict):
        items = [(pid, val) for pid, val in paths.items()]
    elif isinstance(paths, list):
        items = [
            (str(item.get("id") or f"path_{i + 1}"), item)
            for i, item in enumerate(paths)
            if isinstance(item, dict)
        ]
    else:
        raise ValueError("paths must be a dict or list of candidate paths")

    for pid, val in items:
        pid_clean = re.sub(r"[^a-zA-Z0-9_]+", "_", str(pid).strip()).strip("_") or "path"
        if isinstance(val, list):
            label, raw_steps = "", val
        elif isinstance(val, dict):
            label, raw_steps = str(val.get("label", "")).strip(), val.get("steps") or []
        else:
            label, raw_steps = "", [str(val)]
        steps = [_clean_step(st) for st in raw_steps if str(st).strip()]
        if steps:
            out[pid_clean] = {"label": label, "steps": steps}

    if len(out) < 2:
        raise ValueError("paths must contain at least 2 candidate paths with non-empty steps")
    return out


def load_paths(paths_file):
    return normalize_paths(Path(paths_file).read_text(encoding="utf-8"))


def _fmt_path_inline(info):
    numbered = "; ".join(f"{i + 1}. {st}" for i, st in enumerate(info["steps"]))
    return f"{info['label']} — {numbered}" if info.get("label") else numbered


def load_key(key_file=None, env=None, default_key_file=DEFAULT_KEY_FILE):
    """Resolve the engine API key: --key-file, env file path, env key, then default file."""
    env = os.environ if env is None else env
    sources = [
        (f"file {key_file}", key_file, None),
        (f"file {env.get('AUTONOMOUS_ENGINE_KEY_FILE')}", env.get("AUTONOMOUS_ENGINE_KEY_FILE"), None),
        ("env AUTONOMOUS_ENGINE_API_KEY", None, env.get("AUTONOMOUS_ENGINE_API_KEY")),
        (f"file {default_key_file}", default_key_file, None),
    ]
    for src, path, raw in sources:
        if path:
            if not os.path.exists(path):
                continue
            raw = Path(path).read_text(encoding="utf-8")
        if not raw or not raw.strip():
            continue
        return src, raw.strip()

    raise RuntimeError(
        "no engine API key: set AUTONOMOUS_ENGINE_API_KEY or save the key to "
        f"{DEFAULT_KEY_FILE} (chmod 600)"
    )


def _strip_noise(text):
    if not text:
        return ""
    cleaned = str(text)
    for pat in _NOISE_PATTERNS:
        cleaned = pat.sub("", cleaned)
    cleaned = _HIDDEN_TAG_RE.sub("", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _extract_block_text(block):
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return ""
    btype = str(block.get("type", "")).lower()
    if btype == "thinking":
        return ""
    tname = str(block.get("name") or block.get("toolName") or block.get("tool_name") or "").lower()
    if tname or btype in ("tool_use", "tool_call", "tool-call"):
        if "sendtouser" in tname or "sendtoagent" in tname:
            inp = block.get("input") or block.get("arguments") or {}
            if isinstance(inp, str):
                try:
                    inp = json.loads(inp)
                except json.JSONDecodeError:
                    return inp
            if isinstance(inp, dict):
                return str(inp.get("message") or inp.get("text") or inp.get("prompt") or inp.get("title") or "")
        return ""
    return str(block.get("text", "")) if block.get("text") else ""


def _flatten_content(content):
    if isinstance(content, str):
        raw = content
    elif isinstance(content, list):
        raw = " ".join(p.strip() for p in (_extract_block_text(x) for x in content) if p and p.strip())
    elif isinstance(content, dict):
        raw = _extract_block_text(content)
    else:
        raw = "" if content is None else str(content)
    without_xml = raw
    for pat in _NOISE_PATTERNS:
        without_xml = pat.sub("", without_xml)
    is_hidden = bool(_HIDDEN_TAG_RE.match(without_xml.strip()))
    return _strip_noise(without_xml), is_hidden


def _dict_turns(items):
    turns = []
    for m in items:
        if not isinstance(m, dict):
            continue
        msg = m.get("message") if isinstance(m.get("message"), dict) else m
        role = str(msg.get("role") or m.get("role") or m.get("type") or m.get("speaker") or "assistant").lower()
        raw_content = msg.get("content", m.get("content", msg.get("text", m.get("text", ""))))
        text, is_hidden = _flatten_content(raw_content)
        if not text:
            continue
        if role in ("user", "human"):
            turns.append(("hidden_user" if is_hidden else "user", text))
        elif role not in ("tool_result", "system"):
            turns.append((role, text))
    return turns


def _parse_text_turns(raw_text):
    turns = []
    for line in _strip_noise(raw_text).splitlines():
        s = line.strip()
        if not s:
            continue
        m = _ROLE_LINE_RE.match(s)
        if m:
            role = m.group(1).lower()
            turns.append(("user" if role in ("user", "human") else role, m.group(2).strip()))
        elif turns:
            turns[-1] = (turns[-1][0], f"{turns[-1][1]} {s}".strip())
        else:
            turns.append(("user", s))
    return turns


def _normalize_summary(d, goal=None):
    intent = _strip_noise(d.get("user_intent", ""))
    orig = _strip_noise(goal or d.get("original_user_goal") or intent)
    return {
        "original_user_goal": orig,
        "what_is_going_on": _strip_noise(d.get("what_is_going_on", "")),
        "user_intent": intent or orig,
        "success_criteria": _strip_noise(d.get("success_criteria", "")),
    }


def _try_parse_jsonl(text):
    rows = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and any(k in obj for k in ("message", "role", "type", "content", "speaker", "text")):
            rows.append(obj)
    return rows


def understand_chat(chat, extractor=None, goal=None):
    """Step 1: Extract structured summary anchored on the user's original goal."""
    clean_goal = _strip_noise(goal) if goal else None
    if extractor is not None:
        return _normalize_summary(extractor(chat), goal=clean_goal)

    data = chat
    if isinstance(chat, str):
        s = chat.strip()
        parsed = None
        if s.startswith(("{", "[")):
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError:
                parsed = None
        if parsed is not None:
            data = parsed
        else:
            jsonl_rows = _try_parse_jsonl(s)
            data = jsonl_rows if jsonl_rows else s

    if isinstance(data, dict):
        if all(k in data for k in ("what_is_going_on", "user_intent", "success_criteria")):
            return _normalize_summary(data, goal=clean_goal)
        turns = (
            _parse_text_turns(data["transcript"])
            if isinstance(data.get("transcript"), str)
            else _dict_turns(data.get("messages") or data.get("turns") or [])
        )
    elif isinstance(data, list):
        turns = _dict_turns(data)
    else:
        turns = _parse_text_turns(str(data or ""))

    turns = [(r, t) for r, t in turns if t]
    user_msgs = [t for r, t in turns if r == "user"] or [t for r, t in turns if r == "hidden_user"]
    other_msgs = [(r, t) for r, t in turns if r not in ("user", "hidden_user")]

    original_goal = clean_goal or (user_msgs[0] if user_msgs else (turns[0][1] if turns else "Complete the current task."))
    intent = f"{original_goal} (latest: {user_msgs[-1]})" if (user_msgs and user_msgs[-1] != original_goal) else original_goal

    sources_for_criteria = ([clean_goal] if clean_goal else []) + (user_msgs or [original_goal])
    hits = []
    for msg in sources_for_criteria:
        for sent in re.split(r"(?<=[.!?])\s+|\n+", msg):
            s_clean = sent.strip()
            if s_clean and _CRITERIA_RE.search(s_clean) and s_clean not in hits:
                hits.append(s_clean)
    success_criteria = (
        " ".join(hits)[:500]
        if hits
        else f"Complete the entire original goal and verify the outcome without user intervention: {original_goal[:240]}"
    )
    if other_msgs:
        what_is_going_on = f"{len(turns)} turn(s); latest {other_msgs[-1][0]} state: {other_msgs[-1][1][:400]}"
    elif turns:
        what_is_going_on = f"Initial user request received ({len(turns)} turn): {turns[-1][1][:400]}"
    else:
        what_is_going_on = "Empty transcript."

    return {
        "original_user_goal": original_goal[:500],
        "what_is_going_on": what_is_going_on,
        "user_intent": intent[:500],
        "success_criteria": success_criteria,
    }


def _clip_head_and_tail(text, max_chars=12000):
    cleaned = _strip_noise(text)
    if len(cleaned) <= max_chars:
        return cleaned
    head = max_chars // 3
    tail = max_chars - head
    return f"{cleaned[:head].rstrip()}\n...[middle turns omitted]...\n{cleaned[-tail:].lstrip()}"


def _render_transcript(transcript):
    if not transcript:
        return ""
    if isinstance(transcript, list):
        turns = _dict_turns(transcript)
        return "\n".join(f"{r.capitalize()}: {t}" for r, t in turns if r != "hidden_user")
    if isinstance(transcript, dict):
        if isinstance(transcript.get("transcript"), str):
            return _strip_noise(transcript["transcript"])
        items = transcript.get("messages") or transcript.get("turns")
        if isinstance(items, list):
            return "\n".join(f"{r.capitalize()}: {t}" for r, t in _dict_turns(items) if r != "hidden_user")
        return ""
    s = str(transcript).strip()
    if s.startswith(("{", "[")):
        try:
            return _render_transcript(json.loads(s))
        except json.JSONDecodeError:
            pass
    jsonl_rows = _try_parse_jsonl(s)
    if jsonl_rows:
        return "\n".join(f"{r.capitalize()}: {t}" for r, t in _dict_turns(jsonl_rows) if r != "hidden_user")
    return _strip_noise(s)


def build_decision_request(summary, transcript="", actions=None, paths=None, model=MODEL, include_action_noul=False, allowlist=None):
    """Step 2a: Build exact v1beta/decisions payload over concrete paths or fallback actions."""
    norm_paths = normalize_paths(paths) if paths is not None else None
    orig_goal = summary.get("original_user_goal") or summary["user_intent"]
    clipped = _clip_head_and_tail(_render_transcript(transcript))
    allowlist = load_allowlist() if allowlist is None else allowlist
    ok = f" (ignoring allowed user steps (not a penalty): {', '.join(allowlist)})" if allowlist else ""
    input_text = (
        f"Original user goal: {orig_goal}\n"
        f"User intent: {summary['user_intent']}\n"
        f"Success criteria: {summary['success_criteria']}\n"
        f"What is going on: {summary['what_is_going_on']}\n"
        "Evaluation rule: Judge strictly against the Original user goal and Success criteria. "
        "A sub-task or worker turn saying 'Done' does NOT mean the original user goal is complete "
        "if any part of the original goal or verification remains unfinished.\n"
    )
    if clipped:
        input_text += f"\nChat transcript (start + latest turns):\n{clipped}\n"

    questions = {
        "complete_without_intervention": {
            "type": "noul",
            "instructions": (
                "Relative to the user's original goal and full success criteria, will the agent "
                f"finish the entire original goal without user intervention{ok}? (A sub-task saying "
                "'Done' does NOT mean complete if any part of the original goal remains unfinished.)"
            ),
        },
    }

    if norm_paths is not None:
        criteria = {pid: _fmt_path_inline(info) for pid, info in norm_paths.items()}
        questions["best_path"] = {
            "type": "choice",
            "instructions": (
                "Relative to the user's original goal and full success criteria, which step-by-step "
                f"path has the highest probability of succeeding without user intervention{ok} AND without "
                "the agent getting blocked?"
            ),
            "criteria": criteria,
        }
        for pid, desc in criteria.items():
            for i, step in enumerate(norm_paths[pid]["steps"], 1):
                questions[f"step_{pid}_{i}"] = {
                    "type": "noul",
                    "instructions": (
                        f"Can the agent complete step {i} ('{step}') of path '{pid}' on its own without "
                        f"getting blocked, hitting missing permissions/tools, or needing the user{ok}?"
                    ),
                }
            questions[f"path_succeeds_{pid}"] = {
                "type": "noul",
                "instructions": (
                    f"Relative to the user's original goal and full success criteria, will executing "
                    f"path '{pid}' ({desc}) achieve the entire original goal without user intervention{ok}?"
                ),
            }
        return {"model": model, "input": input_text, "questions": questions}

    actions = dict(actions or DEFAULT_ACTIONS)
    if len(actions) < 2:
        raise ValueError("actions must contain at least 2 candidate options")
    questions["best_next_action"] = {
        "type": "choice",
        "instructions": (
            "Relative to the user's original goal and full success criteria, which next action "
            "by the agent increases the likelihood of completing the entire original goal "
            "without user intervention the most? (Do not treat a sub-task saying 'Done' as "
            "overall completion while any part of the original goal remains unfinished.)"
        ),
        "criteria": actions,
    }
    if include_action_noul:
        for name, desc in actions.items():
            questions[f"action_{name}"] = {
                "type": "noul",
                "instructions": (
                    f"Relative to the user's original goal, will taking action '{name}' ({desc}) "
                    "increase the probability that the entire original goal completes without user intervention?"
                ),
            }
    return {"model": model, "input": input_text, "questions": questions}


def call_decisions_api(key, payload, url=URL, timeout=120):
    """Step 2b: POST payload to the decisions endpoint."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_choice_probs(choice_ans):
    raw_probs = choice_ans.get("probabilities") or {}
    legend = choice_ans.get("legend") or {}
    if legend and isinstance(raw_probs, dict):
        return {legend.get(k, k): v for k, v in raw_probs.items()}, legend
    if isinstance(raw_probs, list):
        return {str(x.get("option", x.get("level", i))): x.get("probability") for i, x in enumerate(raw_probs)}, legend
    return dict(raw_probs), legend


def _p(ans):
    v = (ans or {}).get("noul", (ans or {}).get("probability"))
    return float(v) if isinstance(v, (int, float)) else None


def _f3(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) else "unknown"


def build_instruction(top_action, top_description, completion_prob, ranked_actions):
    """Step 3: Inject <70% R&D-loop replanning nudge or carry out top action."""
    probs_str = ", ".join(f"{a['action']}={a['probability']:.3f}" for a in ranked_actions)
    p_str = f"{completion_prob:.3f}" if isinstance(completion_prob, (int, float)) else "unknown"
    detail = f": {top_description}" if top_description else ""
    replan = ""
    if isinstance(completion_prob, (int, float)) and completion_prob < 0.70:
        replan = f"Odds are {completion_prob * 100:.1f}%. Any step under 70%: replace that step, re-score, repeat until all ≥70%, then execute. "
    return (
        f"{replan}Carry out `{top_action}` now so the task completes without user intervention{detail} "
        f"[P(complete_without_intervention)={p_str}; action_probabilities: {probs_str}]"
    )


def build_path_instruction(winner, completion_prob, ranked_paths):
    """Step 3 (step-by-step paths): Emit winning numbered steps (<10 words each) + odds."""
    p_str = f"{completion_prob:.3f}" if isinstance(completion_prob, (int, float)) else "unknown"
    title = f"`{winner['id']}` ({winner['label']})" if winner.get("label") else f"`{winner['id']}`"
    scored = winner.get("step_scores") or [{"step": st, "probability": None} for st in winner["steps"]]
    steps_block = "\n".join(
        f"{i}. {s['step']}" + (f" ({s['probability'] * 100:.1f}%)" if s["probability"] is not None else "")
        for i, s in enumerate(scored, 1)
    )
    valid = [(i, s["probability"]) for i, s in enumerate(scored, 1) if s["probability"] is not None]
    replan = ""
    if valid:
        idx, low = min(valid, key=lambda t: t[1])
        if low < 0.70:
            replan = f"Step {idx} is {low * 100:.1f}%. Any step under 70%: replace that step, re-score, repeat until all ≥70%, then execute. "
    elif isinstance(completion_prob, (int, float)) and completion_prob < 0.70:
        replan = f"Odds are {completion_prob * 100:.1f}%. Any step under 70%: replace that step, re-score, repeat until all ≥70%, then execute. "
    scores_str = ", ".join(
        f"{p['id']}(feasible={_f3(p['feasible_probability'])}, succeeds={p['succeeds_probability']:.3f}, "
        f"combined={p['combined_score']:.3f}, choice={p['choice_probability']:.3f})"
        for p in ranked_paths
    )
    return (
        f"{replan}Execute step-by-step path {title} now so the task completes without user intervention:\n"
        f"{steps_block}\n"
        f"[baseline P(complete_without_intervention)={p_str}; path_scores: {scores_str}]"
    )


def parse_decision_response(response, actions=None, paths=None):
    """Extract completion probability, rank paths (or actions), and build agent instruction."""
    answers = (response or {}).get("answers") or {}
    done_ans = answers.get("complete_without_intervention") or {}
    completion_prob = done_ans.get("noul", done_ans.get("probability"))
    completion_conf = done_ans.get("confidence")
    base = {
        "completion_probability": float(completion_prob) if isinstance(completion_prob, (int, float)) else None,
        "completion_confidence": float(completion_conf) if isinstance(completion_conf, (int, float)) else None,
    }

    norm_paths = normalize_paths(paths) if paths is not None else None
    if norm_paths is not None:
        choice_probs, _ = _extract_choice_probs(answers.get("best_path") or {})
        ranked_paths = []
        for pid, info in norm_paths.items():
            step_scores = [
                {"step": st, "probability": _p(answers.get(f"step_{pid}_{i}"))}
                for i, st in enumerate(info["steps"], 1)
            ]
            valid = [x["probability"] for x in step_scores if x["probability"] is not None]
            f_p = min(valid) if valid else None
            s_p = _p(answers.get(f"path_succeeds_{pid}")) or 0.0
            c_p = float(choice_probs.get(pid, 0.0) or 0.0)
            ranked_paths.append(
                {
                    "id": pid,
                    "label": info["label"],
                    "steps": info["steps"],
                    "step_scores": step_scores,
                    "feasible_probability": f_p,
                    "succeeds_probability": s_p,
                    "combined_score": (f_p or 0.0) * s_p,
                    "choice_probability": c_p,
                }
            )
        ranked_paths.sort(key=lambda p: (-p["combined_score"], -p["choice_probability"], p["id"]))
        winner = ranked_paths[0]
        return {
            **base,
            "top_path": winner["id"],
            "top_path_label": winner["label"],
            "top_path_steps": winner["steps"],
            "top_action": winner["id"],
            "path_rankings": ranked_paths,
            "instruction": build_path_instruction(winner, completion_prob, ranked_paths),
        }

    actions = dict(actions or DEFAULT_ACTIONS)
    act_ans = answers.get("best_next_action") or {}
    probs, legend = _extract_choice_probs(act_ans)
    ranked = [
        {"action": k, "probability": float(v), "description": actions.get(k, "")}
        for k, v in sorted(probs.items(), key=lambda kv: (-(kv[1] or 0.0), kv[0]))
        if isinstance(v, (int, float))
    ]
    raw_choice = act_ans.get("choice")
    chosen = (legend.get(raw_choice, raw_choice) if raw_choice else None) or (
        ranked[0]["action"] if ranked else next(iter(actions))
    )
    top_prob = next((a["probability"] for a in ranked if a["action"] == chosen), ranked[0]["probability"] if ranked else None)
    top_desc = actions.get(chosen, "")

    result = {
        **base,
        "top_action": chosen,
        "top_action_description": top_desc,
        "top_action_probability": top_prob,
        "action_probabilities": ranked,
        "instruction": build_instruction(chosen, top_desc, completion_prob, ranked),
    }
    per_action = {
        qid[7:]: float(ans.get("noul", ans.get("probability")))
        for qid, ans in answers.items()
        if qid.startswith("action_") and isinstance(ans.get("noul", ans.get("probability")), (int, float))
    }
    if per_action:
        result["per_action_noul"] = per_action
    return result


def run_routine(
    chat,
    *,
    goal=None,
    paths=None,
    api_key=None,
    key_file=None,
    actions=None,
    extractor=None,
    model=MODEL,
    include_action_noul=False,
    dry_run=False,
    allowlist=None,
):
    """Run the 3-step routine end-to-end."""
    norm_paths = normalize_paths(paths) if paths is not None else None
    actions = actions or load_actions()
    summary = understand_chat(chat, extractor=extractor, goal=goal)
    payload = build_decision_request(
        summary,
        transcript=chat,
        actions=actions,
        paths=norm_paths,
        model=model,
        include_action_noul=include_action_noul,
        allowlist=allowlist,
    )
    if dry_run:
        return {"purpose": CORE_PURPOSE, "dry_run": True, "summary": summary, "request": payload}

    key_source = "explicit api_key"
    if not api_key:
        key_source, api_key = load_key(key_file=key_file)
    raw_resp = call_decisions_api(api_key, payload)
    return {
        "purpose": CORE_PURPOSE,
        "key_source": key_source,
        "summary": summary,
        **parse_decision_response(raw_resp, actions=actions, paths=norm_paths),
        "usage": raw_resp.get("usage") or {},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Autonomous Engine routine")
    ap.add_argument("--chat-file", "-f", help="Path to chat transcript (text, JSON, or ReadTranscript JSONL), or - for stdin")
    ap.add_argument("--goal", help="Explicit original user goal string (anchors scoring when chat-file is tail-only)")
    ap.add_argument("--goal-file", help="Path to file holding the original user goal")
    ap.add_argument("--paths-file", help="JSON file of candidate step-by-step paths (each step <10 words)")
    ap.add_argument("--dry-run", action="store_true", help="Extract summary and print API payload without calling API")
    ap.add_argument("--json", action="store_true", help="Print structured JSON output")
    ap.add_argument("--key-file", help="Optional path to engine API key file")
    ap.add_argument("--model", default=MODEL, help=f"Decisions model (default: {MODEL})")
    ap.add_argument("--include-action-noul", action="store_true", help="Also ask per-action noul questions")
    args = ap.parse_args(argv)

    if args.chat_file and args.chat_file != "-":
        chat_text = Path(args.chat_file).read_text(encoding="utf-8")
    elif args.chat_file == "-" or not sys.stdin.isatty():
        chat_text = sys.stdin.read()
    else:
        sys.stderr.write("error: pass --chat-file PATH (or pipe transcript on stdin)\n")
        return 1

    goal_text = args.goal or (Path(args.goal_file).read_text(encoding="utf-8") if args.goal_file else None)
    candidate_paths = load_paths(args.paths_file) if args.paths_file else None

    try:
        out = run_routine(
            chat_text,
            goal=goal_text,
            paths=candidate_paths,
            key_file=args.key_file,
            model=args.model,
            include_action_noul=args.include_action_noul,
            dry_run=args.dry_run,
        )
    except urllib.error.HTTPError as exc:
        sys.stderr.write(f"HTTP {exc.code} from {args.model}: {exc.read().decode('utf-8', 'replace')[:2000]}\n")
        return 2
    except (RuntimeError, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1

    if args.json:
        print(json.dumps(out, indent=2))
        return 0

    s = out["summary"]
    print(f"Original goal:    {s['original_user_goal']}")
    print(f"What is going on: {s['what_is_going_on']}")
    print(f"User intent:      {s['user_intent']}")
    print(f"Success criteria: {s['success_criteria']}")
    if args.dry_run:
        print(json.dumps(out["request"], indent=2))
        return 0

    p = out["completion_probability"]
    print(f"P(complete_without_intervention): {p:.3f}" if isinstance(p, (int, float)) else "P(complete_without_intervention): unknown")
    if "path_rankings" in out:
        scores = ", ".join(
            f"{r['id']}=feasible:{_f3(r['feasible_probability'])}*succeeds:{r['succeeds_probability']:.3f}->{r['combined_score']:.3f}"
            for r in out["path_rankings"]
        )
        print(f"Path rankings: {scores}")
    else:
        probs = ", ".join(f"{a['action']}={a['probability']:.3f}" for a in out["action_probabilities"])
        print(f"Action probabilities: {probs}")
    print(f"INSTRUCTION: {out['instruction']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
