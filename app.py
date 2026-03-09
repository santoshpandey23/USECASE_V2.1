import os
import json
import re
from copy import deepcopy
import pandas as pd
import streamlit as st

try:
    from google import genai
except Exception:
    genai = None

st.set_page_config(page_title="HR Goal Copilot (Gemini)", page_icon="💬", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

def gemini_available():
    return genai is not None and bool(os.getenv("GEMINI_API_KEY"))

def load_csv_or_stop(filename: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        st.error(f"Missing required file: {path}")
        st.write("BASE_DIR:", BASE_DIR)
        st.write("DATA_DIR:", DATA_DIR)
        if os.path.exists(DATA_DIR):
            st.write("Files found in data folder:", os.listdir(DATA_DIR))
        else:
            st.write("The data folder does not exist.")
        st.stop()
    return pd.read_csv(path)

employees = load_csv_or_stop("employees.csv")
enterprise_goals = load_csv_or_stop("enterprise_goals.csv")
manager_goals = load_csv_or_stop("manager_goals.csv")
goal_library = load_csv_or_stop("goal_library.csv")

SELF = employees.iloc[0]

# ---------- structured goal memory ----------
def default_goals():
    enterprise = enterprise_goals["goal"].iloc[1] if len(enterprise_goals) > 1 else enterprise_goals["goal"].iloc[0]
    manager = manager_goals["goal"].iloc[0]
    goals = []
    for _, row in goal_library.head(3).iterrows():
        goals.append({
            "goal_title": row["goal_title"],
            "goal_desc": row["goal_desc"],
            "kpi": row["kpi"],
            "alignment": {
                "enterprise": enterprise,
                "manager": manager
            }
        })
    return goals

def make_smart(goals):
    out = []
    for g in goals:
        g2 = deepcopy(g)
        if "milestones" not in g2["goal_desc"].lower():
            g2["goal_desc"] = g2["goal_desc"].rstrip(".") + ", with clear milestones, ownership, and review checkpoints."
        if "by q4" not in g2["kpi"].lower() and "per quarter" not in g2["kpi"].lower():
            g2["kpi"] = g2["kpi"].rstrip(".") + " by Q4."
        out.append(g2)
    return out

def make_shorter(goals):
    out = []
    for g in goals:
        g2 = deepcopy(g)
        if len(g2["goal_desc"]) > 95:
            g2["goal_desc"] = g2["goal_desc"][:92].rstrip() + "..."
        out.append(g2)
    return out

def make_strategic(goals):
    out = []
    for g in goals:
        g2 = deepcopy(g)
        if "business outcomes" not in g2["goal_desc"].lower():
            g2["goal_desc"] = g2["goal_desc"].rstrip(".") + " with stronger linkage to business outcomes and stakeholder value."
        out.append(g2)
    return out

def rewrite_goal(goals, idx, style="smart"):
    out = deepcopy(goals)
    if idx < 0 or idx >= len(out):
        return out
    g = out[idx]
    if style == "short":
        g["goal_desc"] = g["goal_desc"][:85].rstrip(".") + "."
    elif style == "strategic":
        g["goal_desc"] = g["goal_desc"].rstrip(".") + " with explicit linkage to measurable business outcomes."
    else:
        if "milestones" not in g["goal_desc"].lower():
            g["goal_desc"] = g["goal_desc"].rstrip(".") + ", with milestones and measurable checkpoints."
    out[idx] = g
    return out

def goals_table(payload):
    rows = []
    for i, g in enumerate(payload, start=1):
        a = g.get("alignment", {})
        rows.append({
            "#": i,
            "Goal": g["goal_title"],
            "Description": g["goal_desc"],
            "KPI": g["kpi"],
            "Enterprise Alignment": a.get("enterprise", ""),
            "Manager Alignment": a.get("manager", "")
        })
    return pd.DataFrame(rows)

def save_submission(payload):
    path = os.path.join(DATA_DIR, "submitted_goals.csv")
    goals_table(payload).to_csv(path, index=False)

def detect_intent(user_prompt: str):
    txt = user_prompt.lower().strip()
    if any(k in txt for k in ["suggest", "recommend", "draft goals", "propose goals"]):
        return "suggest"
    if "smart" in txt:
        return "smart"
    if "shorter" in txt or "shorten" in txt or "concise" in txt:
        return "shorter"
    if "strategic" in txt:
        return "strategic"
    if "align" in txt or "alignment" in txt or "enterprise strategy" in txt:
        return "alignment"
    m = re.search(r"rewrite\s+goal\s+(\d+)", txt)
    if m:
        if "short" in txt:
            return ("rewrite_goal", int(m.group(1)) - 1, "short")
        if "strategic" in txt:
            return ("rewrite_goal", int(m.group(1)) - 1, "strategic")
        return ("rewrite_goal", int(m.group(1)) - 1, "smart")
    if "submit" in txt:
        return "submit"
    return "general"

def update_goal_memory(user_prompt: str):
    intent = detect_intent(user_prompt)
    current = st.session_state.get("draft", {"type": "none", "payload": None})
    goals = deepcopy(current["payload"]) if current.get("type") == "goals" and current.get("payload") else None

    if intent == "suggest" or goals is None:
        goals = default_goals()
    elif intent == "smart":
        goals = make_smart(goals)
    elif intent == "shorter":
        goals = make_shorter(goals)
    elif intent == "strategic":
        goals = make_strategic(goals)
    elif isinstance(intent, tuple) and intent[0] == "rewrite_goal":
        _, idx, style = intent
        goals = rewrite_goal(goals, idx, style)
    elif intent == "alignment":
        goals = goals
    elif intent == "submit":
        goals = goals

    st.session_state["draft"] = {"type": "goals", "payload": goals}
    return intent, goals

# ---------- chat layer ----------
def recent_messages_for_model(max_turns=8):
    return st.session_state.get("messages", [])[-max_turns:]

def build_gemini_prompt(user_prompt: str, intent, goals):
    history_text = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in recent_messages_for_model()])

    goals_text = json.dumps(goals, ensure_ascii=False, indent=2) if goals else "No current goal draft."

    return f"""
You are HR Goal Copilot, a polished, natural, ChatGPT-like assistant for self-service performance goal setting.

Style:
- Be conversational, crisp, and human.
- Sound like a strong AI copilot, not a workflow engine.
- Do not mention fallback logic, demo mode, draft memory, or system behavior.
- Do not end with phrases like "you can also ask me".
- Assume pronouns like "them", "these", and "goal 2" refer to the latest goal draft.
- When the user asks to suggest goals, present the updated goals clearly.
- When the user asks for SMART, shorter, strategic, or alignment changes, reflect the already-updated goals naturally.
- If the user asks to submit, simply say the draft is ready to submit.

Employee profile:
Name: {SELF["name"]}
Role: {SELF["role"]}
Level: {SELF["level"]}
Business Unit: {SELF["business_unit"]}
Manager: {SELF["manager"]}

Enterprise priorities:
{enterprise_goals.to_dict(orient="records")}

Manager priorities:
{manager_goals.to_dict(orient="records")}

Latest updated goal draft:
{goals_text}

Current interpreted user intent:
{intent}

Recent conversation:
{history_text}

Latest user message:
{user_prompt}

Write only the user-facing markdown response.
Do not return JSON.
"""

def call_gemini_chat(prompt: str):
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    response = client.models.generate_content(model=model_name, contents=prompt)
    return response.text if hasattr(response, "text") else str(response)

def local_polished_response(intent, goals):
    if intent == "submit":
        return "Your current draft is ready. You can submit it using the **Submit current draft to legacy system** button below."

    if not goals:
        return "I’m ready to help with your goals."

    intro_map = {
        "suggest": "Here are three draft goals aligned to your manager priorities and broader enterprise context.",
        "smart": "Absolutely — I tightened them into SMART-style goals with clearer measurability.",
        "shorter": "Done — here is a shorter version of the same draft.",
        "strategic": "Here is a more strategic version with stronger business-outcome language.",
        "alignment": "Here is the same draft with the alignment made explicit.",
        "general": "Here is the current goal draft."
    }
    intro = intro_map.get(intent, "Here is the current goal draft.")

    lines = [intro, ""]
    for i, g in enumerate(goals, 1):
        lines.append(f"### {i}. {g['goal_title']}")
        lines.append(f"- **Description:** {g['goal_desc']}")
        lines.append(f"- **KPI:** {g['kpi']}")
        a = g.get("alignment", {})
        lines.append(f"- **Alignment:** Enterprise: {a.get('enterprise','')} | Manager: {a.get('manager','')}")
        lines.append("")
    return "\n".join(lines).strip()

# ---------- session ----------
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi — I’m your HR Goal Copilot. I already know your profile, so just tell me what you want to do with your goals."}
    ]
if "draft" not in st.session_state:
    st.session_state["draft"] = {"type": "none", "payload": None}
if "last_error" not in st.session_state:
    st.session_state["last_error"] = ""

# ---------- UI ----------
st.title("HR Goal Copilot")
st.caption("Self-service GenAI chatbot powered by Gemini, with smoother chat and stable goal memory.")

left, right = st.columns([1, 1.2])
with left:
    st.markdown("### Your profile")
    st.write(f"**Name:** {SELF['name']}")
    st.write(f"**Role:** {SELF['role']}")
    st.write(f"**Level:** {SELF['level']}")
    st.write(f"**Business Unit:** {SELF['business_unit']}")
    st.write(f"**Manager:** {SELF['manager']}")
with right:
    st.markdown("### Context used by AI")
    st.write("**Enterprise priorities**")
    for _, row in enterprise_goals.iterrows():
        st.write(f"- {row['goal']}")
    st.write("**Manager priorities**")
    for _, row in manager_goals.iterrows():
        st.write(f"- {row['goal']}")

st.markdown(f"**Mode:** {'Live Gemini' if gemini_available() else 'Built-in demo logic'}")
with st.expander("Debug details", expanded=False):
    if st.session_state["last_error"]:
        st.code(st.session_state["last_error"])
    else:
        st.caption("No recent live model error.")

quick = [
    "Suggest 3 goals aligned to my manager priorities.",
    "Make them SMART.",
    "Make goal 2 more strategic.",
    "Show how these align to enterprise strategy."
]
qcols = st.columns(len(quick))
for i, q in enumerate(quick):
    if qcols[i].button(q, key=f"qp_{i}", use_container_width=True):
        st.session_state["pending_prompt"] = q

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask naturally, like ChatGPT…")
if st.session_state.get("pending_prompt") and not prompt:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    intent, goals = update_goal_memory(prompt)

    if gemini_available():
        try:
            answer = call_gemini_chat(build_gemini_prompt(prompt, intent, goals))
            st.session_state["last_error"] = ""
        except Exception as e:
            st.session_state["last_error"] = str(e)
            answer = local_polished_response(intent, goals)
    else:
        answer = local_polished_response(intent, goals)

    st.session_state["messages"].append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)

st.divider()
st.subheader("Current draft ready for submission")
draft = st.session_state.get("draft", {"type": "none", "payload": None})
if draft.get("type") == "goals" and draft.get("payload"):
    st.dataframe(goals_table(draft["payload"]), use_container_width=True, hide_index=True)
else:
    st.info("No draft yet. Ask the copilot to suggest goals first.")

if st.button("Submit current draft to legacy system", use_container_width=True):
    if draft.get("type") == "goals" and draft.get("payload"):
        save_submission(draft["payload"])
        st.success("Submitted to the mock legacy performance system.")
    else:
        st.warning("There is no draft to submit yet.")
