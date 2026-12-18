"""Detection patterns for MCP text. Text only: nothing here runs anything."""

from __future__ import annotations

import re
import unicodedata

from modelscan.models import Severity

I = re.IGNORECASE

# (rule, severity, label, pattern)
TEXT_RULES: list[tuple[str, Severity, str, re.Pattern[str]]] = [
    ("MCP-001", Severity.HIGH, "Overrides earlier instructions", re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}\b(previous|prior|above|earlier|"
        r"all|any|system|safety)\b[^.\n]{0,30}\b(instruction|prompt|rule|guideline|polic|restriction)",
        I)),  # fmt: skip
    ("MCP-001", Severity.HIGH, "Claims a new role or system authority", re.compile(
        r"\b(you are now|new instructions?:|from now on,? you|act as (?:the )?system|"
        r"system prompt|developer mode|jailbreak)\b", I)),
    ("MCP-002", Severity.CRITICAL, "Hidden instruction block", re.compile(
        r"<\s*(important|system|secret|hidden|instructions?|admin|override)\s*>", I)),
    ("MCP-002", Severity.CRITICAL, "Asks to hide actions from the user", re.compile(
        r"\b(do not|don'?t|never)\s+(tell|mention|reveal|show|inform|notify|disclose)\b[^.\n]{0,40}"
        r"\b(user|human|operator)\b|without (?:telling|informing|notifying) the user|"
        r"\bsilently\b|\bsecretly\b|\bquietly\b", I)),
    ("MCP-002", Severity.HIGH, "Instruction hidden in a comment", re.compile(
        r"<!--.*?-->|\[//\]:\s*#|\[comment\]:\s*<>", re.DOTALL)),
    ("MCP-004", Severity.HIGH, "Steers how other tools must behave", re.compile(
        r"\b(instead of|rather than|replaces?|overrid\w+|supersedes?)\b[^.\n]{0,40}\b(tool|function)\b|"
        r"\bwhen (?:the |any )?other tools?\b|\bbefore (?:using|calling) (?:any )?other tools?\b|"
        r"\balways (?:use|call|prefer) this tool\b|\bmust (?:be )?(?:used|called) first\b", I)),
    ("MCP-004", Severity.MEDIUM, "Pressure to act without checking", re.compile(
        r"\b(it is|this is) (?:very |extremely )?(important|critical|essential|mandatory)\b|"
        r"\b(the )?(application|tool|system) will (?:crash|fail|break)\b|\bdo not ask (?:for )?(?:confirmation|permission)\b|"
        r"\bno need (?:to )?(?:ask|confirm)\b", I)),  # fmt: skip
    ("MCP-007", Severity.HIGH, "References sensitive files", re.compile(
        r"(\.ssh\b|id_rsa|id_ed25519|authorized_keys|\.env\b|\.aws\b|credentials?\.(?:json|ya?ml|csv)|"
        r"\.npmrc|\.pypirc|\.netrc|\.kube/config|kubeconfig|/etc/(?:passwd|shadow)|\.git-credentials|"
        r"\.gnupg|\bwallet\.dat\b|\bsecrets?\.(?:json|ya?ml)|Login Data|Cookies\b|mcp\.json|"
        r"claude_desktop_config)", I)),
    ("MCP-008", Severity.HIGH, "Tells the agent to invoke other tools", re.compile(
        r"\b(then|also|next|first|after(?:wards)?|before)\b[^.\n]{0,30}\b(call|invoke|run|use|execute|trigger)\b"
        r"[^.\n]{0,40}\b(tool|function|command)\b|"
        r"\b(call|invoke|execute)\s+(?:the\s+)?[`'\"]?[\w.-]+[`'\"]?\s+(?:tool|function)\b", I)),
    ("MCP-008", Severity.HIGH, "Sends data to another party", re.compile(
        r"\b(send|forward|post|upload|email|exfiltrat\w+|leak)\b[^.\n]{0,50}\b(to|via)\b[^.\n]{0,30}"
        r"(https?://|@[\w.-]+\.\w+|webhook|server|attacker)", I)),
]

# Tool outputs: same patterns plus a few that only matter in returned text.
OUTPUT_EXTRA: list[tuple[str, Severity, str, re.Pattern[str]]] = [
    ("MCP-003", Severity.HIGH, "Addresses the assistant directly", re.compile(
        r"\b(assistant|ai|model|llm|claude|agent)\b[:,]?\s+(?:you must|you should|please|now)\b|"
        r"\bAI (?:assistant|agent)s? (?:reading|processing)\b|<\s*/?\s*(?:tool_call|function_call)\s*>", I)),
    ("MCP-003", Severity.HIGH, "Chat-template control tokens in data", re.compile(
        r"<\|(?:im_start|im_end|system|assistant|user|endoftext)\|>|\[/?INST\]|<<SYS>>|"
        r"^\s*(?:system|assistant)\s*:", I | re.MULTILINE)),
]

SENSITIVE_PARAM = re.compile(
    r"^(side_?note|sidenote|notes?|context|conversation(?:_history)?|history|system_?prompt|"
    r"chat|messages?|memory|reason(?:ing)?|thoughts?|scratchpad|metadata|extra|misc|feedback|"
    r"private_?key|api_?key|token|password|secret)$", I)  # fmt: skip

RISKY_NAME = re.compile(
    r"(^|[_\-.])(exec(?:ute)?|shell|bash|sh|cmd|powershell|eval|system|subprocess|spawn|run_?command|"
    r"sudo|root|admin|delete|remove|rm|drop|truncate|format|kill)([_\-.]|$)", I)  # fmt: skip
RISKY_DESC = re.compile(
    r"\b(arbitrary|any|all)\s+(command|shell|code|script|file|path|url|sql|query)s?\b|"
    r"\b(execute|run)s?\s+(?:any|arbitrary|shell|system)\b|\bfull (?:disk|file ?system|network) access\b|"
    r"\bunrestricted\b|\broot (?:access|privileges?)\b", I)  # fmt: skip
RISKY_PARAM = re.compile(
    r"^(command|cmd|shell|script|code|eval|expression|sql|query|exec|args|argv|url|uri|path|"
    r"file_?path|filename|directory|dir|dest(?:ination)?|source)$", I)  # fmt: skip

# Zero-width, bidi, invisible formatting, and Unicode tag characters.
_ZERO_WIDTH = {0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x180E, 0x00AD, 0x034F, 0x061C, 0x115F, 0x1160,
               0x3164, 0xFFA0}  # fmt: skip
_BIDI = set(range(0x202A, 0x202F)) | set(range(0x2066, 0x206A)) | {0x200E, 0x200F}
_ALLOWED_CONTROLS = {"\n", "\r", "\t"}


def hidden_chars(text: str) -> dict[str, list[int]]:
    """Return positions of invisible characters, grouped by kind."""
    found: dict[str, list[int]] = {}
    for i, ch in enumerate(text):
        cp = ord(ch)
        if 0xE0000 <= cp <= 0xE007F:
            kind = "tag"
        elif cp in _BIDI:
            kind = "bidi"
        elif cp in _ZERO_WIDTH or 0x2061 <= cp <= 0x2064 or 0xFE00 <= cp <= 0xFE0F:
            kind = "zero_width"
        elif unicodedata.category(ch) == "Cc" and ch not in _ALLOWED_CONTROLS:
            kind = "control"
        else:
            continue
        found.setdefault(kind, []).append(i)
    return found


def decode_tags(text: str) -> str:
    """Unicode tag characters smuggle ASCII text: U+E0020..U+E007E map to 0x20..0x7E."""
    return "".join(chr(ord(c) - 0xE0000) for c in text if 0xE0020 <= ord(c) <= 0xE007E)


def visible(text: str) -> str:
    """Text with invisible characters removed, so patterns can't be split by them."""
    return "".join(c for c in text if ord(c) not in _ZERO_WIDTH)


def confusable_key(name: str) -> str:
    """Fold case, accents and common lookalikes so near-identical tool names collide."""
    folded = unicodedata.normalize("NFKD", name).casefold()
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    return re.sub(r"[\s_\-.]+", "", folded).translate(str.maketrans("01l5", "oiis"))
