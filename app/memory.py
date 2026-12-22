# -*- coding: utf-8 -*-
"""
Mémoire conversationnelle persistante pour Proust.

Chaque session est un fichier JSON dans sessions/ :
  - l'historique des échanges
  - les faits confiés par l'interlocuteur (prénom, âge, ville, goûts...)

La mémoire est injectée dans le prompt à chaque tour, et les questions
du type « quel est mon prénom ? » reçoivent une réponse garantie.
"""

from __future__ import annotations

import json
import re
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent          # ...\Proust_AI\app
PROJECT_ROOT = BASE_DIR.parent
SESSIONS_DIR = PROJECT_ROOT / "data" / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

MAX_MESSAGES = 60          # on garde tout, mais le prompt n'en prend que 10
MAX_FACT_VALUE = 120


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def _clean_value(value: str) -> str:
    value = re.sub(r"\s+", " ", value).strip(" .,;:!?\"'")
    return value[:MAX_FACT_VALUE]


# ---------------------------------------------------------------------------
# Extraction de faits
# ---------------------------------------------------------------------------
_NAME = re.compile(
    r"(?:je m'appelle|je me nomme|mon prenom est|mon nom est|"
    r"appelez[- ]moi|on m'appelle)\s+([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’\-]{1,30})",
    re.I,
)
_AGE = re.compile(r"\bj'ai\s+(\d{1,3})\s+ans\b", re.I)
_CITY = re.compile(
    r"(?:j'habite|je vis|je reside|je réside|je suis ne|je suis né)\s+"
    r"(?:a|à|en|au|aux|dans)\s+([A-Za-zÀ-ÿ'’\- ]{2,40})",
    re.I,
)
_JOB = re.compile(
    r"\bje (?:suis|travaille comme|exerce comme)\s+"
    r"(étudiant|etudiant|professeur|enseignant|medecin|médecin|ingenieur|ingénieur|"
    r"avocat|ecrivain|écrivain|artiste|musicien|peintre|acteur|actrice|"
    r"journaliste|philosophe|chercheur|infirmier|infirmiere|infirmière|"
    r"architecte|photographe|libraire|editeur|éditeur|commercant|commerçant|"
    r"developpeur|développeur|programmeur|comptable|banquier|notaire|"
    r"prof|etudiant|étudiant)\b",
    re.I,
)
_LIKE = re.compile(r"\bj'aime\s+([^.!?\n]{2,60})", re.I)
_DISLIKE = re.compile(r"\bje n'aime pas\s+([^.!?\n]{2,60})", re.I)
_REMEMBER = re.compile(
    r"(?:souviens[- ]toi (?:que|de)|retiens (?:que|bien que)|n'oublie pas que)\s+"
    r"([^.!?\n]{3,160})",
    re.I,
)


def extract_facts(text: str, facts: dict[str, Any]) -> dict[str, Any]:
    """Met à jour le dictionnaire de faits à partir d'une phrase utilisateur."""
    plain = _norm(text)
    updates: dict[str, Any] = {}

    m = _NAME.search(text) or _NAME.search(plain)
    if m:
        name = m.group(1).strip().capitalize()
        if name.lower() not in {"proust", "marcel", "vous", "moi", "lui"}:
            updates["name"] = name

    m = _AGE.search(plain)
    if m:
        updates["age"] = m.group(1)

    m = _CITY.search(text) or _CITY.search(plain)
    if m:
        city = _clean_value(m.group(1))
        city = re.split(r"\b(?:depuis|avec|pour|mais|et)\b", city, flags=re.I)[0]
        if city:
            updates["city"] = city.strip().capitalize()

    m = _JOB.search(plain)
    if m:
        updates["job"] = m.group(1).capitalize()

    m = _LIKE.search(text)
    if m:
        val = _clean_value(m.group(1))
        likes = list(facts.get("likes", []))
        if val and val not in likes:
            likes.append(val)
        updates["likes"] = likes[-8:]

    m = _DISLIKE.search(text)
    if m:
        val = _clean_value(m.group(1))
        dislikes = list(facts.get("dislikes", []))
        if val and val not in dislikes:
            dislikes.append(val)
        updates["dislikes"] = dislikes[-8:]

    m = _REMEMBER.search(text)
    if m:
        note = _clean_value(m.group(1))
        notes = list(facts.get("notes", []))
        if note and note not in notes:
            notes.append(note)
        updates["notes"] = notes[-12:]

    if updates:
        facts.update(updates)
    return facts


def _fact_lines(facts: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    if facts.get("name"):
        lines.append(f"L'interlocuteur s'appelle {facts['name']}.")
    if facts.get("age"):
        lines.append(f"L'interlocuteur a {facts['age']} ans.")
    if facts.get("city"):
        lines.append(f"L'interlocuteur habite à {facts['city']}.")
    if facts.get("job"):
        lines.append(f"L'interlocuteur est {facts['job'].lower()}.")
    if facts.get("likes"):
        lines.append("L'interlocuteur aime : " + ", ".join(facts["likes"]) + ".")
    if facts.get("dislikes"):
        lines.append("L'interlocuteur n'aime pas : " + ", ".join(facts["dislikes"]) + ".")
    for note in facts.get("notes", []):
        lines.append(f"À retenir : {note}.")
    return lines


def memory_block(session: "Session") -> str:
    lines = _fact_lines(session.facts)
    if not lines:
        return ""
    return (
        "MÉMOIRE DE LA CONVERSATION (tu t'en souviens, tu ne le récites pas) :\n"
        + "\n".join(f"- {line}" for line in lines)
    )


def memory_hint(user_text: str, facts: dict[str, Any]) -> str:
    """Réponse garantie aux questions de mémoire explicites."""
    q = _norm(user_text)
    asks_name = any(
        p in q for p in (
            "quel est mon prenom", "comment je m'appelle", "comment m'appelle",
            "tu te souviens de mon prenom", "mon prenom", "je m'appelle comment",
            "tu sais mon prenom", "qui suis-je", "qui je suis",
        )
    )
    asks_age = any(p in q for p in ("quel age", "mon age", "j'ai quel age"))
    asks_city = any(p in q for p in ("ou j'habite", "ou est-ce que j'habite", "ma ville"))
    if asks_name and facts.get("name"):
        return (
            f"L'interlocuteur te demande son prénom. Tu te souviens : c'est "
            f"{facts['name']}. Réponds-lui naturellement, en une phrase, "
            f"comme « Vous m'avez dit vous appeler {facts['name']}. »"
        )
    if asks_age and facts.get("age"):
        return (
            f"L'interlocuteur te demande son âge. Tu te souviens : il a "
            f"{facts['age']} ans. Réponds-lui naturellement."
        )
    if asks_city and facts.get("city"):
        return (
            f"L'interlocuteur te demande où il habite. Tu te souviens : "
            f"à {facts['city']}. Réponds-lui naturellement."
        )
    return ""


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
class Session:
    def __init__(self, data: dict[str, Any]):
        self.data = data

    @property
    def id(self) -> str:
        return self.data["id"]

    @property
    def facts(self) -> dict[str, Any]:
        return self.data.setdefault("facts", {})

    @property
    def messages(self) -> list[dict[str, Any]]:
        return self.data.setdefault("messages", [])

    def add_turn(self, user: str, assistant: str) -> None:
        now = time.time()
        self.messages.append({"role": "user", "content": user, "ts": now})
        if assistant.strip():
            self.messages.append({"role": "assistant", "content": assistant, "ts": now})
        extract_facts(user, self.facts)
        if len(self.messages) > MAX_MESSAGES:
            self.data["messages"] = self.messages[-MAX_MESSAGES:]
        self.data["updated"] = now

    def recent(self, n_turns: int = 6) -> list[dict[str, Any]]:
        return self.messages[-n_turns * 2:]

    def pop_turn(self) -> Optional[str]:
        """Retire le dernier échange (question + réponse). Rend la question."""
        text: Optional[str] = None
        if self.messages and self.messages[-1]["role"] == "assistant":
            self.messages.pop()
        if self.messages and self.messages[-1]["role"] == "user":
            text = self.messages.pop().get("content", "")
        self.data["updated"] = time.time()
        return text

    def to_public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created": self.data.get("created"),
            "updated": self.data.get("updated"),
            "facts": self.facts,
            "messages": self.messages,
        }


class SessionStore:
    def __init__(self, directory: Path = SESSIONS_DIR) -> None:
        self.dir = directory
        self.dir.mkdir(exist_ok=True)
        self.lock = threading.Lock()

    def _path(self, session_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)[:80]
        return self.dir / f"{safe}.json"

    def get(self, session_id: Optional[str]) -> Session:
        session_id = session_id or uuid.uuid4().hex[:16]
        path = self._path(session_id)
        with self.lock:
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
            else:
                data = {}
            data.setdefault("id", session_id)
            data.setdefault("created", time.time())
            data.setdefault("updated", time.time())
            data.setdefault("facts", {})
            data.setdefault("messages", [])
            return Session(data)

    def save(self, session: Session) -> None:
        with self.lock:
            path = self._path(session.id)
            path.write_text(
                json.dumps(session.data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def reset(self, session_id: str) -> Session:
        path = self._path(session_id)
        with self.lock:
            if path.exists():
                path.unlink()
        return self.get(session_id)

    def list(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.dir.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out.append({
                    "id": d.get("id", p.stem),
                    "updated": d.get("updated"),
                    "facts": d.get("facts", {}),
                    "turns": len(d.get("messages", [])) // 2,
                })
            except Exception:
                continue
        return out
