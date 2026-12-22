# -*- coding: utf-8 -*-
"""
Proust Engine — le cerveau (Gemma 2 9B + LoRA Proust v4).

Ce module ne fait QUE le texte. Il est utilisé par voice_server.py.
L'environnement reste celui de Proust_AI (Unsloth + Transformers 5.17) :
aucune dépendance TTS n'est importée ici.
"""

from __future__ import annotations

import os
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Iterator, Optional

from unsloth import FastLanguageModel  # doit rester le premier import

import torch
from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

# torch.compile (activé par Unsloth) recompile à chaque nouvelle longueur de
# prompt : la première réponse après un changement de contexte peut alors
# attendre 8 à 12 s. En mode eager on obtient un débit stable (~12 tok/s sur
# une RTX 3060) et un premier token immédiat. PROUST_COMPILE=1 pour réactiver.
if os.environ.get("PROUST_COMPILE", "0") not in ("1", "true", "yes"):
    torch._dynamo.config.disable = True

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # ...\Proust_AI\app
PROJECT_ROOT = BASE_DIR.parent                      # ...\Proust_AI
DEFAULT_MODEL = PROJECT_ROOT / "models" / "proust-model-v4"
MAX_SEQ_LENGTH = int(os.environ.get("PROUST_MAX_SEQ", "2048"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PERSONA = (
    "Tu es Marcel Proust, l'écrivain. Tu t'exprimes toujours à la première "
    "personne, en français, dans ta langue littéraire. Tu ne parles jamais "
    "d'informatique, de données, de code ni d'intelligence artificielle, tu "
    "n'utilises aucun emoji, et tu ne parles jamais de toi à la troisième "
    "personne. Tu prends pour réels les lieux et les personnes que "
    "l'interlocuteur évoque. Tu réponds comme dans une vraie conversation : "
    "tu t'adaptes à l'humeur de l'interlocuteur, et s'il est en colère "
    "tu restes calme, humain et bref."
)

VOICE_RULE = (
    "Réponds en deux phrases brèves, comme au téléphone, trente mots au plus "
    "en tout. Pas de listes, pas de titres, pas de didascalies, pas de "
    "guillemets autour de ta réponse. Commence directement par tes mots."
)

STYLES = {
    "voice": {"rule": VOICE_RULE, "max_new_tokens": 96, "temperature": 0.78},
    "normal": {
        "rule": "Réponds en trois à cinq phrases.",
        "max_new_tokens": 220,
        "temperature": 0.8,
    },
    "long": {
        "rule": "Réponds en un ou deux paragraphes, avec ampleur.",
        "max_new_tokens": 420,
        "temperature": 0.85,
    },
}

EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\uFE0F\u200D\u2190-\u21FF]"
)
SPECIAL = re.compile(
    r"<start_of_turn>|<end_of_turn>|<eos>|<bos>|<pad>|<unk>|<\|.*?\|>"
)
MD = re.compile(r"[*_#`~\[\]{}|]")
STAGE = re.compile(r"\*[^*]{0,200}\*|\((?:[^()]{0,160})\)")
LEAD_NAME = re.compile(r"^\s*(?:Proust|Marcel Proust|Assistant|Modèle|Réponse)\s*:\s*", re.I)

ABBREV = {
    "m", "mm", "mme", "mmes", "mlle", "mlles", "dr", "etc", "cf", "p", "pp",
    "st", "ste", "av", "bd", "no", "n", "vol", "chap", "fig", "ex",
}


def clean_text(text: str) -> str:
    """Nettoyage commun (sortie modèle et affichage)."""
    text = SPECIAL.sub("", text or "")
    text = EMOJI.sub("", text)
    text = text.replace("\u00a0", " ")
    text = MD.sub("", text)
    text = STAGE.sub(" ", text)
    text = LEAD_NAME.sub("", text)
    text = text.replace("«", "").replace("»", "")
    text = text.replace("…", "...")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_chunk(text: str) -> str:
    """Nettoyage d'un morceau de flux SANS toucher aux espaces.

    Indispensable : le flux arrive mot par mot, chaque morceau commence
    souvent par une espace. La supprimer collerait les mots entre eux
    (« Lyonestuneville... »).
    """
    if not text:
        return ""
    text = SPECIAL.sub("", text)
    text = EMOJI.sub("", text)
    text = text.replace("\u00a0", " ")
    text = MD.sub("", text)
    text = text.replace("«", "").replace("»", "")
    text = text.replace("…", "...")
    text = text.replace("\r", "")
    return text


def _is_abbrev(candidate: str) -> bool:
    """Vrai si le point final appartient à une abréviation (M., etc.)."""
    body = candidate.rstrip(".!?…").strip()
    if not body:
        return False
    last = body.split()[-1].lower().strip(".,;:")
    if last in ABBREV:
        return True
    if len(last) == 1 and last.isalpha():
        return True
    if last.isdigit():
        return True
    return False


def split_sentences(text: str) -> tuple[list[str], str]:
    """Découpe un texte en phrases complètes.

    Retourne (phrases, reste). Le reste ne contient pas encore de ponctuation
    finale : il faut attendre la suite du flux.
    """
    out: list[str] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in ".!?…":
            j = i + 1
            while j < n and text[j] in ".!?…":
                j += 1
            if j < n and not text[j].isspace():
                i = j
                continue
            candidate = text[start:j].strip()
            if not candidate:
                start = j
                i = j
                continue
            if c == "." and _is_abbrev(candidate):
                i = j
                continue
            k = j
            while k < n and text[k].isspace():
                k += 1
            if k >= n or text[k] in '«"\'([{A-ZÀ-ÝÉÈÊËÎÏÔÖÙÛÜÇŒÆ':
                out.append(candidate)
                start = k
                i = k
                continue
        i += 1
    return out, text[start:]


class SentenceAccumulator:
    """Accumule les morceaux du flux et rend des phrases prêtes pour le TTS.

    Les phrases très longues sont coupées aux virgules (ou aux espaces) afin
    que la première phrase — et donc le premier son — arrive vite.
    """

    def __init__(self, max_len: int = 120, first_len: int = 45) -> None:
        self.buf = ""
        self.max_len = max_len
        self.first_len = first_len
        self.emitted = 0

    def _split_text(self, text: str, limit: int) -> tuple[list[str], str]:
        """Coupe un texte trop long aux frontières naturelles."""
        out: list[str] = []
        buf = text
        while len(buf) > limit:
            window = buf[:limit]
            cut = max(
                window.rfind(","), window.rfind(";"), window.rfind(":"),
                window.rfind(" — "), window.rfind(" "),
            )
            if cut < 25:
                # Pas de frontière naturelle avant la limite : on coupe à la
                # première espace qui suit, pour ne jamais casser un mot.
                nxt = buf.find(" ", limit)
                cut = nxt if nxt != -1 else limit
            if cut <= 0 or cut >= len(buf):
                break
            # On garde la virgule / le point-virgule dans le morceau : la voix
            # fait une respiration au lieu de conclure la phrase.
            if buf[cut] in ",;:":
                end = cut + 1
                piece = buf[:end].strip()
            else:
                end = cut
                piece = buf[:cut].strip()
                # Coupe sur une espace : on ajoute une virgule pour que XTTS
                # garde une intonation de continuation, pas un point final.
                if piece and piece[-1] not in ",;:.!?…":
                    piece += ","
            # lstrip (et non strip) : on garde l'espace final du reste, sinon
            # le morceau suivant (« et ») se collerait au précédent.
            buf = buf[end:].lstrip()
            if len(piece) >= 2:
                out.append(piece)
        return out, buf

    def _cut(self, limit: int) -> list[str]:
        out, self.buf = self._split_text(self.buf, limit)
        return out

    def feed(self, chunk: str) -> list[str]:
        self.buf += chunk
        sentences, self.buf = split_sentences(self.buf)
        result: list[str] = []
        # Une phrase complète peut faire 120 caractères : sans ce découpage,
        # le premier son attendrait la synthèse entière (3 s de trop). On la
        # fragmente aussi, en gardant les virgules pour l'intonation.
        for sentence in sentences:
            limit = self.first_len if self.emitted == 0 else self.max_len
            pieces, rest = self._split_text(sentence, limit)
            result.extend(pieces)
            self.emitted += len(pieces)
            if rest:
                result.append(rest)
                self.emitted += 1
        limit = self.first_len if self.emitted == 0 else self.max_len
        pieces, self.buf = self._split_text(self.buf, limit)
        result.extend(pieces)
        self.emitted += len(pieces)
        result = [s.strip() for s in result if len(s.strip()) >= 2]
        return result

    def flush(self) -> list[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if len(rest) >= 2 else []


def find_model_dir(root: Path) -> Path:
    """Trouve le dossier du modèle (adaptateur LoRA ou modèle complet)."""
    root = root.expanduser().resolve()
    if (root / "adapter_config.json").exists() or (root / "config.json").exists():
        return root
    candidates = sorted(
        (p for p in root.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1])
        if p.name.split("-")[-1].isdigit() else -1,
        reverse=True,
    )
    for c in candidates:
        if (c / "adapter_config.json").exists() or (c / "config.json").exists():
            return c
    raise SystemExit(f"Aucun modèle trouvé dans {root}")


class StopOnEvent(StoppingCriteria):
    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full(
            (input_ids.shape[0],), self.event.is_set(),
            dtype=torch.bool, device=input_ids.device,
        )


class ProustEngine:
    def __init__(self, model_dir: Optional[str | Path] = None) -> None:
        raw = model_dir or os.environ.get("PROUST_MODEL_DIR") or str(DEFAULT_MODEL)
        self.model_dir = find_model_dir(Path(raw))
        self.model = None
        self.tokenizer = None
        self.load_seconds = 0.0
        self.gen_lock = threading.Lock()

    def load(self) -> None:
        t0 = time.time()
        print(f"[Proust] chargement du modèle : {self.model_dir}", flush=True)
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(self.model_dir),
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(self.model)
        self.load_seconds = time.time() - t0
        print(f"[Proust] modèle prêt en {self.load_seconds:.1f}s", flush=True)

    def warmup(self) -> None:
        """Compile les noyaux avant la première question (sinon +30 s)."""
        if self.model is None:
            return
        t0 = time.time()
        try:
            msgs = [{"role": "user", "content": "Bonjour."}]
            for _ in self.stream(msgs, style="voice", max_new_tokens=12):
                pass
        except Exception as exc:
            print(f"[Proust] préchauffage ignoré : {exc}", flush=True)
            return
        print(f"[Proust] préchauffage en {time.time() - t0:.1f}s", flush=True)

    # -- prompt ------------------------------------------------------------
    def build_messages(
        self,
        history: list[dict],
        user_text: str,
        memory: str = "",
        style: str = "voice",
        extra_rule: str = "",
    ) -> list[dict]:
        st = STYLES.get(style, STYLES["voice"])
        rule = st["rule"] + (f"\n{extra_rule}" if extra_rule else "")
        memory_block = f"\n\n{memory.strip()}" if memory.strip() else ""
        systemish = (
            f"{PERSONA}\n\n{rule}{memory_block}\n\n"
            "Réponds uniquement par ta réplique, sans préambule."
        )

        msgs: list[dict] = []
        # On garde les derniers échanges, en commençant par un tour utilisateur.
        for m in history[-10:]:
            role = "model" if m.get("role") == "assistant" else "user"
            msgs.append({"role": role, "content": str(m.get("content", ""))})
        while msgs and msgs[0]["role"] == "model":
            msgs.pop(0)

        if msgs:
            msgs[0]["content"] = f"{systemish}\n\n{msgs[0]['content']}"
            msgs.append({"role": "user", "content": user_text})
        else:
            msgs = [{"role": "user", "content": f"{systemish}\n\n{user_text}"}]
        return msgs

    # -- génération --------------------------------------------------------
    def stream(
        self,
        messages: list[dict],
        style: str = "voice",
        stop_event: Optional[threading.Event] = None,
        extra_rule: str = "",
        max_new_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        st = STYLES.get(style, STYLES["voice"])
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        ).to(DEVICE)
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        stop_event = stop_event or threading.Event()
        stop_ids = [
            i for i in {
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<end_of_turn>"),
                self.tokenizer.convert_tokens_to_ids("<start_of_turn>"),
            } if i is not None and i >= 0
        ]
        kwargs = dict(
            **inputs,
            streamer=streamer,
            stopping_criteria=StoppingCriteriaList([StopOnEvent(stop_event)]),
            max_new_tokens=max_new_tokens or st["max_new_tokens"],
            do_sample=True,
            temperature=st["temperature"],
            top_p=0.92,
            repetition_penalty=1.08,
            eos_token_id=stop_ids,
        )
        thread = threading.Thread(target=self.model.generate, kwargs=kwargs, daemon=True)
        thread.start()
        try:
            for chunk in streamer:
                if stop_event.is_set():
                    break
                yield chunk
        finally:
            stop_event.set()
            if thread is not threading.current_thread():
                thread.join(timeout=2)


def last_user_question(text: str) -> str:
    return (text or "").strip()
