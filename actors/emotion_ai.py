# actors/emotion_ai.py
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional
import json

from llm.llm_manager import LLMManager
from actors.emotion.emotion_modes.context import JudgeSignal, get_default_selectors


def _clamp01(x: float) -> float:
    try:
        v = float(x)
    except Exception:
        return 0.0
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


@dataclass
class EmotionResult:
    mode: str = "normal"
    affection: float = 0.0
    arousal: float = 0.0
    tension: float = 0.0
    anger: float = 0.0
    sadness: float = 0.0
    excitement: float = 0.0

    doki_power: float = 0.0
    doki_level: int = 0

    relationship_stage: int = 0
    relationship_label: str = "neutral"
    relationship_level: float = 0.0
    masking_degree: float = 0.0

    raw_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def affection_with_doki(self) -> float:
        base = float(self.affection or 0.0)

        dp = float(self.doki_power or 0.0)
        dp = 0.0 if dp < 0.0 else 100.0 if dp > 100.0 else dp

        try:
            dl = int(self.doki_level)
        except Exception:
            dl = 0
        dl = 0 if dl < 0 else 4 if dl > 4 else dl

        bonus_from_power = dp / 100.0 * 0.4
        bonus_from_level = (dl / 4.0) * 0.4

        val = base + bonus_from_power + bonus_from_level
        if val < 0.0:
            return 0.0
        if val > 1.0:
            return 1.0
        return float(val)


@dataclass
class RelationEmotion:
    affection: float = 0.0
    trust: float = 0.0
    anger: float = 0.0
    fear: float = 0.0
    sadness: float = 0.0
    jealousy: float = 0.0
    attraction: float = 0.0


@dataclass
class LongTermEmotion:
    global_mood: Dict[str, float] = field(default_factory=dict)
    relations: Dict[str, RelationEmotion] = field(default_factory=dict)
    last_updated_round: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "global_mood": dict(self.global_mood),
            "relations": {name: asdict(emotion) for name, emotion in self.relations.items()},
            "last_updated_round": self.last_updated_round,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LongTermEmotion":
        lt = cls()
        lt.global_mood = data.get("global_mood", {}) or {}
        lt.last_updated_round = int(data.get("last_updated_round", 0) or 0)

        relations_raw = data.get("relations", {}) or {}
        for name, emo in relations_raw.items():
            if isinstance(emo, dict):
                lt.relations[name] = RelationEmotion(**emo)
        return lt


class EmotionAI:
    def __init__(self, llm_manager: LLMManager, model_name: str = "gpt51") -> None:
        self.llm_manager = llm_manager
        self.model_name = model_name
        self.long_term: LongTermEmotion = LongTermEmotion()
        self.last_short_result: Optional[EmotionResult] = None
        self._selectors = get_default_selectors()

    def _build_messages(
        self,
        composer: Dict[str, Any],
        memory_context: str = "",
        user_text: str = "",
    ) -> List[Dict[str, str]]:
        final_text = (composer.get("text") or "").strip()
        source_model = composer.get("source_model", "")

        system_prompt = """
あなたは「感情解析専用 AI」です。
以下の情報から、キャラクター本人の短期的な感情状態を推定してください。

必ず **JSON オブジェクトのみ** を出力してください。
説明文やコメント、日本語の文章などは一切書かないでください。

{
  "mode": "normal" | "erotic" | "debate",
  "affection": 0.0〜1.0,
  "arousal": 0.0〜1.0,
  "tension": 0.0〜1.0,
  "anger": 0.0〜1.0,
  "sadness": 0.0〜1.0,
  "excitement": 0.0〜1.0
}
""".strip()

        desc_lines: List[str] = []
        desc_lines.append("=== Latest composed reply ===")
        if source_model:
            desc_lines.append(f"(source_model: {source_model})")
        desc_lines.append(final_text or "(empty)")

        if user_text:
            desc_lines.append("\n=== Latest user text ===")
            desc_lines.append(user_text)

        if memory_context:
            desc_lines.append("\n=== Memory context (long-term / background) ===")
            desc_lines.append(memory_context)

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n".join(desc_lines)},
        ]

    def analyze(self, composer: Dict[str, Any], memory_context: str = "", user_text: str = "") -> EmotionResult:
        messages = self._build_messages(composer=composer, memory_context=memory_context, user_text=user_text or "")

        try:
            raw = self.llm_manager.call_model(
                model_name=self.model_name,
                messages=messages,
                temperature=0.1,
                max_completion_tokens=320,
            )
            text = raw[0] if isinstance(raw, tuple) else raw
            if not isinstance(text, str):
                text = "" if text is None else str(text)

            data = json.loads(text)

            res = EmotionResult(
                mode=str(data.get("mode", "normal") or "normal"),
                affection=_clamp01(data.get("affection", 0.0)),
                arousal=_clamp01(data.get("arousal", 0.0)),
                tension=_clamp01(data.get("tension", 0.0)),
                anger=_clamp01(data.get("anger", 0.0)),
                sadness=_clamp01(data.get("sadness", 0.0)),
                excitement=_clamp01(data.get("excitement", 0.0)),
                raw_text=text,
            )
            self.last_short_result = res
            return res

        except Exception as e:
            err = EmotionResult(mode="normal", raw_text=f"[EmotionAI short-term error] {e}")
            self.last_short_result = err
            return err

    def _build_long_term_messages(self, memory_records: List[Any]) -> List[Dict[str, str]]:
        system_prompt = """
あなたは「長期感情解析専用 AI」です。
必ず **次の形式の JSON オブジェクトのみ** を出力してください（説明文は禁止）。

{
  "global_mood": { ... },
  "relations": {
    "traveler": {
      "affection": 0.9,
      "trust": 0.85,
      "anger": 0.0,
      "fear": 0.0,
      "sadness": 0.2,
      "jealousy": 0.1,
      "attraction": 0.95
    }
  }
}
""".strip()

        lines: List[str] = ["=== Important memories ==="]
        for idx, rec in enumerate(memory_records, start=1):
            summary = getattr(rec, "summary", None)
            importance = getattr(rec, "importance", None)
            tags = getattr(rec, "tags", None)
            round_id = getattr(rec, "round_id", None)

            if summary is None and isinstance(rec, dict):
                summary = rec.get("summary")
                importance = rec.get("importance")
                tags = rec.get("tags")
                round_id = rec.get("round_id")

            summary = summary or ""
            imp = importance if importance is not None else "?"
            tag_str = ", ".join(tags) if tags else ""
            rid = round_id if round_id is not None else "?"
            lines.append(f"- #{idx} (round={rid}, importance={imp}, tags=[{tag_str}]): {summary}")

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n".join(lines)},
        ]

    def _smooth(self, old: float, new: float, alpha: float = 0.3) -> float:
        return float(old) * (1.0 - alpha) + float(new) * alpha

    def update_long_term(self, memory_records: List[Any], current_round: int = 0, alpha: float = 0.3) -> LongTermEmotion:
        if not memory_records:
            return self.long_term

        messages = self._build_long_term_messages(memory_records)
        try:
            raw = self.llm_manager.call_model(
                model_name=self.model_name,
                messages=messages,
                temperature=0.1,
                max_completion_tokens=512,
            )
            text = raw[0] if isinstance(raw, tuple) else raw
            if not isinstance(text, str):
                text = "" if text is None else str(text)

            data = json.loads(text)
            parsed = LongTermEmotion.from_dict(data)

            merged = LongTermEmotion()
            merged.last_updated_round = current_round or self.long_term.last_updated_round

            all_mood_keys = set(self.long_term.global_mood.keys()) | set(parsed.global_mood.keys())
            for key in all_mood_keys:
                old_val = self.long_term.global_mood.get(key, 0.0)
                new_val = parsed.global_mood.get(key, 0.0)
                merged.global_mood[key] = self._smooth(old_val, new_val, alpha=alpha)

            all_rel_keys = set(self.long_term.relations.keys()) | set(parsed.relations.keys())
            for rel_name in all_rel_keys:
                old_rel = self.long_term.relations.get(rel_name, RelationEmotion())
                new_rel = parsed.relations.get(rel_name, RelationEmotion())

                merged.relations[rel_name] = RelationEmotion(
                    affection=self._smooth(old_rel.affection, new_rel.affection, alpha=alpha),
                    trust=self._smooth(old_rel.trust, new_rel.trust, alpha=alpha),
                    anger=self._smooth(old_rel.anger, new_rel.anger, alpha=alpha),
                    fear=self._smooth(old_rel.fear, new_rel.fear, alpha=alpha),
                    sadness=self._smooth(old_rel.sadness, new_rel.sadness, alpha=alpha),
                    jealousy=self._smooth(old_rel.jealousy, new_rel.jealousy, alpha=alpha),
                    attraction=self._smooth(old_rel.attraction, new_rel.attraction, alpha=alpha),
                )

            merged.last_updated_round = current_round
            self.long_term = merged
            return self.long_term

        except Exception:
            return self.long_term

    def decide_judge_mode(self, emotion: Optional[EmotionResult] = None) -> str:
        if emotion is None:
            emotion = self.last_short_result
        if emotion is None:
            return "normal"

        if (not self.long_term.global_mood) and (not self.long_term.relations) and self.long_term.last_updated_round == 0:
            return emotion.mode or "normal"

        lt = self.long_term or LongTermEmotion()
        rels = lt.relations or {}

        max_affection = 0.0
        max_attraction = 0.0
        max_anger = 0.0
        for r in rels.values():
            max_affection = max(max_affection, float(r.affection))
            max_attraction = max(max_attraction, float(r.attraction))
            max_anger = max(max_anger, float(r.anger))

        def mix(short_val: float, long_val: float) -> float:
            v = float(short_val) * 1.0 + float(long_val) * 0.2
            return _clamp01(v)

        signal = JudgeSignal(
            short_mode=emotion.mode or "normal",
            affection=mix(emotion.affection, max_affection),
            arousal=mix(emotion.arousal, max_attraction),
            tension=mix(emotion.tension, 0.0),
            anger=mix(emotion.anger, max_anger),
            sadness=mix(emotion.sadness, 0.0),
            excitement=mix(emotion.excitement, 0.0),
        )

        for selector in self._selectors:
            mode = selector.select(signal)
            if mode:
                return mode
        return "normal"
