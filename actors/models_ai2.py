# actors/models_ai2.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
import traceback

from llm.llm_manager import LLMManager


CompletionType = Union[Dict[str, Any], Tuple[Any, ...], str]


class ModelsAI2:
    """
    複数 LLM から一斉に回答案を集めるクラス（デバッグ強化版 / refresh対応）。

    ★ gpt52 が出ない系の原因を潰すための重要方針
    - enabled_models を __init__ の一度きりで確定しない
    - collect() のたびに LLMManager の最新 model_props を読み直して enabled_models を再計算する
      → AI Manager / LLMManager 側の enabled 更新が即時反映される

    ★ 例外が出ても「models が空」になることを防ぐ
    - _meta で「今回何を呼ぼうとしたか」「なぜ呼ばれないか」を必ず残す
    """

    def __init__(
        self,
        llm_manager: LLMManager,
        *,
        enabled_models: Optional[List[str]] = None,
        persona: Any = None,
    ) -> None:
        self.llm_manager = llm_manager
        self.persona = persona

        # 初期値。collect() で refresh() して最新にする。
        self._enabled_models_override: Optional[List[str]] = list(enabled_models) if enabled_models else None
        self.model_props: Dict[str, Dict[str, Any]] = {}
        self.enabled_models: List[str] = []

        self.refresh()

    # ---------------------------------------
    # refresh: 最新の model_props / enabled_models を確定
    # ---------------------------------------
    def refresh(self) -> None:
        """
        LLMManager の最新 model_props を取得し、enabled_models を確定する。
        ここが「gpt52 が起案要請されない」問題の第一原因を潰す要。
        """
        try:
            self.model_props = self.llm_manager.get_model_props() or {}
        except Exception:
            self.model_props = {}

        if self._enabled_models_override is not None:
            # 明示指定がある場合はそれを優先（ただし props に存在しないモデルは落とす）
            filtered: List[str] = []
            for name in self._enabled_models_override:
                if name in self.model_props:
                    filtered.append(name)
            self.enabled_models = filtered
        else:
            # props の enabled を見て決める
            enabled: List[str] = []
            for name, props in (self.model_props or {}).items():
                try:
                    if (props or {}).get("enabled", True):
                        enabled.append(name)
                except Exception:
                    # props 破損でも安全側で enabled 扱い（ただし後で呼んで落ちてもログに残る）
                    enabled.append(name)
            self.enabled_models = enabled

    # ---------------------------------------
    # 内部ヘルパ：LLM からの戻り値を正規化
    # ---------------------------------------
    @staticmethod
    def _normalize_completion(completion: CompletionType) -> Dict[str, Any]:
        text: str = ""
        usage: Any = None
        raw: Any = None

        if isinstance(completion, dict):
            raw = completion
            text = (
                completion.get("text")
                or completion.get("content")
                or completion.get("message")
                or ""
            )
            usage = completion.get("usage")

        elif isinstance(completion, (tuple, list)):
            raw = {"raw_tuple": completion}
            if completion:
                text = str(completion[0] or "")
            if len(completion) >= 2:
                usage = completion[1]

        else:
            raw = {"raw": completion}
            text = "" if completion is None else str(completion)

        return {"text": text, "usage": usage, "raw": raw}

    # ---------------------------------------
    # 内部ヘルパ：Persona defaults を取り出す
    # ---------------------------------------
    def _get_persona_call_defaults(self, model_name: str) -> Dict[str, Any]:
        """
        persona JSON の llm_request_defaults を、対象モデル名で引いて返す。

        想定:
          persona.raw["llm_request_defaults"]["gpt52"] = {...}

        persona が無い/形式が違う/未定義なら空dict。
        """
        p = self.persona
        if p is None:
            return {}

        raw = getattr(p, "raw", None)
        if not isinstance(raw, dict):
            return {}

        defs = raw.get("llm_request_defaults")
        if not isinstance(defs, dict):
            return {}

        # "gpt52" などモデル名キー直指定
        d = defs.get(model_name)
        if isinstance(d, dict):
            return dict(d)

        # フォールバック：model_family で拾いたい場合に備える（将来用）
        try:
            extra = (self.model_props.get(model_name) or {}).get("extra") or {}
            fam = extra.get("model_family")
            if isinstance(fam, str) and fam in defs and isinstance(defs.get(fam), dict):
                return dict(defs[fam])
        except Exception:
            pass

        return {}

    # ---------------------------------------
    # collect: メイン
    # ---------------------------------------
    def collect(
        self,
        messages: List[Dict[str, str]],
        *,
        mode_current: str = "normal",
        emotion_override: Optional[Dict[str, Any]] = None,
        reply_length_mode: str = "auto",
    ) -> Dict[str, Any]:
        results: Dict[str, Any] = {}

        # ★毎回 refresh：これが gpt52 不起案の最重要対策
        self.refresh()

        # デバッグ用スナップショット
        enabled_snapshot: Dict[str, bool] = {}
        for name, props in (self.model_props or {}).items():
            try:
                enabled_snapshot[name] = bool((props or {}).get("enabled", True))
            except Exception:
                enabled_snapshot[name] = True

        # messages 自体が空なら、モデル呼び出し不能
        if not messages:
            results["_meta"] = {
                "status": "error",
                "error": "messages_empty",
                "enabled_models_used": list(self.enabled_models),
                "enabled_snapshot": enabled_snapshot,
                "mode_current": mode_current,
                "reply_length_mode": reply_length_mode,
                "emotion_override": emotion_override,
            }
            results["_system"] = {
                "status": "error",
                "text": "",
                "error": "messages is empty",
                "traceback": None,
            }
            return results

        if not self.enabled_models:
            # ★ enabled_models 空でも必ず痕跡を残す
            results["_meta"] = {
                "status": "error",
                "error": "enabled_models_empty",
                "enabled_models_used": [],
                "enabled_snapshot": enabled_snapshot,
                "mode_current": mode_current,
                "reply_length_mode": reply_length_mode,
                "emotion_override": emotion_override,
            }
            results["_system"] = {
                "status": "error",
                "text": "",
                "error": "enabled_models is empty (after refresh)",
                "traceback": None,
            }
            return results

        errors_summary: List[Dict[str, str]] = []

        for model_name in self.enabled_models:
            persona_defaults = self._get_persona_call_defaults(model_name)
            call_kwargs: Dict[str, Any] = dict(persona_defaults)

            try:
                completion: CompletionType = self.llm_manager.chat(
                    model=model_name,
                    messages=messages,
                    **call_kwargs,
                )

                norm = self._normalize_completion(completion)
                text = (norm["text"] or "").strip()

                # 空テキストは「okだけど空」扱いにして、後段で usable から落ちるようにする
                status = "ok" if text else "empty"

                results[model_name] = {
                    "status": status,
                    "text": text,
                    "raw": norm["raw"],
                    "usage": norm["usage"],
                    "error": None,
                    "traceback": None,
                    "mode_current": mode_current,
                    "emotion_override": emotion_override,
                    "reply_length_mode": reply_length_mode,
                    "call_kwargs": call_kwargs,  # ★デバッグ用：実際に渡したkwargs
                }

                if status != "ok":
                    errors_summary.append(
                        {"model": model_name, "reason": "empty_text"}
                    )

            except Exception as e:
                tb = traceback.format_exc(limit=8)
                results[model_name] = {
                    "status": "error",
                    "text": "",
                    "raw": None,
                    "usage": None,
                    "error": str(e),
                    "traceback": tb,
                    "mode_current": mode_current,
                    "emotion_override": emotion_override,
                    "reply_length_mode": reply_length_mode,
                    "call_kwargs": call_kwargs,  # ★失敗時も残す
                }
                errors_summary.append(
                    {"model": model_name, "reason": f"exception: {str(e)}"}
                )

        # ★メタを必ず付ける（Narrator Debug が原因を即特定できる）
        results["_meta"] = {
            "status": "ok",
            "error": "",
            "enabled_models_used": list(self.enabled_models),
            "enabled_snapshot": enabled_snapshot,
            "mode_current": mode_current,
            "reply_length_mode": reply_length_mode,
            "emotion_override": emotion_override,
            "errors_summary": errors_summary,
        }

        # ★万一ここまでで results がモデル分ゼロになっても _system を残す（保険）
        model_keys = [k for k in results.keys() if not k.startswith("_")]
        if not model_keys:
            results["_system"] = {
                "status": "error",
                "text": "",
                "error": "no model results were recorded (unexpected)",
                "traceback": None,
            }

        return results
