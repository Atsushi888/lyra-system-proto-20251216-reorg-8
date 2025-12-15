from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
import traceback

import streamlit as st

from llm.llm_manager import LLMManager


CompletionType = Union[Dict[str, Any], Tuple[Any, ...], str]


class ModelsAI2:
    """
    複数 LLM から一斉に回答案を集めるためのクラス（デバッグ強化版）。

    ★ 方針
    - Round0 でも enabled_models が古いままになる事故を防ぐ
    - 毎回 collect() 冒頭で LLMManager の最新状態を同期
    - Streamlit 上に「呼ばれているかどうか」を必ず可視化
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

        # 初期値（※ collect() 冒頭で必ず再同期される）
        self.model_props: Dict[str, Dict[str, Any]] = llm_manager.get_model_props()

        if enabled_models is not None:
            self.enabled_models = list(enabled_models)
        else:
            self.enabled_models = [
                name for name, props in self.model_props.items()
                if props.get("enabled", True)
            ]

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
    # 内部ヘルパ：Persona defaults
    # ---------------------------------------
    def _get_persona_call_defaults(self, model_name: str) -> Dict[str, Any]:
        """
        persona.raw["llm_request_defaults"][model_name] を取得。
        無ければ空 dict。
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

        d = defs.get(model_name)
        if isinstance(d, dict):
            return dict(d)

        # model_family フォールバック（将来用）
        try:
            extra = (self.model_props.get(model_name) or {}).get("extra") or {}
            fam = extra.get("model_family")
            if isinstance(fam, str) and fam in defs and isinstance(defs.get(fam), dict):
                return dict(defs[fam])
        except Exception:
            pass

        return {}

    # ---------------------------------------
    # メイン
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

        # =====================================================
        # ★ 最重要：毎回 LLMManager の最新状態を同期
        # =====================================================
        self.model_props = self.llm_manager.get_model_props()
        self.enabled_models = [
            name for name, props in self.model_props.items()
            if props.get("enabled", True)
        ]

        st.write("[DEBUG:ModelsAI2] enabled_models =", self.enabled_models)
        st.write(
            "[DEBUG:ModelsAI2] model_props.enabled =",
            {k: (v or {}).get("enabled", True) for k, v in self.model_props.items()},
        )

        if not self.enabled_models:
            results["_system"] = {
                "status": "error",
                "text": "",
                "error": "enabled_models is empty",
                "traceback": None,
            }
            return results

        # =====================================================
        # 各モデル呼び出し
        # =====================================================
        for model_name in self.enabled_models:
            persona_defaults = self._get_persona_call_defaults(model_name)
            call_kwargs: Dict[str, Any] = dict(persona_defaults)

            st.write(
                f"[DEBUG:ModelsAI2] calling model={model_name} "
                f"kwargs={call_kwargs}"
            )

            try:
                completion: CompletionType = self.llm_manager.chat(
                    model=model_name,
                    messages=messages,
                    **call_kwargs,
                )

                st.write(
                    f"[DEBUG:ModelsAI2] done model={model_name} "
                    f"type={type(completion)}"
                )

                norm = self._normalize_completion(completion)

                st.write(
                    f"[DEBUG:ModelsAI2] norm model={model_name} "
                    f"text_len={len(norm['text'] or '')}"
                )

                results[model_name] = {
                    "status": "ok",
                    "text": norm["text"],
                    "raw": norm["raw"],
                    "usage": norm["usage"],
                    "error": None,
                    "traceback": None,
                    "mode_current": mode_current,
                    "emotion_override": emotion_override,
                    "reply_length_mode": reply_length_mode,
                    "call_kwargs": call_kwargs,
                }

            except Exception as e:
                st.warning(
                    f"[DEBUG:ModelsAI2] ERROR model={model_name}: {e}"
                )

                results[model_name] = {
                    "status": "error",
                    "text": "",
                    "raw": None,
                    "usage": None,
                    "error": str(e),
                    "traceback": traceback.format_exc(limit=6),
                    "mode_current": mode_current,
                    "emotion_override": emotion_override,
                    "reply_length_mode": reply_length_mode,
                    "call_kwargs": call_kwargs,
                }

        return results
