from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union, Mapping
import traceback

from llm.llm_manager import LLMManager


CompletionType = Union[Dict[str, Any], Tuple[Any, ...], str]


class ModelsAI2:
    """
    複数 LLM から一斉に回答案を集めるためのクラス（デバッグ強化版）。

    ★ 方針
    - 例外が出ても「models が空」になることを絶対に防ぐ
    - 各モデルごとに status / error / traceback を必ず残す
    - Persona(JSON)の llm_request_defaults をモデル呼び出しに反映できるようにする
    - UI(AIManager)での enabled_models 変更に追従する（同期ズレを潰す）
    """

    def __init__(
        self,
        llm_manager: LLMManager,
        *,
        enabled_models: Optional[List[str]] = None,
        persona: Any = None,
        state: Optional[Mapping[str, Any]] = None,  # ★追加: session_state等
    ) -> None:
        self.llm_manager = llm_manager
        self.persona = persona
        self.state = state

        # ※これらは collect() のたびに refresh する（初期値は保険）
        self.model_props: Dict[str, Dict[str, Any]] = llm_manager.get_model_props()
        self._enabled_models_override: Optional[List[str]] = list(enabled_models) if enabled_models else None

    @staticmethod
    def _normalize_completion(completion: CompletionType) -> Dict[str, Any]:
        text: str = ""
        usage: Any = None
        raw: Any = None
    
        if isinstance(completion, dict):
            raw = completion
    
            # 1) まず簡易キー
            text = (
                completion.get("text")
                or completion.get("content")
                or completion.get("message")
                or ""
            )
            usage = completion.get("usage")
    
            # 2) OpenAI/OpenRouter互換: choices[0].message.content
            if not text:
                try:
                    choices = completion.get("choices")
                    if isinstance(choices, list) and choices:
                        c0 = choices[0] or {}
                        if isinstance(c0, dict):
                            msg = c0.get("message")
                            if isinstance(msg, dict):
                                text = msg.get("content") or ""
                            if not text:
                                # まれに choices[0].text 形式
                                text = c0.get("text") or ""
                except Exception:
                    pass
    
            # 3) さらに保険（providerによっては data/output など）
            if not text:
                for k in ("output", "data", "result", "response"):
                    v = completion.get(k)
                    if isinstance(v, str) and v.strip():
                        text = v
                        break
    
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

        # フォールバック：model_family で拾う
        try:
            extra = (self.model_props.get(model_name) or {}).get("extra") or {}
            fam = extra.get("model_family")
            if isinstance(fam, str):
                dd = defs.get(fam)
                if isinstance(dd, dict):
                    return dict(dd)
        except Exception:
            pass

        return {}

    # ---------------------------------------
    # 内部：model_props を最新化
    # ---------------------------------------
    def _refresh_model_props(self) -> None:
        try:
            self.model_props = self.llm_manager.get_model_props() or {}
        except Exception:
            # 最悪ここが落ちても collect は継続
            self.model_props = self.model_props or {}

    # ---------------------------------------
    # 内部：AIManager(enabled_models) を LLMManager 側へ同期
    # ---------------------------------------
    def _sync_enabled_from_state(self) -> Dict[str, Any]:
        """
        state["ai_manager"]["enabled_models"] があれば LLMManager 側へ反映する。
        戻り値はデバッグ用。
        """
        dbg: Dict[str, Any] = {"synced": False}

        s = self.state
        if s is None:
            return dbg

        ai = None
        try:
            ai = getattr(s, "get", lambda k, d=None: d)("ai_manager", None)
        except Exception:
            ai = None

        if not isinstance(ai, dict):
            return dbg

        enabled = ai.get("enabled_models")
        if not isinstance(enabled, dict) or not enabled:
            return dbg

        # LLMManager.set_enabled_models があればそれが正
        if hasattr(self.llm_manager, "set_enabled_models"):
            try:
                self.llm_manager.set_enabled_models({str(k): bool(v) for k, v in enabled.items()})
                dbg["synced"] = True
                dbg["source"] = "ai_manager.enabled_models -> llm_manager.set_enabled_models"
                return dbg
            except Exception as e:
                dbg["error"] = str(e)

        return dbg

    # ---------------------------------------
    # 内部：今回の呼び出しで使う enabled_models を決定
    # ---------------------------------------
    def _resolve_enabled_models(self) -> List[str]:
        """
        優先順位:
          1) __init__ で enabled_models を明示指定された場合はそれ
          2) それ以外は model_props の enabled=True を全て
        """
        if self._enabled_models_override is not None:
            return list(self._enabled_models_override)

        enabled: List[str] = []
        for name, props in (self.model_props or {}).items():
            try:
                if props.get("enabled", True):
                    enabled.append(name)
            except Exception:
                pass
        return enabled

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

        # ★最新状態へ追従
        self._refresh_model_props()
        sync_dbg = self._sync_enabled_from_state()
        if sync_dbg.get("synced"):
            # enabled反映後に props を取り直す（enabledが変わるため）
            self._refresh_model_props()

        enabled_models = self._resolve_enabled_models()

        if not enabled_models:
            results["_system"] = {
                "status": "error",
                "text": "",
                "error": "enabled_models is empty",
                "traceback": None,
                "sync_dbg": sync_dbg,
                "known_models": list((self.model_props or {}).keys()),
            }
            return results

        for model_name in enabled_models:
            persona_defaults = self._get_persona_call_defaults(model_name)
            call_kwargs: Dict[str, Any] = dict(persona_defaults)

            try:
                completion: CompletionType = self.llm_manager.chat(
                    model=model_name,
                    messages=messages,
                    **call_kwargs,
                )

                norm = self._normalize_completion(completion)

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

        # ★collect全体のデバッグ情報（最後に添える）
        results["_meta"] = {
            "sync_dbg": sync_dbg,
            "enabled_models_used": list(enabled_models),
        }

        return results
