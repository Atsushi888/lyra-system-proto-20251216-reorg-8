# actors/models_ai2.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
import traceback

from llm.llm_manager import LLMManager

CompletionType = Union[Dict[str, Any], Tuple[Any, ...], str]


class ModelsAI2:
    """
    複数 LLM から一斉に回答案を集めるためのクラス（デバッグ強化版）。

    ✅ 重要仕様（今回の不具合対策）
    - enabled_models を __init__ 時に固定しない（AI Manager 変更に追従）
    - __init__ に state 等が来ても落ちない（互換吸収）
    - 例外が出ても results が空になるのを防ぐ
    - 各モデルごとに status / error / traceback / call_kwargs を必ず残す
    - persona(JSON) の llm_request_defaults をモデル呼び出しに反映できる
    - error_code / error_brief をできるだけ抽出して残す
    """

    def __init__(
        self,
        llm_manager: LLMManager,
        *,
        enabled_models: Optional[List[str]] = None,
        persona: Any = None,
        state: Optional[Dict[str, Any]] = None,
        **_kwargs: Any,  # ← 将来/他箇所からの余計な引数を全部吸う（落ちない）
    ) -> None:
        self.llm_manager = llm_manager
        self.persona = persona
        self.state: Dict[str, Any] = state if isinstance(state, dict) else {}

        # enabled_models を「固定したい場合のみ」保持。
        # None の場合は collect() 毎に llm_manager 側の enabled を読み直す。
        self._enabled_models_override: Optional[List[str]] = (
            list(enabled_models) if enabled_models is not None else None
        )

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
    # Persona defaults を取り出す（モデル別）
    # ---------------------------------------
    def _get_persona_call_defaults(
        self,
        model_name: str,
        model_props: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        persona.raw["llm_request_defaults"]["gpt52"] = {...} を想定。

        model_name 直指定が無ければ、props.extra.model_family で拾う余地も残す。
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

        # 1) モデル名キー直指定（gpt52 など）
        d = defs.get(model_name)
        if isinstance(d, dict):
            return dict(d)

        # 2) フォールバック：family 指定（将来用）
        try:
            extra = (model_props.get(model_name) or {}).get("extra") or {}
            fam = extra.get("model_family")
            if isinstance(fam, str):
                dd = defs.get(fam)
                if isinstance(dd, dict):
                    return dict(dd)
        except Exception:
            pass

        return {}

    # ---------------------------------------
    # enabled_models の解決（ここが今回の肝）
    # ---------------------------------------
    def _resolve_enabled_models(self, model_props: Dict[str, Dict[str, Any]]) -> List[str]:
        """
        enabled_models を決める。
        - override があればそれを使う（固定）
        - 無ければ llm_manager の model_props の enabled を毎回参照（追従）
        """
        if self._enabled_models_override is not None:
            return list(self._enabled_models_override)

        enabled: List[str] = []
        for name, props in (model_props or {}).items():
            try:
                if props.get("enabled", True):
                    enabled.append(name)
            except Exception:
                # props が壊れてても落とさない
                enabled.append(name)
        return enabled

    # ---------------------------------------
    # 例外から error_code / error_brief を雑にでも抜く
    # ---------------------------------------
    @staticmethod
    def _extract_error_fields(e: Exception) -> tuple[Optional[str], Optional[str]]:
        """
        いろんな例外型に耐えるため、存在しそうな属性を順番に拾う。
        - error_code: 数値/文字列どちらでもOK（最終的に str）
        - error_brief: 一行の短文
        """
        code: Optional[str] = None
        brief: Optional[str] = None

        # 1) よくある属性
        for attr in ("status_code", "code", "error_code"):
            v = getattr(e, attr, None)
            if v is not None and str(v).strip():
                code = str(v).strip()
                break

        # 2) response / body っぽいもの
        for attr in ("response", "body", "data"):
            v = getattr(e, attr, None)
            if isinstance(v, dict):
                # OpenRouter等でありがち
                c2 = v.get("code") or v.get("error_code") or v.get("status")
                m2 = v.get("message") or v.get("error") or v.get("detail")
                if code is None and c2 is not None:
                    code = str(c2).strip()
                if brief is None and m2 is not None:
                    brief = str(m2).strip()
                break

        # 3) 文字列から拾う（最後の手段）
        s = str(e).strip()
        if not brief and s:
            brief = s.splitlines()[0][:300]

        return code, brief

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
        enabled_models: Optional[List[str]] = None,  # ← 呼び出し側で一時的に上書きも可能
    ) -> Dict[str, Any]:
        results: Dict[str, Any] = {}

        if not messages:
            results["_system"] = {
                "status": "error",
                "text": "",
                "error": "messages is empty",
                "traceback": None,
            }
            return results

        # collect() のたびに最新の props を読む（AI Manager 変更追従のため）
        try:
            model_props: Dict[str, Dict[str, Any]] = self.llm_manager.get_model_props()
        except Exception as e:
            results["_system"] = {
                "status": "error",
                "text": "",
                "error": f"llm_manager.get_model_props() failed: {e}",
                "traceback": traceback.format_exc(limit=6),
            }
            return results

        # enabled_models の決定
        if enabled_models is not None:
            target_models = list(enabled_models)
        else:
            target_models = self._resolve_enabled_models(model_props)

        # メタ（デバッグ用）
        results["_meta"] = {
            "status": "ok",
            "enabled_models": list(target_models),
            "mode_current": mode_current,
            "reply_length_mode": reply_length_mode,
        }

        if not target_models:
            results["_system"] = {
                "status": "error",
                "text": "",
                "error": "enabled_models is empty",
                "traceback": None,
            }
            return results

        for model_name in target_models:
            # LLMManager にそのモデルが存在するかの最小チェック
            if model_name not in model_props:
                results[model_name] = {
                    "status": "error",
                    "text": "",
                    "raw": None,
                    "usage": None,
                    "error": f"model '{model_name}' not found in llm_manager.get_model_props()",
                    "error_code": "model_not_found",
                    "error_brief": f"model '{model_name}' missing from model_props",
                    "traceback": None,
                    "mode_current": mode_current,
                    "emotion_override": emotion_override,
                    "reply_length_mode": reply_length_mode,
                    "call_kwargs": {},
                }
                continue

            persona_defaults = self._get_persona_call_defaults(model_name, model_props)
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
                    "error_code": None,
                    "error_brief": None,
                    "traceback": None,
                    "mode_current": mode_current,
                    "emotion_override": emotion_override,
                    "reply_length_mode": reply_length_mode,
                    "call_kwargs": call_kwargs,
                }

            except Exception as e:
                code, brief = self._extract_error_fields(e)
                results[model_name] = {
                    "status": "error",
                    "text": "",
                    "raw": None,
                    "usage": None,
                    "error": str(e),
                    "error_code": code,
                    "error_brief": brief,
                    "traceback": traceback.format_exc(limit=8),
                    "mode_current": mode_current,
                    "emotion_override": emotion_override,
                    "reply_length_mode": reply_length_mode,
                    "call_kwargs": call_kwargs,
                }

        return results
