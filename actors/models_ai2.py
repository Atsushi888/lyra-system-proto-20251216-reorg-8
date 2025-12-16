# actors/models_ai2.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
import traceback

from llm.llm_manager import LLMManager

CompletionType = Union[Dict[str, Any], Tuple[Any, ...], str]


class ModelsAI2:
    """
    複数 LLM から一斉に回答案を集めるためのクラス（デバッグ強化版）。

    ✅ 重要仕様（不具合対策）
    - enabled_models を __init__ 時に固定しない（AI Manager 変更に追従）
    - __init__ に state 等が来ても落ちない（互換吸収）
    - 例外が出ても results が空になるのを防ぐ
    - 各モデルごとに status / error / error_code / error_brief / traceback / call_kwargs を必ず残す
    - persona(JSON) の llm_request_defaults をモデル呼び出しに反映できる

    ✅ gpt52 対策
    - persona defaults 等から来た temperature/top_p 等をサニタイズ
    - 「Unsupported parameter: temperature」が出たら、温度系を落として 1 回だけ自動リトライ
      （※ただし下層が温度を勝手に付ける実装だと、根治は adapter 側の修正が必要）
    """

    # Responses API 側で “モデルによっては無い” ことがあるパラメータ群
    _LIKELY_UNSUPPORTED_PARAMS = {
        "temperature",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "logprobs",
        "top_logprobs",
    }

    def __init__(
        self,
        llm_manager: LLMManager,
        *,
        enabled_models: Optional[List[str]] = None,
        persona: Any = None,
        state: Optional[Dict[str, Any]] = None,
        **_kwargs: Any,  # 将来/他箇所からの余計な引数を全部吸う
    ) -> None:
        self.llm_manager = llm_manager
        self.persona = persona
        self.state: Dict[str, Any] = state if isinstance(state, dict) else {}

        # None の場合は collect() 毎に llm_manager 側の enabled を読み直す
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
    # enabled_models の解決（追従）
    # ---------------------------------------
    def _resolve_enabled_models(self, model_props: Dict[str, Dict[str, Any]]) -> List[str]:
        if self._enabled_models_override is not None:
            return list(self._enabled_models_override)

        enabled: List[str] = []
        for name, props in (model_props or {}).items():
            try:
                if props.get("enabled", True):
                    enabled.append(name)
            except Exception:
                enabled.append(name)
        return enabled

    # ---------------------------------------
    # kwargs サニタイズ（gpt52等）
    # ---------------------------------------
    def _sanitize_kwargs_for_model(
        self,
        model_name: str,
        call_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        モデルによって無効なパラメータを落とす。
        - まず None 値は削除
        - gpt52 は “temperature が非対応” なので確実に temperature を落とす
        """
        out: Dict[str, Any] = {}

        # None 値は渡さない（APIによっては None でも「指定した扱い」になる）
        for k, v in (call_kwargs or {}).items():
            if v is None:
                continue
            out[k] = v

        # gpt52 系は temperature がダメ（スクショの通り）
        # ついでに “温度系っぽい” のも落として事故を減らす
        if model_name.lower().startswith("gpt52"):
            for k in self._LIKELY_UNSUPPORTED_PARAMS:
                out.pop(k, None)

        return out

    # ---------------------------------------
    # エラー情報の抽出（雑でOK：UI用）
    # ---------------------------------------
    @staticmethod
    def _extract_error_meta(e: Exception) -> Dict[str, Any]:
        s = str(e) or e.__class__.__name__
        # 例: "... Error code: 400 - {...}"
        code = None
        brief = s
        try:
            if "Error code:" in s:
                # "Error code: 400 -"
                part = s.split("Error code:", 1)[1].strip()
                num = part.split("-", 1)[0].strip()
                if num.isdigit():
                    code = int(num)
        except Exception:
            pass

        # brief は長すぎるとUIが崩れるので短縮
        if len(brief) > 220:
            brief = brief[:220] + "..."

        return {
            "error_code": code,
            "error_brief": brief,
        }

    # ---------------------------------------
    # “temperature unsupported” 系を検知
    # ---------------------------------------
    @staticmethod
    def _looks_like_unsupported_param_temperature(err_text: str) -> bool:
        t = (err_text or "").lower()
        return ("unsupported parameter" in t and "temperature" in t) or (
            "temperature" in t and "not supported" in t
        )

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
        enabled_models: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        results: Dict[str, Any] = {}

        if not messages:
            results["_system"] = {
                "status": "error",
                "text": "",
                "error": "messages is empty",
                "error_code": None,
                "error_brief": "messages is empty",
                "traceback": None,
                "call_kwargs": {},
            }
            return results

        # collect() のたびに最新の props を読む（追従のため）
        try:
            model_props: Dict[str, Dict[str, Any]] = self.llm_manager.get_model_props()
        except Exception as e:
            meta = self._extract_error_meta(e)
            results["_system"] = {
                "status": "error",
                "text": "",
                "error": f"llm_manager.get_model_props() failed: {e}",
                "error_code": meta["error_code"],
                "error_brief": meta["error_brief"],
                "traceback": traceback.format_exc(limit=8),
                "call_kwargs": {},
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
                "error_code": None,
                "error_brief": "enabled_models is empty",
                "traceback": None,
                "call_kwargs": {},
            }
            return results

        for model_name in target_models:
            if model_name not in model_props:
                results[model_name] = {
                    "status": "error",
                    "text": "",
                    "raw": None,
                    "usage": None,
                    "error": f"model '{model_name}' not found in llm_manager.get_model_props()",
                    "error_code": None,
                    "error_brief": f"model '{model_name}' not found",
                    "traceback": None,
                    "mode_current": mode_current,
                    "emotion_override": emotion_override,
                    "reply_length_mode": reply_length_mode,
                    "call_kwargs": {},
                }
                continue

            persona_defaults = self._get_persona_call_defaults(model_name, model_props)
            call_kwargs_raw: Dict[str, Any] = dict(persona_defaults or {})
            call_kwargs = self._sanitize_kwargs_for_model(model_name, call_kwargs_raw)

            # ---- 1回目 ----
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
                    "error_brief": "",
                    "traceback": None,
                    "mode_current": mode_current,
                    "emotion_override": emotion_override,
                    "reply_length_mode": reply_length_mode,
                    "call_kwargs": call_kwargs,  # 実際に渡したやつ
                }
                continue

            except Exception as e1:
                err1 = str(e1)
                meta1 = self._extract_error_meta(e1)
                tb1 = traceback.format_exc(limit=10)

                # ---- temperature unsupported のときだけ “温度系を落として” もう1回 ----
                if self._looks_like_unsupported_param_temperature(err1):
                    call_kwargs_retry = dict(call_kwargs)
                    # 念のためもう一段階剥ぐ
                    for k in self._LIKELY_UNSUPPORTED_PARAMS:
                        call_kwargs_retry.pop(k, None)

                    try:
                        completion2: CompletionType = self.llm_manager.chat(
                            model=model_name,
                            messages=messages,
                            **call_kwargs_retry,
                        )
                        norm2 = self._normalize_completion(completion2)

                        results[model_name] = {
                            "status": "ok",
                            "text": norm2["text"],
                            "raw": norm2["raw"],
                            "usage": norm2["usage"],
                            "error": None,
                            "error_code": None,
                            "error_brief": "",
                            "traceback": None,
                            "mode_current": mode_current,
                            "emotion_override": emotion_override,
                            "reply_length_mode": reply_length_mode,
                            "call_kwargs": call_kwargs_retry,
                        }
                        continue

                    except Exception as e2:
                        err2 = str(e2)
                        meta2 = self._extract_error_meta(e2)
                        tb2 = traceback.format_exc(limit=10)

                        results[model_name] = {
                            "status": "error",
                            "text": "",
                            "raw": None,
                            "usage": None,
                            "error": err2,
                            "error_code": meta2["error_code"],
                            "error_brief": meta2["error_brief"],
                            "traceback": tb2,
                            "mode_current": mode_current,
                            "emotion_override": emotion_override,
                            "reply_length_mode": reply_length_mode,
                            "call_kwargs": call_kwargs_retry,
                        }
                        continue

                # ---- 通常の失敗 ----
                results[model_name] = {
                    "status": "error",
                    "text": "",
                    "raw": None,
                    "usage": None,
                    "error": err1,
                    "error_code": meta1["error_code"],
                    "error_brief": meta1["error_brief"],
                    "traceback": tb1,
                    "mode_current": mode_current,
                    "emotion_override": emotion_override,
                    "reply_length_mode": reply_length_mode,
                    "call_kwargs": call_kwargs,
                }

        return results
