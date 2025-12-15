# actors/narrator/narrator_manager.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

from llm.llm_manager import LLMManager
from actors.models_ai2 import ModelsAI2
from actors.judge_ai3 import JudgeAI3


NarratorTaskType = Literal["round0", "action"]


@dataclass
class NarratorCallLog:
    """
    NarratorAI → LLM 呼び出し 1 回分のログ。
    デバッグビューで丸見えにするための構造。
    """
    task_type: NarratorTaskType
    label: str
    mode_current: str
    messages: List[Dict[str, str]]
    models_result: Dict[str, Any]
    judge_result: Dict[str, Any]
    final_text: str


class NarratorManager:
    """
    ナレーション系の LLM 呼び出しを一手に引き受けるマネージャ。

    重要:
    - persona_id を固定 "narrator" にすると、会話側の LLMManager と分離して
      enabled_models の同期が崩れる。
    - したがって、呼び出し元（Council/AnswerTalker）の persona_id に合わせるのが基本。
    """

    def __init__(
        self,
        persona_id: str = "default",
        llm_manager: Optional[LLMManager] = None,
        state: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.state: Dict[str, Any] = state if state is not None else {}

        # LLMManager は「会話相手と同じ persona_id」に寄せるのが基本
        self.llm_manager = llm_manager or LLMManager.get_or_create(persona_id=persona_id)

        # 保険：AI Manager 設定があれば LLMManager に同期する
        self._sync_llm_enabled_from_ai_manager()

        # self.models_ai = ModelsAI2(llm_manager=self.llm_manager)
        self.models_ai = ModelsAI2(llm_manager=self.llm_manager, state=self.state)
        self.judge_ai = JudgeAI3(mode="normal")

        history = self.state.get("narrator_history")
        if not isinstance(history, list):
            history = []
        self.history: List[NarratorCallLog] = history
        self.state["narrator_history"] = self.history

        last = self.state.get("narrator_last")
        if isinstance(last, NarratorCallLog):
            self.last_result: Optional[NarratorCallLog] = last
        else:
            self.last_result = None

    # ----------------------------------------
    # 内部: AIManager -> LLMManager 同期
    # ----------------------------------------
    def _sync_llm_enabled_from_ai_manager(self) -> None:
        """
        UI(AI Manager) 側の enabled_models が session_state にあるなら、
        LLMManager 側の enabled に反映する。

        ※ LLMManager 側の実装差異を吸収するため、存在する属性だけ触る。
        """
        ai = self.state.get("ai_manager")
        if not isinstance(ai, dict):
            return

        enabled = ai.get("enabled_models")
        if not isinstance(enabled, dict):
            return

        # LLMManager が enabled_models を直接持つ場合
        if hasattr(self.llm_manager, "enabled_models"):
            try:
                cur = getattr(self.llm_manager, "enabled_models")
                if not isinstance(cur, dict):
                    cur = {}
                # 既存を尊重しつつ、UIの状態で上書き
                cur.update({str(k): bool(v) for k, v in enabled.items()})
                setattr(self.llm_manager, "enabled_models", cur)
            except Exception:
                pass

        # LLMManager が set_enabled / set_enabled_models みたいなAPIを持つ場合
        for fn_name in ("set_enabled_models", "set_enabled"):
            if hasattr(self.llm_manager, fn_name):
                fn = getattr(self.llm_manager, fn_name, None)
                if callable(fn):
                    try:
                        fn({str(k): bool(v) for k, v in enabled.items()})
                        return
                    except Exception:
                        pass

    # ----------------------------------------
    # メインAPI
    # ----------------------------------------
    def run_task(
        self,
        task_type: NarratorTaskType,
        label: str,
        messages: List[Dict[str, str]],
        mode_current: str = "narrator",
    ) -> str:
        if not messages:
            return ""

        # 念のため毎回同期（UI操作直後のズレを即座に潰す）
        self._sync_llm_enabled_from_ai_manager()

        models_result = self.models_ai.collect(
            messages,
            mode_current=mode_current,
            emotion_override=None,
        )

        # judge_result = self.judge_ai.run(models_result)

        prio = self.state.get("narrator_priority") or []
        judge_result = self.judge_ai.run(models_result, priority=prio)

        final_text = (
            judge_result.get("chosen_text")
            or next(iter(models_result.values())).get("text", "")
            or ""
        ).strip()

        log_entry = NarratorCallLog(
            task_type=task_type,
            label=label,
            mode_current=mode_current,
            messages=messages,
            models_result=models_result,
            judge_result=judge_result,
            final_text=final_text,
        )

        self.history.append(log_entry)
        self.last_result = log_entry
        self.state["narrator_history"] = self.history
        self.state["narrator_last"] = log_entry

        return final_text

    # ----------------------------------------
    # ビュー用
    # ----------------------------------------
    def get_history(self) -> List[NarratorCallLog]:
        return list(self.history)

    def get_last(self) -> Optional[NarratorCallLog]:
        return self.last_result
