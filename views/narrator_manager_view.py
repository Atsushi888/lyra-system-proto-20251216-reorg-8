# views/narrator_manager_view.py
from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from actors.narrator.narrator_manager import NarratorManager, NarratorCallLog


class NarratorManagerView:
    """
    NarratorManager の呼び出し履歴を可視化するビュー。

    - ModeSwitcher から「デバッグモード」としてメイン画面に表示
    - 必要なら他画面からサイドバー表示も可能（render_sidebar）
    """

    SESSION_KEY = "narrator_manager"

    def __init__(self) -> None:
        pass

    def _get_manager(self) -> NarratorManager:
        if self.SESSION_KEY not in st.session_state:
            # state に session_state を渡すことで、履歴がセッションに残る
            st.session_state[self.SESSION_KEY] = NarratorManager(state=st.session_state)
        return st.session_state[self.SESSION_KEY]

    # ===== メイン画面用：ModeSwitcher から呼ぶ =====
    def render(self) -> None:
        """ModeSwitcher 互換の render(). メインビューとして使う。"""
        self.render_main()

    def render_main(self) -> None:
        manager = self._get_manager()
        history = manager.get_history()
        last = manager.get_last()

        st.markdown("## 📝 Narrator Manager Debug View")
        st.caption("NarratorAI → LLM 呼び出しの履歴と、Judge の選択結果を確認できます。")

        if not history:
            st.info("まだ Narrator の呼び出し履歴はありません。")
            return

        # 直近の結果を上に、その下に履歴一覧
        if last is not None:
            st.markdown("### 🔍 Latest Call")
            self._render_log_item(last, idx=1)

        st.markdown("### 📚 History (recent)")
        # 直近 10 件くらいを表示（必要なら数は調整）
        for i, log in enumerate(reversed(history[-10:]), start=1):
            if log is last:
                continue
            self._render_log_item(log, idx=i + 1)

    # ===== サイドバー用：Council などから添え物として見る場合 =====
    def render_sidebar(self) -> None:
        manager = self._get_manager()
        history = manager.get_history()

        with st.sidebar.expander("📝 Narrator Manager Log", expanded=False):
            if not history:
                st.caption("（まだ Narrator の呼び出し履歴はありません）")
                return

            for idx, log in enumerate(reversed(history[-5:]), start=1):
                st.markdown(f"**[{idx}] {log.label} ({log.task_type})**")
                st.write(f"mode: `{log.mode_current}`")
                chosen = (log.judge_result or {}).get("chosen_model", "")
                st.write(f"chosen_model: `{chosen}`")
                st.markdown("---")

    # ===== 内部：1件分の詳細描画 =====
    def _render_log_item(self, log: NarratorCallLog, idx: int) -> None:
        st.markdown(f"#### [{idx}] {log.label} ({log.task_type})")
        st.write(f"- mode: `{log.mode_current}`")

        with st.expander("📨 Prompt (messages)", expanded=False):
            for m in log.messages:
                role = m.get("role", "?")
                content = m.get("content", "")
                st.markdown(f"- **{role}**:")
                st.code(content)

        # ------------------------------------------------------------
        # ★修正：Models result を「概要 + 詳細（status/error/traceback/call_kwargs）」で表示
        # ------------------------------------------------------------
        with st.expander("🤖 Models result (summary)", expanded=False):
            models = log.models_result or {}

            # 見せたい順（gpt52優先で先頭に）
            preferred_order = ["gpt52", "gpt51"]
            ordered_keys = []
            for k in preferred_order:
                if k in models:
                    ordered_keys.append(k)
            for k in models.keys():
                if k not in ordered_keys:
                    ordered_keys.append(k)

            for model_name in ordered_keys:
                info = models.get(model_name)
                if not isinstance(info, dict):
                    st.markdown(f"- **{model_name}**")
                    st.caption("  (info is not a dict)")
                    continue

                status = str(info.get("status") or "")
                text = (info.get("text") or "").strip()

                st.markdown(f"- **{model_name}**")
                if status:
                    st.markdown(f"    - status: `{status}`")

                # text は短くプレビュー
                if text:
                    preview = text[:200] + ("..." if len(text) > 200 else "")
                    st.markdown(f"    - text: {preview}")
                else:
                    st.markdown("    - text: （空）")

                # ★ここが本命：エラー系を必ず見える化
                err = info.get("error")
                if err:
                    st.markdown(f"    - error: `{str(err)[:400]}`")

                err_code = info.get("error_code")
                if err_code:
                    st.markdown(f"    - error_code: `{err_code}`")

                err_brief = info.get("error_brief")
                if err_brief:
                    st.markdown(f"    - error_brief: `{str(err_brief)[:200]}`")

                call_kwargs = info.get("call_kwargs")
                if call_kwargs:
                    with st.expander(f"    ⚙ call_kwargs ({model_name})", expanded=False):
                        st.json(call_kwargs)

                tb = info.get("traceback")
                if tb:
                    with st.expander(f"    🧯 traceback ({model_name})", expanded=False):
                        st.code(tb)

        # ------------------------------------------------------------
        # Judge
        # ------------------------------------------------------------
        with st.expander("⚖ Judge result", expanded=False):
            chosen = (log.judge_result or {}).get("chosen_model", "")
            st.write(f"chosen_model: `{chosen}`")

            chosen_text = ((log.judge_result or {}).get("chosen_text") or "").strip()
            if chosen_text:
                st.markdown("**chosen_text:**")
                st.markdown(chosen_text)

            # ★修正：JudgeAI3 の candidates 形式に合わせる（name/score/details）
            candidates = (log.judge_result or {}).get("candidates") or []
            if candidates:
                st.markdown("**candidates:**")
                for c in candidates:
                    name = c.get("name", c.get("model", "?"))
                    score = c.get("score", "?")
                    length = c.get("length", None)
                    status = c.get("status", "")

                    line = f"- `{name}` (score={score}"
                    if length is not None:
                        line += f", len={length}"
                    if status:
                        line += f", status={status}"
                    line += ")"
                    st.markdown(line)

                    details = c.get("details") or {}
                    if isinstance(details, dict):
                        pr = details.get("priority_rank", None)
                        if pr is not None and pr != 10**9:
                            st.caption(f"    priority_rank={pr}")

            reason = (log.judge_result or {}).get("reason")
            if reason:
                st.markdown("**reason:**")
                st.code(reason)

        with st.expander("🧾 Final text (used by NarratorAI)", expanded=True):
            st.markdown(log.final_text or "（空）")

        st.markdown("---")


def create_narrator_manager_view() -> NarratorManagerView:
    """ModeSwitcher 用のファクトリ."""
    return NarratorManagerView()
