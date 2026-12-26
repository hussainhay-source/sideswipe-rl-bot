"""
GSB Launcher — Autonomous Training Bot Launcher
===============================================

Windows desktop application that connects to an already-running BlueStacks
instance running Rocket League Sideswipe Offline Exhibition, and runs the
GSB PPO policy to control the player's car autonomously.

Workflow:
1. User manually starts BlueStacks and enters an Offline Exhibition match.
2. User selects the own-goal side of the screen (the screen convention; the
   accepted convention is "always defend right": own goal right, attack -X,
   simulator role orange) and the team colour (recorded only).  The opponent
   goal and the attack direction are derived (S4).
3. User ticks the per-run orientation confirmation and clicks START BOT.
4. Launcher attaches to the game window and runs LiveMatchRunner.  Control
   needs approved S2 runtime limits, S4 kickoff evidence and S5 calibration
   limits, read from live/approved_runtime_values.json (live/approved_values.py;
   written only after the operator approved measured values).  Without them
   START explains what is missing and starts nothing (S7).
5. User clicks KICKOFF at the kickoff countdown (the kickoff mark) and STOP BOT
   to stop.  During a run the launcher window never takes the focus from
   BlueStacks (live/run_controls.py), so both clicks work while BlueStacks
   stays in front.  F9 / F10 still work as optional extras; nothing needs them.

TEST RUN (NO KEYS) runs the same pipeline with live_input=False: capture,
detector, tracker, calibration, orientation and the policy run, the panel
shows which keys the bot WOULD press, and no key is ever sent.

No game starting, no navigation, no media saving — Simulator-like live control only.

Key safety (S1, Policy B — see live/safe_control.py):
* Keys are only pressed or released while BlueStacks is the foreground window;
  the launcher never brings BlueStacks to the front by itself.
* STOP BOT locks out all further key presses immediately.
* If keys are still held when control ends and BlueStacks is not in front,
  they stay pending: click the BlueStacks window once and they are released.
* "Close anyway" sends no input at all; any listed keys stay pressed until you
  press and release them on the physical keyboard.
* Known limitation: SendInput cannot target a window.  In the microseconds
  between the foreground check and the send, focus can move to another
  application, which then receives the key.  This is detected and logged,
  never prevented.
"""

from __future__ import annotations

import atexit
import json
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from typing import Any, Optional

# Add project root to sys.path before importing live.* modules
# This ensures the launcher works when launched from any directory
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from live.policy_runner import LiveMatchRunner, LiveMatchConfig, RunnerFactories
from live.run_controls import set_no_activate
from live import preflight_env
from live.approved_values import APPROVED_VALUES_PATH, apply_to, load_approved_values
from live.safe_control import ControlSession, closing_decision, is_safe_result
from live.orientation import convention_for_own_goal, orientation_from_config
from live.run_status import PANEL_FIELDS, build_panel, static_model_info
from live import approval_workflow as aw
from live.approved_values import write_operator_approval
from live.model_contract import checkpoint_training_arenas
from live.launcher_config import (
    LauncherConfig,
    TEAM_CHOICES,
    GOAL_CHOICES,
    FIELD_CHOICES,
    verify_checkpoint,
    load_config,
    load_config_checked,
    save_config,
    EXPECTED_SHA256,
)

CHECKPOINT_PATH = str(Path(__file__).resolve().parents[1] / "models" / "v10g_iter_000576" / "checkpoints" / "policy.npz")

UPDATE_INTERVAL_MS = 200  # UI refresh interval
LIVE_DECISION_HZ = 10.0  # policy decisions per second in launcher runs (held in between)
LIVE_FLOOR_PROBE = True  # numbers-only floor row profiles for GSB-VERTICAL-REFERENCE.md
LIVE_PAUSE_ON_FOCUS_LOSS = True  # GSB-FOCUS-PAUSE.md: pause instead of ending the run
PENDING_POLL_MS = 100  # Policy B release check while waiting (GUI thread)
REPORT_DIR = _PROJECT_ROOT / "live_artifacts"  # abandonment reports (diagnostics only)
APPROVED_VALUES_FILE = APPROVED_VALUES_PATH  # S2/S4/S5 approvals (read only; never written here)


class GSBLauncher(tk.Tk):
    """Main launcher window."""

    def __init__(self) -> None:
        super().__init__()
        self.title("GSB Launcher — live control (offline match; safety-gated)")
        self.geometry("1000x900")
        self.resizable(True, True)

        # State
        # S9: the Tk thread; every widget call from another thread is queued
        # (Tk is not thread-safe) and drained here, in order.
        self._main_thread = threading.current_thread()
        self._ui_queue: queue.Queue = queue.Queue()
        self._loading_config = False
        self._last_run_snapshot: Optional[dict] = None
        # S9: a missing / unreadable configuration is reported, never hidden.
        self.config, self._config_error = load_config_checked()
        # the operator-approved S2/S4/S5 values (read only; re-read at START)
        self.approved = load_approved_values(APPROVED_VALUES_FILE)
        self._run_live_input = True
        self.runner: Optional[LiveMatchRunner] = None
        self.runner_thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.metrics_queue: queue.Queue = queue.Queue()
        self.is_running = False
        # kickoff and stop are launcher buttons (no keyboard shortcut is needed);
        # during a run the window does not take the focus from BlueStacks
        self._no_activate_ok: Optional[bool] = None
        self.start_time: float = 0.0
        # S1: one ControlSession per run, created before the runner starts.
        self.session: Optional[ControlSession] = None
        self._closing = False
        self._closing_started = 0.0
        self._close_dialog: Optional[tk.Toplevel] = None
        self._last_alert: Optional[str] = None

        self._build_ui()
        self._load_config_into_ui()
        if self._config_error:
            self._log(f"[CONFIG] {self._config_error}")
        self._log(f"[CONFIG] checkpoint: {self._checkpoint_path()}")
        self._log(f"[APPROVALS] {self.approved.explain()}")
        self._poll_metrics()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        # Top: Configuration
        cfg_frame = ttk.LabelFrame(self, text="Match Configuration", padding=10)
        cfg_frame.pack(fill=tk.X, padx=10, pady=5)

        # Team
        ttk.Label(cfg_frame, text="Bot Team:").grid(row=0, column=0, sticky=tk.W, padx=5)
        self.team_var = tk.StringVar(value=self.config.team)
        ttk.Radiobutton(cfg_frame, text="Blue", variable=self.team_var, value="blue").grid(row=0, column=1, sticky=tk.W, padx=5)
        ttk.Radiobutton(cfg_frame, text="Orange", variable=self.team_var, value="orange").grid(row=0, column=2, sticky=tk.W, padx=5)

        # Own Goal
        ttk.Label(cfg_frame, text="Own Goal:").grid(row=1, column=0, sticky=tk.W, padx=5)
        self.own_goal_var = tk.StringVar(value=self.config.own_goal)
        ttk.Radiobutton(cfg_frame, text="Left", variable=self.own_goal_var, value="left").grid(row=1, column=1, sticky=tk.W, padx=5)
        ttk.Radiobutton(cfg_frame, text="Right", variable=self.own_goal_var, value="right").grid(row=1, column=2, sticky=tk.W, padx=5)

        # Opponent Goal
        ttk.Label(cfg_frame, text="Opponent Goal:").grid(row=2, column=0, sticky=tk.W, padx=5)
        # S4: the opponent goal is derived from the own goal (never an
        # independent input, so the two cannot contradict each other).
        self.opp_goal_var = tk.StringVar(value=self.config.opponent_goal)
        ttk.Radiobutton(cfg_frame, text="Left", variable=self.opp_goal_var, value="left",
                        state=tk.DISABLED).grid(row=2, column=1, sticky=tk.W, padx=5)
        ttk.Radiobutton(cfg_frame, text="Right", variable=self.opp_goal_var, value="right",
                        state=tk.DISABLED).grid(row=2, column=2, sticky=tk.W, padx=5)

        # Attack Direction (auto-calculated)
        self.attack_var = tk.StringVar(value="—")
        ttk.Label(cfg_frame, text="Attack Direction:").grid(row=3, column=0, sticky=tk.W, padx=5)
        self.attack_label = ttk.Label(cfg_frame, textvariable=self.attack_var, font=("TkDefaultFont", 9, "bold"))
        self.attack_label.grid(row=3, column=1, columnspan=2, sticky=tk.W, padx=5)

        self._update_attack_direction()

        # Bind changes
        for var in (self.team_var, self.own_goal_var, self.opp_goal_var):
            var.trace_add("write", lambda *_: self._on_config_changed())

        # Checkpoint info
        ck_frame = ttk.LabelFrame(cfg_frame, text="Checkpoint", padding=5)
        ck_frame.grid(row=4, column=0, columnspan=3, sticky=tk.EW, padx=5, pady=5)
        self.ck_label = ttk.Label(ck_frame, text="Checking...", font=("TkDefaultFont", 8))
        self.ck_label.grid(row=0, column=0, sticky=tk.W)
        self._update_checkpoint_label()

        # Field (first supervised run): S.C. Field is the only field with a
        # verified geometry; the legacy ref-span path is TEST RUN only.
        ttk.Label(cfg_frame, text="Field:").grid(row=0, column=3, sticky=tk.W, padx=(25, 5))
        self.field_var = tk.StringVar(value=getattr(self.config, "field", "scfield"))
        ttk.Radiobutton(cfg_frame, text="S.C. Field (verified geometry)", variable=self.field_var,
                        value="scfield").grid(row=0, column=4, sticky=tk.W, padx=5)
        ttk.Radiobutton(cfg_frame, text="Legacy / other arena (TEST RUN only)", variable=self.field_var,
                        value="basic_legacy").grid(row=1, column=4, sticky=tk.W, padx=5)
        self.field_var.trace_add("write", lambda *_: self._on_field_changed())
        ttk.Label(cfg_frame, text="Team colour is recorded only; the attack direction\n"
                                  "follows the own-goal side (Always Defend Right).",
                  foreground="gray").grid(row=2, column=3, columnspan=2, rowspan=2, sticky=tk.W, padx=(25, 5))
        ttk.Button(cfg_frame, text="CALIBRATION & APPROVALS", command=self._open_approvals,
                   width=28).grid(row=4, column=3, columnspan=2, sticky=tk.W, padx=(25, 5))

        # S4: per-run operator confirmation of the screen convention.  It is
        # never saved and is cleared after every start.
        self.orientation_confirm_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            cfg_frame,
            text="I confirm: in THIS match my own goal is on the side selected above, "
                 "and I will click KICKOFF at the kickoff countdown (BlueStacks stays in front)",
            variable=self.orientation_confirm_var,
        ).grid(row=5, column=0, columnspan=3, sticky=tk.W, padx=5, pady=(5, 0))
        # per-run acknowledgement: the checkpoint never learned the selected field
        self.accept_field_var = tk.BooleanVar(value=False)
        self.accept_field_check = ttk.Checkbutton(
            cfg_frame,
            text="I understand: this checkpoint was trained on ground-level goals (Basic/LongField), not on "
                 "S.C. Field's raised goal. It sees the real positions but may play poorly.",
            variable=self.accept_field_var,
        )
        self.accept_field_check.grid(row=6, column=0, columnspan=5, sticky=tk.W, padx=5, pady=(2, 0))

        # Middle: Control Buttons
        btn_frame = ttk.Frame(self, padding=10)
        btn_frame.pack(fill=tk.X, padx=10, pady=5)

        self.start_btn = ttk.Button(btn_frame, text="START BOT", command=self._start_bot, width=20)
        self.start_btn.pack(side=tk.LEFT, padx=5)

        # a full rehearsal of the run with live_input=False: nothing is sent
        self.test_btn = ttk.Button(btn_frame, text="TEST RUN (NO KEYS)", command=self._start_test_run, width=20)
        self.test_btn.pack(side=tk.LEFT, padx=5)

        # The run buttons are classic Tk buttons with takefocus=0, and during a
        # run the window is non-activating (live/run_controls.py): a click
        # reaches the button while BlueStacks stays in front (Policy B), so the
        # run continues and key releases reach BlueStacks at once.
        # KICKOFF = the operator's kickoff mark (what F9 did): it is accepted
        # only while the run waits for it and only opens the existing kickoff
        # evidence window; the orientation is confirmed by the evidence alone.
        self.kickoff_btn = tk.Button(btn_frame, text="KICKOFF", command=self._kickoff, width=14,
                                     state=tk.DISABLED, takefocus=0, font=("TkDefaultFont", 11, "bold"),
                                     bg="#1f6f1f", fg="white", activebackground="#2e8b2e",
                                     activeforeground="white", disabledforeground="#c8c8c8")
        self.kickoff_btn.pack(side=tk.LEFT, padx=5)

        self.stop_btn = tk.Button(btn_frame, text="STOP BOT", command=self._stop_bot, width=14,
                                  state=tk.DISABLED, takefocus=0, font=("TkDefaultFont", 11, "bold"),
                                  bg="#a01010", fg="white", activebackground="#c81e1e",
                                  activeforeground="white", disabledforeground="#c8c8c8")
        self.stop_btn.pack(side=tk.LEFT, padx=5)

        self.kickoff_var = tk.StringVar(value="Kickoff: click KICKOFF when the run asks for it")
        self.kickoff_label = ttk.Label(btn_frame, textvariable=self.kickoff_var)
        self.kickoff_label.pack(side=tk.LEFT, padx=15)

        # plain-language guidance: what is still needed / what the bot does
        guide = ttk.Frame(self, padding=(10, 0))
        guide.pack(fill=tk.X, padx=10)
        self.next_step_var = tk.StringVar(value="")
        ttk.Label(guide, textvariable=self.next_step_var, wraplength=900, justify=tk.LEFT,
                  foreground="#7a3e00").pack(anchor=tk.W)
        self.bot_var = tk.StringVar(value="Bot: not running")
        ttk.Label(guide, textvariable=self.bot_var, font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W, pady=(3, 0))
        ttk.Label(guide, text="STOP BOT stops the bot at once and releases every held key. During a run, clicking "
                              "KICKOFF or STOP BOT here does not take the focus from BlueStacks. (F10 also stops; "
                              "it is optional.)",
                  foreground="red").pack(anchor=tk.W, pady=(3, 0))

        # Bottom: Live Monitor
        mon_frame = ttk.LabelFrame(self, text="Live Monitor", padding=10)
        mon_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # S7 (I-23, I-25): one row per status field, each tagged VERIFIED /
        # CONFIGURED / UNAVAILABLE / BLOCKED from its real source
        # (live/run_status.py).  The old training-only metrics are gone.
        self.status_labels: dict[str, ttk.Label] = {}
        for row, (key, label) in enumerate(PANEL_FIELDS):
            ttk.Label(mon_frame, text=label + ":").grid(row=row, column=0, sticky=tk.NW, padx=5, pady=1)
            lbl = ttk.Label(mon_frame, text="—", foreground="gray", wraplength=620, justify=tk.LEFT)
            lbl.grid(row=row, column=1, sticky=tk.W, padx=5, pady=1)
            self.status_labels[key] = lbl
        self.metric_labels: dict[str, ttk.Label] = {}

        # Bottom: Log
        log_frame = ttk.LabelFrame(self, text="Log", padding=5)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        self.log_text = tk.Text(log_frame, height=8, wrap=tk.WORD, font=("Consolas", 9))
        self.log_text.pack(fill=tk.BOTH, expand=True)
        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.configure(yscrollcommand=scrollbar.set)

        # Status bar
        self.status_var = tk.StringVar(value="Idle — the Live control row says whether live control is possible")
        status_bar = ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    # ------------------------------------------------------------------
    # UI Logic
    # ------------------------------------------------------------------
    def _checkpoint_path(self) -> str:
        """S9: the one checkpoint source - the saved configuration (whose
        default is the Cycle 4 model).  Any other file fails the expected
        SHA-256 check before a run can start."""
        return str(self.config.checkpoint_path or CHECKPOINT_PATH)

    def _load_config_into_ui(self) -> None:
        # S9: showing the saved values must not save them again or derive a
        # screen convention (the variable traces would otherwise do both).
        self._loading_config = True
        try:
            self.team_var.set(self.config.team)
            self.own_goal_var.set(self.config.own_goal)
            self.opp_goal_var.set(self.config.opponent_goal)
        finally:
            self._loading_config = False
        self._update_attack_direction()
        self._update_checkpoint_label()

    def _update_attack_direction(self) -> None:
        # S4 (I-24): the attack direction follows the own goal side (screen x
        # is field x): own goal right -> attack -X (left), and vice versa.
        dir_val = -1.0 if self.own_goal_var.get() == "right" else 1.0
        direction_name = "+X (Right)" if dir_val > 0 else "-X (Left)"
        self.attack_var.set(f"{dir_val:+.1f} ({direction_name})")
        color = "green" if dir_val > 0 else "red"
        self.attack_label.configure(foreground=color)

    def _update_checkpoint_label(self) -> None:
        ok, msg = verify_checkpoint(self._checkpoint_path())
        self.ck_label.configure(text=msg, foreground="green" if ok else "red")

    def _on_config_changed(self) -> None:
        if self._loading_config:  # S9: loading is not an operator change
            self._update_attack_direction()
            return
        own = self.own_goal_var.get()
        derived_opponent = "left" if own == "right" else "right"
        if self.opp_goal_var.get() != derived_opponent:
            self.opp_goal_var.set(derived_opponent)  # re-enters via the trace
            return
        self._update_attack_direction()
        self.config.team = self.team_var.get()
        self.config.own_goal = own
        self.config.opponent_goal = derived_opponent
        self.config.screen_convention = convention_for_own_goal(own)
        save_config(self.config)

    def _on_gui_thread(self) -> bool:
        return threading.current_thread() is self._main_thread

    def _log(self, message: str) -> None:
        if not self._on_gui_thread():  # S9: never touch Tk from another thread
            self._ui_queue.put(("log", message))
            return
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.status_var.set(message)

    def _drain_ui_queue(self) -> None:
        """S9: apply the queued runner-thread UI updates, in order (GUI thread)."""
        while True:
            try:
                kind, value = self._ui_queue.get_nowait()
            except queue.Empty:
                return
            if kind == "log":
                self._log(value)
            elif kind == "run_state":
                self._set_run_state(value)
            elif kind == "run_finished":
                self._last_run_snapshot = value

    def _set_status(self, key: str, text: str, color: str = "black") -> None:
        if key in self.status_labels:
            self.status_labels[key].configure(text=text, foreground=color)

    def _set_metric(self, key: str, value: str) -> None:
        if key in self.metric_labels:
            self.metric_labels[key].configure(text=value)

    def _live_match_config(self, test_run: bool = False) -> LiveMatchConfig:
        """S7: the one configuration the runner is started with (also shown
        in the panel, so the panel cannot disagree with the run).

        Real input only ever uses the operator's approval file.  A TEST RUN
        without approvals rehearses the PROPOSED values (no key is sent; the
        panel labels the calibration "PROPOSED")."""
        field = getattr(getattr(self, "config", None), "field", "scfield")
        config = LiveMatchConfig(duration_s=0, max_frames=0, warmup_frames=5,
                                 expected_checkpoint_sha256=EXPECTED_SHA256,  # S6
                                 await_foreground=True,  # the launcher has the focus at START
                                 field=field)
        accept = getattr(self, "accept_field_var", None)
        config.accept_untrained_field = bool(accept.get()) if accept is not None else False
        # S.C. Field: the kickoff is detected automatically (the KICKOFF button
        # stays available); the orientation is still confirmed by the evidence
        config.auto_kickoff = field == "scfield"
        config.kickoff_retry_after_expiry = field == "scfield"
        # 10 decisions per second, each held until the next one (the key stays
        # down instead of flickering).  Measured in the simulator with the
        # deployed model (evaluation/live_conditions_probe.py): decision changes
        # 44 % -> 16 % of frames, ball chasing unchanged (12.2 -> 13.2 touches
        # vs Idle) and better under live-like conditions (8.1 -> 11.3).  The
        # safety gates still run on every frame.
        config.decision_hz = LIVE_DECISION_HZ
        config.floor_probe = LIVE_FLOOR_PROBE
        config.pause_on_focus_loss = LIVE_PAUSE_ON_FOCUS_LOSS
        approved_ok = self.approved.ok and (getattr(self.approved, "approved_field", None) or "basic_legacy") == field
        if approved_ok:
            config = apply_to(config, self.approved)  # only a complete, valid approval is used
        if test_run and not approved_ok and field == "scfield":
            try:
                proposals = aw.build_proposals()
                rl, ok, params = aw.proposed_values_for_test_run(proposals)
                config.runtime_limits, config.orientation_evidence = rl, ok
                config.scfield_calibration_proposal = params
                config.values_approved = False
            except Exception as exc:  # noqa: BLE001 - the rehearsal then runs without proposals
                self._log(f"[TEST RUN] proposals unavailable: {type(exc).__name__}: {exc}")
        return config

    def _on_field_changed(self) -> None:
        if self._loading_config:
            return
        value = self.field_var.get()
        if value in FIELD_CHOICES and value != getattr(self.config, "field", None):
            self.config.field = value
            save_config(self.config)
            self._log(f"[CONFIG] field: {value}")

    def _field_untrained(self) -> bool:
        """True when the checkpoint's training config does not list the selected field."""
        arenas, _source = checkpoint_training_arenas(Path(self._checkpoint_path()))
        return arenas is None or getattr(self.config, "field", "scfield") not in arenas

    def _model_info(self) -> dict:
        info = getattr(self, "_model_info_cache", None)
        if info is None:
            info = self._model_info_cache = static_model_info(self._checkpoint_path(), EXPECTED_SHA256)
        return info

    def _poll_metrics(self) -> None:
        """S7: refresh the panel from the structured status (run_status)."""
        self._drain_ui_queue()
        runner = self.runner
        try:
            snapshot = runner.status_snapshot() if (runner is not None and self.is_running) else None
            confirm = getattr(self, "orientation_confirm_var", None)
            panel = build_panel(
                launcher_config=self.config,
                live_config=self._live_match_config(),
                model_info=self._model_info(),
                orientation_confirmed=bool(confirm.get()) if confirm is not None else False,
                snapshot=snapshot,
                last_run=None if snapshot is not None else self._last_run_snapshot,
                config_error=self._config_error,
            )
            for key, field in panel.items():
                self._set_status(key, field.label(), field.colour)
            awaiting = bool(snapshot and snapshot.get("detector_ready") and snapshot.get("awaiting_kickoff_mark"))
            self.kickoff_btn.configure(state=tk.NORMAL if awaiting else tk.DISABLED)
            if snapshot is None:
                self.kickoff_var.set("Kickoff: click KICKOFF when the run asks for it")
            elif snapshot.get("kickoff_marked"):
                o = snapshot.get("orientation") or {}
                frames = (o.get("evidence_limits") or {}).get("kickoff_frames")
                self.kickoff_var.set(f"KICKOFF RECEIVED - kickoff evidence {o.get('evidence_frames', 0)}/{frames} "
                                     f"frames ({o.get('state')})")
            elif awaiting:
                auto = bool((snapshot.get("kickoff_mark") or {}).get("auto_kickoff_enabled"))
                self.kickoff_var.set("Waiting for the kickoff: detected automatically at the countdown "
                                     "(click KICKOFF only if it is not detected)" if auto else
                                     ">>> CLICK KICKOFF AT THE KICKOFF COUNTDOWN (BlueStacks stays in front) <<<")
            elif (snapshot.get("orientation") or {}).get("reason") == "orientation_evidence_not_approved":
                self.kickoff_var.set("Kickoff: not used in this run (kickoff evidence not approved)")
            elif snapshot.get("detector_ready"):
                self.kickoff_var.set("Kickoff: " + str((snapshot.get("orientation") or {}).get("state")))
            else:
                self.kickoff_var.set("Kickoff: not yet - detector loading")
            self.next_step_var.set(self._next_step_text(panel, snapshot))
            self.bot_var.set(self._bot_text(snapshot))
            if snapshot is not None:
                elapsed = time.perf_counter() - self.start_time
                self.status_var.set(
                    f"Running — {elapsed:.0f}s elapsed, {snapshot['frames']} frames, "
                    f"{snapshot['control_applies']} controls"
                )
        except Exception as exc:  # noqa: BLE001 - the panel must never stop polling
            self._set_status("run", f"[UNAVAILABLE] status error: {type(exc).__name__}", "gray")

        # S1: key-safety status from the shared session (thread-safe snapshot)
        session = self.session
        if session is not None:
            try:
                alert = session.status().get("alert")
                if alert != self._last_alert:
                    self._last_alert = alert
                    if alert:
                        self._log(f"[KEYS] {alert}")
                if alert:
                    self.status_var.set(alert)
            except Exception:
                pass

        self.after(UPDATE_INTERVAL_MS, self._poll_metrics)

    def _set_run_state(self, running: bool) -> None:
        if not self._on_gui_thread():  # S9
            self._ui_queue.put(("run_state", running))
            return
        self.is_running = running
        self.start_btn.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.test_btn.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.stop_btn.configure(state=tk.NORMAL if running else tk.DISABLED)
        self.kickoff_btn.configure(state=tk.DISABLED)  # enabled only while the run waits for the kickoff
        self._set_run_buttons_focusless(running)

    def _set_run_buttons_focusless(self, running: bool) -> None:
        """During a run the launcher window does not become the foreground window
        when clicked (KICKOFF / STOP BOT keep BlueStacks in front); restored after."""
        try:
            self.update_idletasks()
            hwnd = int(self.wm_frame(), 16)
        except Exception:  # noqa: BLE001
            hwnd = 0
        ok = bool(hwnd) and set_no_activate(hwnd, running)
        if running:
            self._no_activate_ok = ok
            if not ok:
                self._log("[RUN] warning: the launcher window could not be made non-activating; a click on "
                          "KICKOFF or STOP BOT may move the focus (the run then ends and keys are released)")

    def _kickoff(self) -> None:
        """The KICKOFF button: the operator's kickoff mark (replaces F9).  The
        runner accepts it only while the run waits for the mark; it opens the
        existing kickoff-evidence window - the orientation is CONFIRMED only by
        the consecutive valid frames.  Sends nothing."""
        runner = self.runner
        if runner is None or not self.is_running:
            return
        if runner.request_kickoff("button"):
            self.kickoff_btn.configure(state=tk.DISABLED)
            self.kickoff_var.set("KICKOFF RECEIVED - checking the kickoff positions...")
            self._log("[KICKOFF] button: kickoff mark sent to the runner")
        else:
            self.kickoff_var.set("KICKOFF not accepted: the run is not waiting for the kickoff mark")
            self._log("[KICKOFF] button refused: the run is not waiting for the kickoff mark")

    # ------------------------------------------------------------------
    # Start / Stop
    # ------------------------------------------------------------------
    def live_blockers(self, confirmed: bool) -> list[str]:
        """Everything that prevents a LIVE start, in plain language."""
        out: list[str] = []
        if self._config_error:
            out.append(f"The launcher configuration file has a problem: {self._config_error}")
        if not self.approved.ok:
            if not self.approved.exists:
                out.append("No approved values yet (timing limits, kickoff evidence, S.C. Field calibration). "
                           "Do one TEST RUN (NO KEYS) during an Offline Exhibition match, then open "
                           "CALIBRATION & APPROVALS, review the proposed and measured values, and approve them.")
            else:
                out.append("The approved values file was refused, so nothing in it is used: "
                           + "; ".join(self.approved.problems))
        field = getattr(self.config, "field", "scfield")
        if field != "scfield":
            out.append("Live control runs only on S.C. Field (the only field with a verified geometry). "
                       "Select S.C. Field.")
        elif self.approved.ok and self.approved.approved_field != "scfield":
            out.append("The approved values are not for S.C. Field. Open CALIBRATION & APPROVALS and approve "
                       "the S.C. Field values.")
        _o, problems = orientation_from_config(self.config, operator_confirmed=True)
        problems = sorted(set(problems + self.config.orientation_problems()))
        if problems:
            out.append("The own-goal side setting is invalid: " + ", ".join(problems))
        if not confirmed:
            out.append("Tick the confirmation box for THIS match (own goal side, KICKOFF at the countdown).")
        accept = getattr(self, "accept_field_var", None)
        if field == "scfield" and self._field_untrained() and not (accept is not None and accept.get()):
            out.append("Tick the acknowledgement that this checkpoint was not trained on S.C. Field.")
        return out

    def _next_step_text(self, panel: dict, snapshot: Optional[dict]) -> str:
        if snapshot is not None:
            if snapshot.get("stage") == "setup:await_foreground":
                return (">>> CLICK THE BLUESTACKS WINDOW NOW: the run waits until it is in front "
                        "(nothing is sent while waiting; STOP BOT cancels) <<<")
            if not snapshot.get("live_input"):
                return ("TEST RUN: no key is ever sent. Click KICKOFF at the kickoff countdown; watch the Bot line "
                        "and the panel; STOP BOT stops it.")
            return ("LIVE RUN: click KICKOFF at the kickoff countdown. The bot sends keys only while every gate "
                    "passes. STOP BOT stops it at once and releases every key.")
        blockers = self.live_blockers(confirmed=True)
        if blockers:
            return "Live control not possible yet: " + " | ".join(blockers)
        return ("Live control possible after the per-run confirmation. Click START BOT, click BlueStacks, "
                "then click KICKOFF here at the kickoff countdown.")

    @staticmethod
    def _bot_text(snapshot: Optional[dict]) -> str:
        if snapshot is None:
            return "Bot: not running"
        keys = snapshot.get("intended_keys")
        wants = "—" if keys is None else ("nothing" if not keys else " + ".join(keys))
        if not snapshot.get("live_input"):
            sending = "NO (test run: keys are never sent)"
        elif snapshot.get("last_release_reason"):
            sending = f"NO (held back: {snapshot['last_release_reason']})"
        elif snapshot.get("control_applies"):
            sending = "YES"
        else:
            sending = "not yet"
        return f"Bot wants: {wants}   |   sending keys: {sending}"

    def _start_test_run(self) -> None:
        """A full rehearsal (live_input=False): never sends a key."""
        self._start_bot(test_run=True)

    def _start_bot(self, test_run: bool = False) -> None:
        if self.is_running:
            return
        # S9: a previous run that is still stopping blocks a new start.
        if self.runner_thread is not None and self.runner_thread.is_alive():
            messagebox.showerror("Still stopping",
                                 "The previous run is still finishing its cleanup. Start is disabled "
                                 "until it has ended.")
            return

        # S4: the orientation of this run.  The operator confirms the selected
        # own-goal side for every run; that confirmation also records the
        # screen convention explicitly (it is never taken from a default).
        confirmed = bool(self.orientation_confirm_var.get())
        self.approved = load_approved_values(APPROVED_VALUES_FILE)  # the file may have been added meanwhile
        if not test_run:
            blockers = self.live_blockers(confirmed)
            if blockers:
                messagebox.showerror("Live control not possible yet",
                                     "START BOT sends real keys, so every requirement must be met:\n\n- "
                                     + "\n- ".join(blockers))
                self._log("[START] refused: " + " | ".join(blockers))
                return
        if confirmed:
            self.config.screen_convention = convention_for_own_goal(self.own_goal_var.get())
            save_config(self.config)
        self._run_is_test = bool(test_run)
        orientation, problems = orientation_from_config(self.config, operator_confirmed=confirmed)
        problems = sorted(set(problems + self.config.orientation_problems()))
        if not confirmed and not test_run:
            problems.append("confirm the own-goal side for this match (checkbox)")
        if problems:
            messagebox.showerror("Invalid Configuration",
                                 "Live control needs a confirmed, consistent orientation:\n- " + "\n- ".join(problems))
            return
        # automatic preflight of the game window (read-only; S.C. Field)
        preview = self._live_match_config(test_run=test_run)
        if getattr(preview, "field", None) == "scfield":
            params = (getattr(preview, "scfield_calibration", None)
                      or getattr(preview, "scfield_calibration_proposal", None))
            pre = preflight_env.check_game_window(params)
            self._log("[PREFLIGHT] " + pre.text())
            if not pre.ok:
                if not test_run:
                    messagebox.showerror("Preflight", "START BOT checked the game window first:\n\n- "
                                         + "\n- ".join(pre.problems))
                    return
                self._log("[PREFLIGHT] TEST RUN continues (no key is sent); the calibration will report it")
        self.orientation_confirm_var.set(False)  # one confirmation per run
        self._run_config = self._live_match_config(test_run=test_run)  # fixed for this run
        self.accept_field_var.set(False)  # one acknowledgement per run

        # Verify checkpoint
        ok, msg = verify_checkpoint(self._checkpoint_path())
        if not ok:
            messagebox.showerror("Checkpoint Error", msg)
            return

        # S1: never start while a previous session still owns keys.
        previous = self.session
        if previous is not None and previous.status().get("owned_keys"):
            messagebox.showerror(
                "Keys still held",
                (previous.status().get("alert") or "Bot-owned keys are still held.")
                + "\n\nStart is disabled until they are released.",
            )
            return

        self._run_live_input = not test_run
        self._log("Starting a TEST RUN (no keys are sent)..." if test_run else "Starting LiveMatchRunner (LIVE)...")
        self._last_run_snapshot = None
        self._set_run_state(True)
        self.start_time = time.perf_counter()

        # One ControlSession per run, created before the runner starts.
        if previous is not None:
            self._unregister_atexit(previous)
        self.session = ControlSession(report_dir=REPORT_DIR)
        atexit.register(self.session.atexit_fallback)

        # Start runner in background thread (daemon by design: it is stopped
        # and joined on every normal close path; see on_closing / atexit).
        self.stop_event.clear()
        self.runner_thread = threading.Thread(
            target=self._run_training, args=(self.session, orientation, self._checkpoint_path(), not test_run),
            name="gsb-runner", daemon=True
        )
        self.runner_thread.start()

    # ------------------------------------------------------------------
    # Calibration & approvals (the operator approves; nothing is automatic)
    # ------------------------------------------------------------------
    def _open_approvals(self) -> None:
        if self.is_running:
            messagebox.showinfo("Calibration & approvals", "Stop the run first.")
            return
        try:
            proposals = aw.build_proposals()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Calibration & approvals", f"Proposals unavailable: {type(exc).__name__}: {exc}")
            return
        win = tk.Toplevel(self)
        win.title("GSB — Calibration & approvals (operator decision)")
        win.geometry("1400x860")
        win.transient(self)
        head = ("Every value below is a PROPOSAL with its source. Nothing is approved until you click APPROVE "
                "and confirm. Live control (START BOT) uses only approved values; TEST RUN rehearses the "
                "proposals and never sends a key.\n")
        if proposals.measured:
            head += "Measurement: " + proposals.measurement_summary() + "."
            if proposals.evidence_basis == "existing_recordings":
                head += (" CURRENT = today's detection/tracking pipeline; LEGACY = older pipeline, used as bounds "
                         "only (labelled on every value).")
        else:
            head += ("MISSING: a TEST RUN measurement. Start an Offline Exhibition match on S.C. Field, tick the "
                     "confirmation box, click TEST RUN (NO KEYS), click KICKOFF at a kickoff, let it run about 2 "
                     "minutes, then STOP and come back here.")
        ttk.Label(win, text=head, wraplength=1100, justify=tk.LEFT,
                  foreground="#7a3e00" if not proposals.measured else "black").pack(anchor=tk.W, padx=10, pady=6)
        if proposals.problems:
            ttk.Label(win, text="Open items: " + " | ".join(proposals.problems), wraplength=1100,
                      foreground="red", justify=tk.LEFT).pack(anchor=tk.W, padx=10)
        counts: dict[str, int] = {}
        for item in proposals.items:
            counts[item.decision] = counts.get(item.decision, 0) + 1
        verdict = ", ".join(f"{n} {d}" for d, n in sorted(counts.items()))
        blocked = proposals.unresolved
        ttk.Label(win, text=f"{len(proposals.items)} values: {verdict}. "
                            + ("BLOCKED: " + ", ".join(i.name for i in blocked) + " (REJECT / UNRESOLVED)"
                               if blocked else "No value is rejected or unresolved."),
                  foreground="red" if blocked else "green", font=("TkDefaultFont", 9, "bold")).pack(
            anchor=tk.W, padx=10)
        frame = ttk.Frame(win)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        canvas = tk.Canvas(frame)
        bar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor=tk.NW)
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        entries: dict[tuple[str, str], tk.StringVar] = {}
        decision_colour = {"APPROVE": "green", "CHANGE": "blue", "REJECT": "red", "UNRESOLVED": "red"}
        titles = ("Group", "Value", "Proposed (editable)", "Unit", "Decision", "Evidence",
                  "Why / if wrong", "Measured / source")
        for col, title in enumerate(titles):
            ttk.Label(inner, text=title, font=("TkDefaultFont", 9, "bold")).grid(row=0, column=col, sticky=tk.W, padx=4)
        small = ("TkDefaultFont", 8)
        for row, item in enumerate(proposals.items, start=1):
            ttk.Label(inner, text=item.group, font=small).grid(row=row, column=0, sticky=tk.NW, padx=4)
            ttk.Label(inner, text=item.name).grid(row=row, column=1, sticky=tk.NW, padx=4)
            var = tk.StringVar(value="" if item.proposed is None else str(item.proposed))
            entries[(item.group, item.name)] = var
            ttk.Entry(inner, textvariable=var, width=10).grid(row=row, column=2, sticky=tk.NW, padx=4)
            ttk.Label(inner, text=item.unit, font=small).grid(row=row, column=3, sticky=tk.NW, padx=4)
            ttk.Label(inner, text=item.decision, foreground=decision_colour.get(item.decision, "red"),
                      font=("TkDefaultFont", 8, "bold")).grid(row=row, column=4, sticky=tk.NW, padx=4)
            ttk.Label(inner, text=item.evidence, wraplength=150, font=small,
                      foreground="#7a3e00" if "LEGACY" in item.evidence else "black").grid(
                row=row, column=5, sticky=tk.NW, padx=4)
            ttk.Label(inner, text=f"{item.reason}" + "\n" + f"If wrong: {item.risk}", wraplength=380,
                      font=small).grid(row=row, column=6, sticky=tk.NW, padx=4)
            ttk.Label(inner, text=(item.measured or item.basis)
                      + (("  WARNING: " + item.warning) if item.warning else ""),
                      wraplength=300, font=small,
                      foreground="red" if item.warning else "black").grid(row=row, column=7, sticky=tk.NW, padx=4)
        buttons = ttk.Frame(win)
        buttons.pack(fill=tk.X, padx=10, pady=8)

        reviewed = tk.BooleanVar(value=False)

        def approve() -> None:
            if not reviewed.get():
                messagebox.showerror("Not approved", "Tick the box confirming that you reviewed every value first.",
                                     parent=win)
                return
            edited = {k: v.get() for k, v in entries.items()}
            record, problems = aw.approval_record(proposals, edited, notes="approved in the GSB launcher")
            if record is None:
                messagebox.showerror("Not approved", "Nothing was written:\n- " + "\n- ".join(problems), parent=win)
                return
            summary = "\n".join(f"{i.group}: {i.name} = {edited[(i.group, i.name)] or 'none'}"
                                 for i in proposals.items)
            if not messagebox.askyesno(
                    "Approve these values?",
                    "You are approving these values for LIVE control on S.C. Field. Review every line:\n\n"
                    + summary + "\n\nWrite live/approved_runtime_values.json now?", parent=win):
                return
            ok, problems, backup = write_operator_approval(record, APPROVED_VALUES_FILE)
            if not ok:
                messagebox.showerror("Refused", "The approval file was refused:\n- " + "\n- ".join(problems),
                                     parent=win)
                return
            self.approved = load_approved_values(APPROVED_VALUES_FILE)
            self._log(f"[APPROVALS] operator approval written: {APPROVED_VALUES_FILE}"
                      + (f" (previous kept as {backup})" if backup else "") + f" -> {self.approved.explain()}")
            win.destroy()

        ttk.Checkbutton(buttons, text="I reviewed every value, its evidence (CURRENT / LEGACY) and its decision",
                        variable=reviewed).pack(side=tk.LEFT, padx=5)
        approve_btn = ttk.Button(buttons, text="APPROVE THESE VALUES", command=approve)
        approve_btn.pack(side=tk.LEFT, padx=5)
        if not proposals.measured or proposals.scfield_params is None or proposals.unresolved:
            approve_btn.configure(state=tk.DISABLED)
        ttk.Button(buttons, text="Close (approve nothing)", command=win.destroy).pack(side=tk.LEFT, padx=5)

    @staticmethod
    def _unregister_atexit(session: ControlSession) -> None:
        try:
            atexit.unregister(session.atexit_fallback)
        except Exception:
            pass

    def _run_training(self, session: ControlSession, orientation: Any = None,
                      checkpoint: str = CHECKPOINT_PATH, live_input: bool = True) -> None:
        """Run LiveMatchRunner in the background thread.  Every UI update from
        here is queued for the GUI thread (S9)."""
        self._log("[RUNNER] Thread starting...")
        runner = None
        try:
            self._log("[RUNNER] Creating LiveMatchRunner...")
            runner = LiveMatchRunner(
                checkpoint=Path(checkpoint),
                config=getattr(self, "_run_config", None) or self._live_match_config(test_run=not live_input),  # S6 / S7: one source
                live_input=bool(live_input),  # False = TEST RUN: never sends a key
                greedy=True,
                session=session,
                orientation=orientation,
                # kickoff and stop are buttons: no keyboard listener; everything
                # else uses the real defaults (F9 / F10 key state stay optional)
                factories=RunnerFactories(keyboard_listener=False),
            )
            self.runner = runner
            self._log(f"Runner created: {type(runner).__name__}")
            self._log("[RUNNER] Calling runner.run()...")
            runner.run()
            metrics = runner.metrics
            if metrics.aborted:  # S9: a refused / aborted run is not "normal"
                self._log(f"[RUNNER] run refused or aborted: {metrics.abort_reason}")
            else:
                self._log("[RUNNER] run ended")
        except Exception as exc:
            self._log(f"Runner error: {type(exc).__name__}: {exc}")
            import traceback
            self._log(f"Traceback: {traceback.format_exc()}")
        finally:
            if runner is not None:
                try:
                    self._ui_queue.put(("run_finished", runner.status_snapshot()))
                except Exception:  # noqa: BLE001 - status is best effort
                    pass
                self._write_run_record(runner, session, bool(live_input))
            self.runner = None
            self._set_run_state(False)
            result = session.key_safety_result
            if result is not None:
                self._log(f"[KEYS] key safety: {result.outcome} ({result.reason})")
            self._log("[RUNNER] Thread finished")

    def _write_run_record(self, runner: Any, session: ControlSession, live_input: bool) -> None:
        """Numbers only (timings, counters, reasons): the evidence a later
        approval needs.  A new file per run; never overwritten; no media."""
        try:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            folder = Path(REPORT_DIR) / "launcher_runs"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"run_{stamp}_{'live' if live_input else 'test'}.json"
            n = 1
            while path.exists():
                n += 1
                path = folder / f"run_{stamp}_{'live' if live_input else 'test'}_{n}.json"
            metrics = runner.metrics
            to_dict = getattr(metrics, "to_dict", None)
            result = session.key_safety_result
            record = {
                "live_input": live_input, "media_saved": False,
                "approved_values": self.approved.ok,
                "metrics": to_dict() if callable(to_dict) else {"aborted": getattr(metrics, "aborted", None),
                                                                "abort_reason": getattr(metrics, "abort_reason", None)},
                "final_status": runner.status_snapshot(),
                "key_safety": None if result is None else result.to_dict(),
            }
            with path.open("x", encoding="utf-8") as fh:
                json.dump(record, fh, indent=1, default=str)
            self._log(f"[RUN] record written: {path}")
        except Exception as exc:  # noqa: BLE001 - a record never affects the run or its cleanup
            self._log(f"[RUN] record not written: {type(exc).__name__}: {exc}")

    def _stop_bot(self) -> None:
        if not self.is_running:
            return

        # S1: Stop only requests a stop and locks out key presses; the runner
        # thread performs key safety and cleanup.  No input is sent from here.
        session = self.session
        if session is not None:
            lockout = session.request_stop("user_stop")
            self._log(f"Stop requested (key lockout confirmed: {lockout.confirmed}).")
        self.stop_event.set()
        # S9: Start stays disabled until the runner thread has finished its
        # cleanup (it re-enables it); only Stop is disabled here.
        self.stop_btn.configure(state=tk.DISABLED)
        self._log("Stop requested by user; waiting for the runner to finish cleanup.")

    # ------------------------------------------------------------------
    # Closing (S1): Wait = Policy B release; Close anyway = no input at all
    # ------------------------------------------------------------------
    def on_closing(self) -> None:
        session = self.session
        if session is None:
            self.destroy()
            return
        if self._closing:
            return
        self._closing = True
        session.request_stop("window_close")
        self.stop_event.set()
        self._closing_started = time.monotonic()
        self._log("Closing: waiting for the runner to stop...")
        self.after(PENDING_POLL_MS, self._closing_tick)

    def _closing_tick(self) -> None:
        session = self.session
        if session is None:
            self._finish_close()
            return
        decision = closing_decision(
            session.status(), waited_s=time.monotonic() - self._closing_started
        )
        if decision == "wait_runner":
            self.after(PENDING_POLL_MS, self._closing_tick)
        elif decision == "close_now":
            self._finish_close()
        else:
            self._show_close_dialog(decision)

    def _show_close_dialog(self, decision: str) -> None:
        session = self.session
        status = session.status() if session is not None else {}
        dialog = tk.Toplevel(self)
        dialog.title("GSB — keys still held")
        dialog.transient(self)
        self._close_dialog = dialog
        if decision == "orphaned":
            text = (status.get("alert") or "BlueStacks closed while keys were held.") + (
                "\n\nNothing more can be released by GSB. Click Close; then press and "
                "release each listed key on the physical keyboard."
            )
        else:
            stuck = (
                f"\nThe runner has not stopped (stage: {status.get('stage')}).\n"
                if decision == "ask_user_runner_stuck" else "\n"
            )
            text = (status.get("alert") or "Bot-owned keys are still held.") + stuck + (
                "\nWait: click the BlueStacks window once; the keys will be released "
                "and this window will close.\n"
                "Close anyway: no input is sent; the listed keys stay pressed until you "
                "press and release them on the physical keyboard."
            )
        ttk.Label(dialog, text=text, wraplength=460, justify=tk.LEFT).pack(padx=12, pady=10)
        buttons = ttk.Frame(dialog)
        buttons.pack(pady=8)
        if decision == "orphaned":
            ttk.Button(buttons, text="Close", command=lambda: self._abandon_and_close("orphaned")).pack(
                side=tk.LEFT, padx=6
            )
        else:
            ttk.Button(buttons, text="Wait", command=self._start_pending_wait).pack(side=tk.LEFT, padx=6)
            ttk.Button(
                buttons, text="Close anyway",
                command=lambda: self._abandon_and_close("user_close_anyway"),
            ).pack(side=tk.LEFT, padx=6)

    def _start_pending_wait(self) -> None:
        self._log("Waiting: click the BlueStacks window once to release the keys.")
        self.after(PENDING_POLL_MS, self._pending_tick)

    def _pending_tick(self) -> None:
        session = self.session
        if session is None or session.abandoned:
            return
        result = session.poll_once()
        if is_safe_result(result):
            self._log(f"[KEYS] {result.outcome}: all bot-owned keys released and verified.")
            self._finish_close()
            return
        if result.reason == "orphaned":
            if self._close_dialog is not None:
                self._close_dialog.destroy()
                self._close_dialog = None
            self._show_close_dialog("orphaned")
            return
        self.after(PENDING_POLL_MS, self._pending_tick)

    def _abandon_and_close(self, reason: str) -> None:
        session = self.session
        if session is not None:
            report = session.abandon(reason)
            self._log(f"[KEYS] Abandoned ({reason}); no input sent. Report: {report.path or report.written_to}")
            keys = [k.get("name") for k in report.data.get("keys", [])]
            if keys:
                messagebox.showwarning(
                    "Keys left held",
                    "No key was released. Press and release each of these keys on the "
                    "physical keyboard: " + ", ".join(str(k) for k in keys),
                )
            self._unregister_atexit(session)  # the report has been written once
        self.destroy()

    def _finish_close(self) -> None:
        session = self.session
        if session is not None and not session.status().get("owned_keys"):
            self._unregister_atexit(session)
        self.destroy()


def main() -> None:
    app = GSBLauncher()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()


if __name__ == "__main__":
    main()