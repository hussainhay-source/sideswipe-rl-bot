from __future__ import annotations

from types import SimpleNamespace

from live.preflight.checks import (
    _controller_snapshot,
    _keymap_snapshot,
    _record_key_event,
    _tracked_player,
)


def _player(track_id: int = 7, present: bool = True):
    return SimpleNamespace(
        track_id=track_id,
        namespace="car",
        role="player",
        bbox=(1.0, 2.0, 3.0, 4.0),
        center_px=(2.0, 3.0),
        confidence=0.9,
        status="measured",
        age_frames=1,
        hits=5,
        present=present,
        track_key=f"car:{track_id}",
    )


def test_tracked_player_selected_not_first_car():
    tracking = SimpleNamespace(
        player=_player(7),
        opponent=_player(9),
        player_opponent_same=False,
    )
    player, present, conflict = _tracked_player(tracking)
    assert present is True
    assert conflict is False
    assert player is tracking.player
    assert player.track_id == 7
    assert player.track_id != tracking.opponent.track_id


def test_identity_conflict_or_missing_player_rejected():
    missing = SimpleNamespace(player=None, player_opponent_same=False)
    conflict = SimpleNamespace(player=_player(), player_opponent_same=True)
    assert _tracked_player(missing) == (None, False, False)
    assert _tracked_player(conflict) == (None, False, True)


def test_key_event_recorded_in_ram_without_send_input():
    keymap = SimpleNamespace(
        scheme_name="Default",
        move_up="W",
        move_down="S",
        move_left="A",
        move_right="D",
        jump="Space",
        boost="Shift",
        source_path="test",
    )
    controller = SimpleNamespace(
        keymap=keymap,
        allow_live_input=False,
        require_foreground=True,
        closed=False,
        applied_count=0,
        _pressed=set(),
        last_intent=None,
    )
    intent = SimpleNamespace(steer=0.0, move_y=1.0, jump=True, boost=False, release_all=False, timestamp_s=None)
    events: list[dict] = []
    _record_key_event(events, controller, intent, phase="second_press", now_s=0.42)
    assert len(events) == 1
    event = events[0]
    assert event["phase"] == "second_press"
    assert event["key_intent"]["move_y"] == 1.0
    assert event["key_intent"]["jump"] is True
    assert event["keymap"]["move_up"] == "W"
    assert event["keymap"]["jump"] == "Space"
    assert event["dry_run"] is True
    assert event["send_input_called"] is False
    assert event["controller_before"]["applied_count"] == 0


def test_controller_snapshot_and_keymap_read_only():
    keymap = SimpleNamespace(
        scheme_name="Default",
        move_up="W",
        move_down="S",
        move_left="A",
        move_right="D",
        jump="Space",
        boost="Shift",
        source_path="x",
    )
    controller = SimpleNamespace(
        keymap=keymap,
        allow_live_input=False,
        require_foreground=True,
        closed=False,
        applied_count=3,
        _pressed={32, 87},
        last_intent=SimpleNamespace(steer=0.0, move_y=1.0, jump=True, boost=False, release_all=False, timestamp_s=1.0),
    )
    snap = _controller_snapshot(controller)
    assert snap["allow_live_input"] is False
    assert snap["dry_run"] is True
    assert snap["applied_count"] == 3
    assert snap["pressed_vks"] == [32, 87]
    assert snap["last_intent"]["jump"] is True
    assert snap["keymap"] == _keymap_snapshot(controller)
