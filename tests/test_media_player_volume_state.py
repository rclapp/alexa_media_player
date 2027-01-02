"""Tests for showing a volume set from Home Assistant at once.

Amazon's push confirming a volume change can take several seconds, and the
push for an earlier change can arrive after a later one. The level we set is
written at once, and reports that disagree with it are held until one confirms
it, the command fails or PENDING_VOLUME_SECONDS pass.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from test_media_player_edges import SERIAL, _client, _hass_with_account, _track_tasks

from custom_components.alexa_media import media_player as mp


def _volume_push(level: int, **extra) -> dict:
    return {
        "player_state": {
            "dopplerId": {"deviceSerialNumber": SERIAL},
            "volumeSetting": level,
            **extra,
        }
    }


class Player:
    """A client with its background tasks and volume timers under control."""

    def __init__(self) -> None:
        self.hass, self.runtime = _hass_with_account()
        self.tasks = _track_tasks(self.hass)
        self.client = _client(hass=self.hass)
        self.runtime["login_obj"] = self.client._login
        self.runtime["websocket_commands"] = {"PUSH_AUDIO_PLAYER_STATE": 1}
        self.client._media_vol_level = 0.30
        self.timers: list[tuple] = []

    def call_later(self, _hass, delay, action):
        """Record a timer, and return its cancel function."""
        cancel = MagicMock()
        self.timers.append((delay, action, cancel))
        return cancel

    async def drain(self) -> None:
        """Run the background tasks, and drop their errors as hass would."""
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks.clear()

    async def set_volume(self, level: float) -> None:
        """Set the level and let the command reach Amazon."""
        await self.client.async_set_volume_level(level)
        await self.drain()

    async def mute(self, mute: bool) -> None:
        """Mute or unmute and let the command reach Amazon."""
        await self.client.async_mute_volume(mute)
        await self.drain()

    async def expire(self) -> None:
        """Fire the timer of the last volume command."""
        delay, action, _cancel = self.timers[-1]
        assert delay == mp.PENDING_VOLUME_SECONDS
        action(None)
        await self.drain()


@pytest.fixture(name="push")
def push_fixture():
    """Return whether Amazon pushes changes, or the client polls."""
    return True


@pytest.fixture
def player(push):
    """Return a player showing 30%."""
    result = Player()
    with (
        patch.object(mp, "is_http2_enabled", return_value=push),
        patch.object(mp, "async_call_later", side_effect=result.call_later),
    ):
        yield result


@pytest.mark.asyncio
async def test_set_volume_writes_state_at_once(player):
    """The new level is written before the command or Amazon's push lands."""
    client = player.client
    await client.async_set_volume_level(0.33)

    assert client.volume_level == pytest.approx(0.33)
    client.async_schedule_update_ha_state.assert_called_once_with()
    client.alexa_api.set_volume.assert_not_awaited()
    await player.drain()
    client.alexa_api.set_volume.assert_awaited_once_with(0.33)


@pytest.mark.asyncio
async def test_late_push_of_earlier_level_is_ignored(player):
    """Up then down: the push for the first change must not undo the second."""
    client = player.client
    await player.set_volume(0.33)
    await player.set_volume(0.31)
    player.timers[0][2].assert_called_once_with()

    await client._handle_event(_volume_push(33))
    assert client.volume_level == pytest.approx(0.31)

    # The confirming push ends the wait.
    await client._handle_event(_volume_push(31))
    assert client.volume_level == pytest.approx(0.31)
    assert client._pending_volume is None
    player.timers[1][2].assert_called_once_with()

    # Later changes made elsewhere come through as before.
    await client._handle_event(_volume_push(45))
    assert client.volume_level == pytest.approx(0.45)


@pytest.mark.asyncio
async def test_held_push_is_applied_when_no_confirmation_comes(player):
    """A change made on the device during the wait shows up after it."""
    client = player.client
    await player.set_volume(0.40)
    await client._handle_event(_volume_push(25))
    assert client.volume_level == pytest.approx(0.40)
    client.async_schedule_update_ha_state.reset_mock()

    await player.expire()

    assert client.volume_level == pytest.approx(0.25)
    client.async_schedule_update_ha_state.assert_called_once_with()
    assert client._pending_volume is None


@pytest.mark.asyncio
async def test_level_is_kept_when_nothing_was_reported(player):
    """Without any report the level we set stays, and later ones apply."""
    client = player.client
    await player.set_volume(0.40)
    await player.expire()
    assert client.volume_level == pytest.approx(0.40)

    await client._handle_event(_volume_push(25))
    assert client.volume_level == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_timer_of_a_replaced_command_does_nothing(player):
    """A timer that fires late must not end the wait of a newer command."""
    client = player.client
    await player.set_volume(0.40)
    await player.set_volume(0.50)
    player.timers[0][1](None)

    assert client._pending_volume.level == pytest.approx(0.50)
    assert client.volume_level == pytest.approx(0.50)


@pytest.mark.asyncio
@pytest.mark.parametrize("push", [False])
async def test_polling_reads_again_after_the_wait(player):
    """A poll that ran before the change landed is not used as the result."""
    client = player.client

    async def _poll():
        client._set_attrs({"volume": {"volume": 30, "muted": False}})

    client.async_update = AsyncMock(side_effect=_poll)
    await player.set_volume(0.40)
    assert client.volume_level == pytest.approx(0.40)
    client.async_update.reset_mock(side_effect=True)

    await player.expire()

    client.async_update.assert_awaited_once_with()
    assert client.volume_level == pytest.approx(0.40)
    assert client._pending_volume is None


@pytest.mark.asyncio
async def test_polled_state_does_not_undo_pending_level(player):
    """A poll returning the old level keeps the level just set."""
    client = player.client
    await player.set_volume(0.40)
    client._set_attrs({"volume": {"volume": 30, "muted": False}})
    assert client.volume_level == pytest.approx(0.40)

    client._set_attrs({"volume": {"volume": 40, "muted": False}})
    assert client._pending_volume is None
    client._set_attrs({"volume": {"volume": 30, "muted": False}})
    assert client.volume_level == pytest.approx(0.30)


@pytest.mark.asyncio
async def test_held_push_still_updates_mute(player):
    """Holding back a level does not discard the mute flag sent with it."""
    client = player.client
    client._session = {"volume": {"volume": 30, "muted": False}}
    await player.set_volume(0.40)
    client.schedule_update_ha_state.reset_mock()

    await client._handle_event(_volume_push(30, isMuted=True))

    assert client.is_volume_muted is True
    assert client.volume_level == pytest.approx(0.40)
    assert client._session["volume"]["volume"] == 40
    client.schedule_update_ha_state.assert_called()


@pytest.mark.asyncio
async def test_group_state_without_volume_does_not_confirm(player):
    """A group's state carries our own level, which is no confirmation."""
    client = player.client
    await player.set_volume(0.40)

    await client._handle_event(
        {
            "parent_state": {
                "dopplerId": {"deviceSerialNumber": SERIAL},
                "state": "PAUSED",
            }
        }
    )
    assert client._pending_volume is not None

    await client._handle_event(_volume_push(30))
    assert client.volume_level == pytest.approx(0.40)


@pytest.mark.asyncio
async def test_bluetooth_session_does_not_confirm(player):
    """A synthesized Bluetooth session carries our own level too."""
    client = player.client
    await player.set_volume(0.40)

    with patch.object(
        mp.AlexaClient, "_has_connected_bluetooth_source", new=True, create=True
    ):
        await client._handle_event(
            {
                "bluetooth_change": {
                    "deviceSerialNumber": SERIAL,
                    "streamingState": "MUSIC",
                }
            }
        )
    assert client._session["mediaId"] == "BluetoothMediaId"
    assert client._session["volume"]["volume"] == 40
    assert client._pending_volume is not None

    await client._handle_event(_volume_push(30))
    assert client.volume_level == pytest.approx(0.40)


@pytest.mark.asyncio
async def test_reused_session_does_not_bring_back_the_old_level(player):
    """A refresh can reuse the last session, which predates our change."""
    client = player.client
    client._session = {"volume": {"volume": 30, "muted": False}}
    await player.set_volume(0.40)
    client._set_attrs(client._session)
    assert client._pending_volume is not None
    assert client._pending_volume.reported is None

    # A confirming push makes the session's level a reported one again.
    await client._handle_event(_volume_push(40))
    assert client._session["volume"] == {"volume": 40, "muted": False}


@pytest.mark.asyncio
@pytest.mark.parametrize(("held", "expected"), [(None, 0.30), (20, 0.20)])
async def test_failed_command_returns_to_the_reported_level(player, held, expected):
    """A level that never reached the device is not shown any longer."""
    client = player.client
    client.alexa_api.set_volume.side_effect = RuntimeError("failed")
    await client.async_set_volume_level(0.40)
    if held is not None:
        client._set_attrs({"volume": {"volume": held, "muted": False}})
    assert client.volume_level == pytest.approx(0.40)

    await player.drain()

    assert client.volume_level == pytest.approx(expected)
    assert client._pending_volume is None


@pytest.mark.asyncio
async def test_failed_commands_in_a_row_return_to_the_reported_level(player):
    """Neither of two unconfirmed levels is used once both commands fail."""
    client = player.client
    client.alexa_api.set_volume.side_effect = RuntimeError("failed")
    await client.async_set_volume_level(0.40)
    await client.async_set_volume_level(0.50)
    await player.drain()
    assert client.volume_level == pytest.approx(0.30)

    # A report held for the first command is newer than the level before it.
    await client.async_set_volume_level(0.40)
    client._set_attrs({"volume": {"volume": 20, "muted": False}})
    await client.async_set_volume_level(0.50)
    await player.drain()
    assert client.volume_level == pytest.approx(0.20)


@pytest.mark.asyncio
async def test_mute_and_unmute_replace_the_pending_level(player):
    """Mute and unmute show their own level and hold earlier reports."""
    client = player.client
    await player.set_volume(0.40)
    await player.mute(True)
    assert client.volume_level == 0
    assert client.is_volume_muted is True

    await client._handle_event(_volume_push(40))
    assert client.volume_level == 0

    await player.mute(False)
    assert client.volume_level == pytest.approx(0.40)
    assert client.is_volume_muted is False
    await client._handle_event(_volume_push(0))
    assert client.volume_level == pytest.approx(0.40)
    await client._handle_event(_volume_push(40))
    assert client._pending_volume is None


@pytest.mark.asyncio
async def test_muting_twice_keeps_the_level_to_restore(player):
    """The second mute sees level 0, which is not the level to restore."""
    await player.mute(True)
    await player.mute(True)
    await player.mute(False)

    assert player.client.volume_level == pytest.approx(0.30)


@pytest.mark.asyncio
async def test_failed_mute_is_not_shown_as_muted(player):
    """A mute that never reached the device leaves it unmuted."""
    player.client.alexa_api.set_volume.side_effect = RuntimeError("failed")
    await player.mute(True)

    assert player.client.is_volume_muted is False
    assert player.client.volume_level == pytest.approx(0.30)


@pytest.mark.asyncio
async def test_removal_cancels_the_timer(player):
    """A removed entity must not write its state when the wait ends."""
    client = player.client
    client._listener = MagicMock()
    await player.set_volume(0.40)
    await client.async_will_remove_from_hass()

    player.timers[0][2].assert_called_once_with()
    assert client._pending_volume is None


@pytest.mark.asyncio
async def test_no_state_write_without_hass(player):
    """Without hass the level is still set and nothing is written."""
    client = player.client
    client.hass = None
    await client.async_set_volume_level(0.5)

    client.alexa_api.set_volume.assert_awaited_once_with(0.5)
    assert client.volume_level == pytest.approx(0.5)
    client.async_schedule_update_ha_state.assert_not_called()
    assert not player.timers


@pytest.mark.asyncio
async def test_failed_mutes_in_a_row_return_to_the_reported_mute_flag(player):
    """The second mute must not take the first one's flag as the real one."""
    client = player.client
    client.alexa_api.set_volume.side_effect = RuntimeError("failed")
    await client.async_mute_volume(True)
    await client.async_mute_volume(True)
    await player.drain()

    assert client.volume_level == pytest.approx(0.30)
    assert client.is_volume_muted is False


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["push", "poll"])
async def test_failed_command_keeps_a_mute_flag_reported_meanwhile(player, source):
    """A flag the device reported during the wait is newer than the old one."""
    client = player.client
    client._session = {"volume": {"volume": 30, "muted": False}}
    client.alexa_api.set_volume.side_effect = RuntimeError("failed")
    await client.async_set_volume_level(0.40)
    if source == "push":
        await client._handle_event(_volume_push(30, isMuted=True))
    else:
        client._set_attrs({"volume": {"volume": 30, "muted": True}})
    await player.drain()

    assert client.volume_level == pytest.approx(0.30)
    assert client.is_volume_muted is True


class SlowCommand:
    """A volume command that ends only when told to."""

    def __init__(self, player) -> None:
        self.release = asyncio.Event()
        self.error: Exception | None = None
        player.client.alexa_api.set_volume.side_effect = self.send

    async def send(self, _level) -> None:
        await self.release.wait()
        if self.error:
            raise self.error


def _expire_while_sending(player) -> None:
    """End the wait of the last command without waiting for its send."""
    player.timers[-1][1](None)


@pytest.mark.asyncio
@pytest.mark.parametrize("push", [True, False])
async def test_command_failing_after_the_wait_is_rolled_back(player):
    """A slow failure must not leave a level the device never got."""
    client = player.client
    command = SlowCommand(player)
    command.error = RuntimeError("failed")
    await client.async_set_volume_level(0.40)
    await asyncio.sleep(0)
    _expire_while_sending(player)
    assert client.volume_level == pytest.approx(0.40)

    command.release.set()
    await player.drain()

    assert client.volume_level == pytest.approx(0.30)
    assert client._pending_volume is None


@pytest.mark.asyncio
async def test_late_failure_keeps_a_newer_report(player):
    """A report applied after the wait is newer than the failed command."""
    client = player.client
    command = SlowCommand(player)
    command.error = RuntimeError("failed")
    await client.async_set_volume_level(0.40)
    await asyncio.sleep(0)
    _expire_while_sending(player)
    await client._handle_event(_volume_push(55))
    assert client.volume_level == pytest.approx(0.55)

    command.release.set()
    await player.drain()
    assert client.volume_level == pytest.approx(0.55)


@pytest.mark.asyncio
async def test_late_failure_after_removal_writes_nothing(player):
    """A command that outlives its entity does not write its state."""
    client = player.client
    client._listener = MagicMock()
    command = SlowCommand(player)
    command.error = RuntimeError("failed")
    await client.async_set_volume_level(0.40)
    await asyncio.sleep(0)
    _expire_while_sending(player)
    await client.async_will_remove_from_hass()
    client.async_schedule_update_ha_state.reset_mock()

    command.release.set()
    await player.drain()
    client.async_schedule_update_ha_state.assert_not_called()


@pytest.mark.asyncio
async def test_slow_command_that_succeeds_ends_the_wait(player):
    """The level a slow command did set is the one to return to later."""
    client = player.client
    command = SlowCommand(player)
    await client.async_set_volume_level(0.40)
    await asyncio.sleep(0)
    _expire_while_sending(player)
    command.release.set()
    await player.drain()
    assert client.volume_level == pytest.approx(0.40)
    assert client._pending_volume is None

    client.alexa_api.set_volume.side_effect = RuntimeError("failed")
    await player.set_volume(0.50)
    assert client.volume_level == pytest.approx(0.40)


@pytest.mark.asyncio
async def test_unmute_after_setting_zero_stays_at_zero(player):
    """Setting 0 replaces the level an earlier mute saved."""
    client = player.client
    await player.mute(True)
    await player.mute(False)
    await player.set_volume(0)
    await player.mute(True)
    await player.mute(False)

    client.alexa_api.set_volume.assert_awaited_with(0)
    assert client.volume_level == 0


@pytest.mark.asyncio
async def test_our_own_mute_flag_is_not_a_report(player):
    """Reading back the session we filled in must not hide the real flag."""
    client = player.client
    client._session = {"volume": {"volume": 30, "muted": False}}
    client.alexa_api.set_volume.side_effect = RuntimeError("failed")
    await client.async_mute_volume(True)
    client._set_attrs(client._session)
    assert client.is_volume_muted is True
    await player.drain()

    assert client.volume_level == pytest.approx(0.30)
    assert client.is_volume_muted is False


class TwoCommands:
    """Volume commands that each end on their own, in any order."""

    def __init__(self, player) -> None:
        self.ends = {}
        player.client.alexa_api.set_volume.side_effect = self.send

    async def send(self, level) -> None:
        self.ends[level] = asyncio.get_running_loop().create_future()
        await self.ends[level]

    async def end(self, level, error: Exception | None = None) -> None:
        """Finish the command for a level, and let the client handle it."""
        if error:
            self.ends[level].set_exception(error)
        else:
            self.ends[level].set_result(None)
        for _ in range(3):
            await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("first_ends_early", [True, False])
async def test_failure_returns_to_an_earlier_command_that_worked(
    player, first_ends_early
):
    """The device is at the first level, also if that is known only later."""
    client = player.client
    commands = TwoCommands(player)
    await client.async_set_volume_level(0.40)
    await asyncio.sleep(0)
    if first_ends_early:
        await commands.end(0.40)
    await client.async_set_volume_level(0.50)
    await asyncio.sleep(0)
    if not first_ends_early:
        await commands.end(0.40)
    assert client.volume_level == pytest.approx(0.50)

    await commands.end(0.50, RuntimeError("failed"))
    assert client.volume_level == pytest.approx(0.40)
    await player.drain()


@pytest.mark.asyncio
async def test_failure_returns_to_an_earlier_mute_that_worked(player):
    """The mute flag and the level to restore belong to the level."""
    client = player.client
    commands = TwoCommands(player)
    await client.async_mute_volume(True)
    await asyncio.sleep(0)
    await client.async_mute_volume(False)
    await asyncio.sleep(0)
    await commands.end(0)
    await commands.end(0.30, RuntimeError("failed"))

    assert client.volume_level == 0
    assert client.is_volume_muted is True
    assert client._saved_volume == pytest.approx(0.30)
    await player.drain()


@pytest.mark.asyncio
async def test_late_success_does_not_outdate_a_newer_report(player):
    """A report between two commands is newer than the first command."""
    client = player.client
    commands = TwoCommands(player)
    await client.async_set_volume_level(0.40)
    await asyncio.sleep(0)
    _expire_while_sending(player)
    await client._handle_event(_volume_push(55))
    await client.async_set_volume_level(0.60)
    await asyncio.sleep(0)
    await commands.end(0.40)
    await commands.end(0.60, RuntimeError("failed"))

    assert client.volume_level == pytest.approx(0.55)
    await player.drain()


@pytest.mark.asyncio
@pytest.mark.parametrize("then_mute", [True, False])
async def test_failed_zero_keeps_the_level_to_restore(player, then_mute):
    """A zero the device never got must not make the next unmute silent."""
    client = player.client
    await player.mute(True)
    await player.mute(False)
    await client._handle_event(_volume_push(30))
    client.alexa_api.set_volume.side_effect = RuntimeError("failed")
    await client.async_set_volume_level(0)
    if then_mute:
        await client.async_mute_volume(True)
    await player.drain()
    assert client.volume_level == pytest.approx(0.30)

    client.alexa_api.set_volume.side_effect = None
    await player.mute(False)
    client.alexa_api.set_volume.assert_awaited_with(pytest.approx(0.30))


@pytest.mark.asyncio
async def test_unmute_after_zero_and_a_new_level_is_not_silent(player):
    """The zero stops being the level to restore once another is set."""
    client = player.client
    await player.set_volume(0)
    await player.set_volume(0.40)
    await player.mute(False)
    client.alexa_api.set_volume.assert_awaited_with(pytest.approx(0.40))


@pytest.mark.asyncio
async def test_late_mute_does_not_outdate_a_reported_mute_flag(player):
    """A flag reported after the newer command is newer than the first one."""
    client = player.client
    client._session = {"volume": {"volume": 30, "muted": False}}
    commands = TwoCommands(player)
    await client.async_mute_volume(True)
    await asyncio.sleep(0)
    await client.async_mute_volume(False)
    await asyncio.sleep(0)
    await client._handle_event(_volume_push(20))
    await commands.end(0)
    await commands.end(0.30, RuntimeError("failed"))

    assert client.volume_level == pytest.approx(0.20)
    assert client.is_volume_muted is False
    await player.drain()


@pytest.mark.asyncio
async def test_late_success_does_not_outdate_a_report_two_commands_on(player):
    """A report held by a command in between counts for the newest one."""
    client = player.client
    client._session = {"volume": {"volume": 30, "muted": False}}
    commands = TwoCommands(player)
    await client.async_mute_volume(True)
    await asyncio.sleep(0)
    await client.async_set_volume_level(0.50)
    await asyncio.sleep(0)
    await client._handle_event(_volume_push(20))
    await client.async_set_volume_level(0.60)
    await asyncio.sleep(0)
    await commands.end(0)
    await commands.end(0.60, RuntimeError("failed"))

    assert client.volume_level == pytest.approx(0.20)
    assert client.is_volume_muted is False
    await commands.end(0.50)
    await player.drain()
