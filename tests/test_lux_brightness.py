"""Tests for lux sensor brightness control."""

import datetime as dt
import time
import zoneinfo
from collections import deque
from dataclasses import replace

import pytest
import voluptuous as vol
from astral import LocationInfo
from astral.location import Location
from homeassistant.components.adaptive_lighting.color_and_brightness import (
    SunLightSettings,
)
from homeassistant.components.adaptive_lighting.const import (
    ATTR_ADAPTIVE_LIGHTING_MANAGER,
    CONF_BRIGHTNESS_MODE,
    CONF_INITIAL_TRANSITION,
    CONF_INTERCEPT,
    CONF_LIGHTS,
    CONF_LUX_MAX,
    CONF_LUX_MIN,
    CONF_LUX_SENSOR,
    CONF_LUX_SMOOTHING_SAMPLES,
    CONF_LUX_SMOOTHING_WINDOW,
    CONF_MAX_BRIGHTNESS,
    CONF_MIN_BRIGHTNESS,
    CONF_TRANSITION,
    CONF_USE_DEFAULTS,
    DEFAULT_NAME,
    DOMAIN,
    SERVICE_CHANGE_SWITCH_SETTINGS,
)
from homeassistant.components.adaptive_lighting.switch import AdaptiveSwitch
from homeassistant.components.light import ATTR_BRIGHTNESS, ATTR_TRANSITION
from homeassistant.components.light import DOMAIN as LIGHT_DOMAIN
from homeassistant.components.number import DOMAIN as NUMBER_DOMAIN
from homeassistant.components.switch import DOMAIN as SWITCH_DOMAIN
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import (
    ATTR_ENTITY_ID,
    CONF_NAME,
    SERVICE_TURN_OFF,
    SERVICE_TURN_ON,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
)
from homeassistant.data_entry_flow import FlowResultType

from .test_config_flow import _advanced_section, _schema_defaults
from .test_switch import (
    ENTITY_INTENSITY_NUMBER,
    ENTITY_LIGHT_1,
    ENTITY_LIGHT_3,
    _track_adaptive_light_calls,
    enable_intensity_entity,
    setup_lights,
)

# HA 2026.11 moved the test helpers from `tests` into the `pytest_homeassistant` package.
try:
    from pytest_homeassistant.common import MockConfigEntry
except ImportError:
    from tests.common import MockConfigEntry

# Create a mock astral location object (its `.observer` is passed to `SunEvents`)
location = Location(LocationInfo())
tzinfo = zoneinfo.ZoneInfo("UTC")


def create_sun_light_settings(
    brightness_mode: str = "lux",
    min_brightness: int = 1,
    max_brightness: int = 100,
    lux_min: int = 0,
    lux_max: int = 10000,
) -> SunLightSettings:
    """Create a SunLightSettings instance for testing."""
    return SunLightSettings(
        name="test",
        astral_observer=location.observer,
        adapt_until_sleep=False,
        max_brightness=max_brightness,
        max_color_temp=5500,
        min_brightness=min_brightness,
        min_color_temp=2000,
        sleep_brightness=1,
        sleep_rgb_or_color_temp="color_temp",
        sleep_color_temp=1000,
        sleep_rgb_color=(255, 56, 0),
        sunrise_time=dt.time(6, 0),
        min_sunrise_time=None,
        max_sunrise_time=None,
        sunset_time=dt.time(18, 0),
        min_sunset_time=None,
        max_sunset_time=None,
        brightness_mode_time_dark=dt.timedelta(seconds=900),
        brightness_mode_time_light=dt.timedelta(seconds=3600),
        brightness_mode=brightness_mode,
        timezone=tzinfo,
        lux_min=lux_min,
        lux_max=lux_max,
    )


NOON = dt.datetime(2022, 1, 1, 12, tzinfo=dt.UTC)


@pytest.mark.parametrize(
    ("lux", "brightness"),
    [
        (-10, 10),
        (0, 10),
        (2500, 32.5),
        (5000, 55),
        (7500, 77.5),
        (10000, 100),
        (15000, 100),
    ],
)
def test_lux_maps_linearly_onto_brightness(lux, brightness):
    """Dark means dim and bright means bright, clamped outside lux_min..lux_max."""
    settings = create_sun_light_settings(min_brightness=10, max_brightness=100)
    assert settings._brightness_pct_lux(lux) == brightness


def test_lux_range_starting_above_zero():
    settings = create_sun_light_settings(
        min_brightness=10,
        max_brightness=90,
        lux_min=100,
        lux_max=1100,
    )
    assert settings._brightness_pct_lux(100) == 10
    assert settings._brightness_pct_lux(600) == 50
    assert settings._brightness_pct_lux(1100) == 90


def test_empty_lux_range_returns_min_brightness():
    """An empty or inverted lux range maps a value between the ends to the minimum."""
    settings = create_sun_light_settings(min_brightness=10, lux_min=500, lux_max=500)
    assert settings._brightness_pct_lux(500) == 10
    inverted = replace(settings, lux_min=600, lux_max=400)
    assert inverted._brightness_pct_lux(500) == 10


def test_lux_mode_uses_the_lux_value():
    settings = create_sun_light_settings(min_brightness=10)
    assert settings.brightness_pct(NOON, is_sleep=False, lux_value=5000) == 55
    result = settings.get_settings(is_sleep=False, transition=0, lux_value=5000)
    assert result["brightness_pct"] == 55


@pytest.mark.parametrize("hour", [0, 6, 12, 18])
def test_lux_mode_without_a_value_follows_the_sun(hour):
    lux = create_sun_light_settings(min_brightness=10)
    default = replace(lux, brightness_mode="default")
    when = dt.datetime(2022, 1, 1, hour, tzinfo=dt.UTC)
    assert lux.brightness_pct(when, is_sleep=False) == default.brightness_pct(
        when,
        is_sleep=False,
    )


def test_other_modes_ignore_the_lux_value():
    settings = create_sun_light_settings(brightness_mode="default", min_brightness=10)
    assert settings.brightness_pct(NOON, is_sleep=False, lux_value=0) == 100


def test_sleep_mode_overrides_lux():
    settings = create_sun_light_settings()
    assert settings.brightness_pct(NOON, is_sleep=True, lux_value=5000) == 1


@pytest.mark.parametrize("hour", [0, 6, 12, 18])
def test_lux_mode_keeps_the_sun_based_color(hour):
    """Color temperature and RGB match the default mode at every hour."""
    lux = create_sun_light_settings()
    default = replace(lux, brightness_mode="default")
    when = dt.datetime(2022, 1, 1, hour, tzinfo=dt.UTC)
    with_lux = lux.brightness_and_color(when, is_sleep=False, lux_value=5000)
    sun_based = default.brightness_and_color(when, is_sleep=False)
    assert with_lux.pop("brightness_pct") == lux._brightness_pct_lux(5000)
    sun_based.pop("brightness_pct")
    assert with_lux == sun_based


def test_intensity_scales_lux_brightness():
    """The intensity dial scales the lux brightness like any adaptive value."""
    settings = create_sun_light_settings(min_brightness=10, max_brightness=100)
    full = settings.brightness_and_color(NOON, is_sleep=False, lux_value=5000)
    assert full["brightness_pct"] == 55
    half = replace(settings, intensity=50).brightness_and_color(
        NOON,
        is_sleep=False,
        lux_value=5000,
    )
    # Halfway between sleep_brightness (1) and the lux brightness (55).
    assert half["brightness_pct"] == 28


class _LuxBuffer:
    """The switch's smoothing methods on a bare object, without hass."""

    _add_lux_sample = AdaptiveSwitch._add_lux_sample
    _get_smoothed_lux = AdaptiveSwitch._get_smoothed_lux

    def __init__(self, smoothing_samples: int = 5, smoothing_window: int = 300):
        self._lux_samples: deque[tuple[float, float]] = deque()
        self._lux_smoothing_samples = smoothing_samples
        self._lux_smoothing_window = smoothing_window


def test_smoothing_averages_the_samples():
    buffer = _LuxBuffer()
    assert buffer._get_smoothed_lux() is None
    for value in (100.0, 200.0, 300.0):
        buffer._add_lux_sample(value)
    assert buffer._get_smoothed_lux() == 200.0


def test_smoothing_keeps_the_newest_samples():
    buffer = _LuxBuffer(smoothing_samples=3)
    for value in (10.0, 20.0, 30.0, 40.0, 50.0):
        buffer._add_lux_sample(value)
    assert len(buffer._lux_samples) == 3
    assert buffer._get_smoothed_lux() == 40.0  # mean of 30, 40 and 50


def test_smoothing_ignores_samples_outside_the_window():
    buffer = _LuxBuffer(smoothing_window=300)
    now = time.time()
    buffer._lux_samples.extend(
        [(now - 400, 100.0), (now - 200, 200.0), (now - 100, 300.0)],
    )
    assert buffer._get_smoothed_lux() == 250.0


def test_smoothing_falls_back_to_the_newest_sample():
    """With every sample outside the window, the newest one is used."""
    buffer = _LuxBuffer(smoothing_window=300)
    now = time.time()
    buffer._lux_samples.extend([(now - 400, 100.0), (now - 350, 200.0)])
    assert buffer._get_smoothed_lux() == 200.0


LUX_SENSOR = "sensor.outdoor_lux"

# The value types an options entry saved by the options flow holds.
STORED_LUX_OPTIONS = {
    CONF_BRIGHTNESS_MODE: "lux",
    CONF_LUX_SENSOR: LUX_SENSOR,
    CONF_LUX_MIN: 0,
    CONF_LUX_MAX: 1000,
    CONF_LUX_SMOOTHING_SAMPLES: 5.0,
    CONF_LUX_SMOOTHING_WINDOW: 300.0,
}


def _set_lux(hass, value: str) -> None:
    hass.states.async_set(
        LUX_SENSOR,
        value,
        {"device_class": "illuminance", "unit_of_measurement": "lx"},
    )


def _brightness(pct: float) -> int:
    return round(255 * pct / 100)


def _lux_entry(**options) -> MockConfigEntry:
    return MockConfigEntry(
        domain=DOMAIN,
        title=DEFAULT_NAME,
        data={CONF_NAME: DEFAULT_NAME},
        options={
            CONF_LIGHTS: [ENTITY_LIGHT_1],
            CONF_MIN_BRIGHTNESS: 10,
            CONF_MAX_BRIGHTNESS: 100,
            CONF_INITIAL_TRANSITION: 0,
            CONF_TRANSITION: 0,
            CONF_INTERCEPT: False,
            **STORED_LUX_OPTIONS,
            **options,
        },
    )


async def _setup_lux_switch(
    hass,
    *,
    lux: str | None = "500",
    intensity_enabled: bool = False,
    light: str = ENTITY_LIGHT_1,
    **options,
) -> tuple[AdaptiveSwitch, list[dict]]:
    """Set up a light that is on, the lux sensor and a switch in lux mode."""
    await setup_lights(hass)
    await hass.services.async_call(
        LIGHT_DOMAIN,
        SERVICE_TURN_ON,
        {ATTR_ENTITY_ID: light},
        blocking=True,
    )
    if lux is not None:
        _set_lux(hass, lux)
    calls = _track_adaptive_light_calls(hass)
    entry = _lux_entry(**{CONF_LIGHTS: [light]}, **options)
    entry.add_to_hass(hass)
    if intensity_enabled:
        enable_intensity_entity(hass, entry)
    await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED
    switch = hass.data[DOMAIN][entry.entry_id][SWITCH_DOMAIN]
    return switch, calls


async def _update_lux(hass, value: str) -> None:
    _set_lux(hass, value)
    await hass.async_block_till_done()


def _brightness_calls(calls: list[dict]) -> list[int]:
    return [call[ATTR_BRIGHTNESS] for call in calls]


async def test_stored_lux_options_follow_sensor(hass):
    """An entry saved with float smoothing options adapts to the averaged lux."""
    switch, calls = await _setup_lux_switch(hass)
    # 500 lx read at setup is halfway through 0..1000 lx: 10 + 0.5 * 90 = 55%.
    assert _brightness_calls(calls) == [_brightness(55)]

    await _update_lux(hass, "1000")
    # The mean of 500 and 1000 lx is 750 lx: 10 + 0.75 * 90 = 77.5%.
    assert _brightness_calls(calls) == [_brightness(55), _brightness(77.5)]
    attributes = hass.states.get(switch.entity_id).attributes
    assert attributes["lux_sensor"] == LUX_SENSOR
    assert attributes["current_lux"] == 750
    assert attributes["lux_samples_count"] == 2
    assert attributes["brightness_pct"] == 77.5


async def test_lux_sensor_ignores_invalid_values(hass):
    """Unavailable, unknown, unparsable and negative values are not sampled."""
    switch, calls = await _setup_lux_switch(hass)
    for value in (STATE_UNAVAILABLE, STATE_UNKNOWN, "bright", "-5"):
        await _update_lux(hass, value)
    assert _brightness_calls(calls) == [_brightness(55)]
    attributes = hass.states.get(switch.entity_id).attributes
    assert attributes["current_lux"] == 500
    assert attributes["lux_samples_count"] == 1


async def test_lux_sensor_skips_changes_below_one_percent(hass):
    """Adapt only when the lux brightness moves by at least one percent."""
    switch, calls = await _setup_lux_switch(
        hass,
        **{CONF_LUX_SMOOTHING_SAMPLES: 1.0},
    )
    await _update_lux(hass, "1000")  # 100%
    await _update_lux(hass, "1005")  # still 100%
    await _update_lux(hass, "995")  # 99.55%
    await _update_lux(hass, "900")  # 91%
    assert _brightness_calls(calls) == [
        _brightness(55),
        _brightness(100),
        _brightness(91),
    ]

    # Nothing adapts while the switch is off; turning it on reads the sensor.
    await hass.services.async_call(
        SWITCH_DOMAIN,
        SERVICE_TURN_OFF,
        {ATTR_ENTITY_ID: switch.entity_id},
        blocking=True,
    )
    await _update_lux(hass, "100")
    assert len(calls) == 3
    await hass.services.async_call(
        SWITCH_DOMAIN,
        SERVICE_TURN_ON,
        {ATTR_ENTITY_ID: switch.entity_id},
        blocking=True,
    )
    await hass.async_block_till_done()
    # 100 lx: 10 + 0.1 * 90 = 19%.
    assert _brightness_calls(calls)[3:] == [_brightness(19)]
    # The first change after turning on adapts, even back to the 91% from before.
    await _update_lux(hass, "900")
    assert _brightness_calls(calls)[3:] == [_brightness(19), _brightness(91)]


async def test_lux_settings_survive_rebuilds(hass):
    """Intensity and change_switch_settings keep the lux settings."""
    switch, calls = await _setup_lux_switch(hass, intensity_enabled=True)
    assert _brightness_calls(calls) == [_brightness(55)]

    await hass.services.async_call(
        NUMBER_DOMAIN,
        "set_value",
        {ATTR_ENTITY_ID: ENTITY_INTENSITY_NUMBER, "value": 50},
        blocking=True,
    )
    await hass.async_block_till_done()
    # Halfway between sleep_brightness (1) and 55%.
    assert _brightness_calls(calls)[-1] == _brightness(28)

    async def change_switch_settings(**kwargs):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_CHANGE_SWITCH_SETTINGS,
            {ATTR_ENTITY_ID: switch.entity_id, **kwargs},
            blocking=True,
        )
        await hass.async_block_till_done()

    await change_switch_settings(**{CONF_MAX_BRIGHTNESS: 50})
    settings = switch._sun_light_settings
    assert (settings.brightness_mode, settings.lux_min, settings.lux_max) == (
        "lux",
        0,
        1000,
    )
    assert settings.intensity == 50
    # 500 lx with max_brightness 50 is 30%, halfway to 1% is 15.5%.
    assert _brightness_calls(calls)[-1] == _brightness(15.5)

    await change_switch_settings(**{CONF_USE_DEFAULTS: "configuration"})
    assert switch._sun_light_settings.lux_max == 1000
    assert switch._sun_light_settings.max_brightness == 100
    assert _brightness_calls(calls)[-1] == _brightness(28)

    await change_switch_settings(**{CONF_USE_DEFAULTS: "current", CONF_LUX_MAX: 500})
    # 500 lx is now at lux_max: 100%, halfway to 1% is 50.5%.
    assert _brightness_calls(calls)[-1] == _brightness(50.5)

    await _update_lux(hass, "0")
    # The mean of 500 and 0 lx is 250 lx: 10 + 0.5 * 90 = 55%, halfway is 28%.
    assert _brightness_calls(calls)[-1] == _brightness(28)
    assert switch.extra_state_attributes["lux_sensor"] == LUX_SENSOR


async def test_missing_lux_sensor_falls_back_to_sun(hass):
    """Without a sensor state, lux mode uses the default sun-based curve."""
    switch, _ = await _setup_lux_switch(hass, lux=None)
    attributes = switch.extra_state_attributes
    assert attributes["current_lux"] is None
    assert attributes["lux_samples_count"] == 0
    sun_based = replace(switch._sun_light_settings, brightness_mode="default")
    assert switch._settings["brightness_pct"] == pytest.approx(
        sun_based.get_settings(is_sleep=False, transition=0)["brightness_pct"],
        abs=0.01,
    )


async def test_lux_sensor_added_after_setup_is_followed(hass):
    """A sensor that appears after setup is tracked from its first reading."""
    _, calls = await _setup_lux_switch(hass, lux=None)
    assert len(calls) == 1
    await _update_lux(hass, "500")
    assert len(calls) == 2
    assert _brightness_calls(calls)[-1] == _brightness(55)


async def test_default_mode_ignores_lux_changes(hass):
    """With a sensor configured but another mode, lux changes do not adapt."""
    switch, calls = await _setup_lux_switch(hass, **{CONF_BRIGHTNESS_MODE: "default"})
    assert len(calls) == 1
    await _update_lux(hass, "1000")
    assert len(calls) == 1
    assert switch.extra_state_attributes["lux_samples_count"] == 2


async def test_change_switch_settings_switches_to_lux_but_not_the_sensor(hass):
    """The service can select lux mode at runtime but cannot change the sensor."""
    switch, calls = await _setup_lux_switch(hass, **{CONF_BRIGHTNESS_MODE: "default"})

    async def change_switch_settings(**kwargs):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_CHANGE_SWITCH_SETTINGS,
            {ATTR_ENTITY_ID: switch.entity_id, **kwargs},
            blocking=True,
        )
        await hass.async_block_till_done()

    with pytest.raises(vol.MultipleInvalid, match=CONF_LUX_SENSOR):
        await change_switch_settings(**{CONF_LUX_SENSOR: "sensor.other_lux"})
    assert switch.extra_state_attributes["lux_sensor"] == LUX_SENSOR

    await change_switch_settings(**{CONF_BRIGHTNESS_MODE: "lux"})
    assert _brightness_calls(calls)[-1] == _brightness(55)
    await _update_lux(hass, "1000")
    assert _brightness_calls(calls)[-1] == _brightness(77.5)


@pytest.fixture
async def cancel_transition_timers(hass):
    """Cancel the transition timers that adaptations with a transition start."""
    yield
    manager = hass.data[DOMAIN][ATTR_ADAPTIVE_LIGHTING_MANAGER]
    for timer in manager.transition_timers.values():
        timer.cancel()


async def _setup_transition_switch(hass) -> list[dict]:
    """Set up a light that supports transitions, with `transition: 5`."""
    _, calls = await _setup_lux_switch(
        hass,
        light=ENTITY_LIGHT_3,
        **{CONF_TRANSITION: 5},
    )
    # The setup adaptation uses `initial_transition`, which is 0.
    assert ATTR_TRANSITION not in calls[0]
    return calls


@pytest.mark.usefixtures("cancel_transition_timers")
async def test_lux_change_uses_the_transition(hass):
    """A lux-triggered adaptation uses `transition`."""
    calls = await _setup_transition_switch(hass)
    await _update_lux(hass, "1000")
    assert _brightness_calls(calls) == [_brightness(55), _brightness(77.5)]
    assert calls[-1][ATTR_TRANSITION] == 5


@pytest.mark.usefixtures("cancel_transition_timers")
async def test_lux_change_waits_for_a_running_transition(hass):
    """A lux change during a transition does not interrupt it."""
    calls = await _setup_transition_switch(hass)
    await _update_lux(hass, "1000")
    assert len(calls) == 2
    await _update_lux(hass, "0")
    assert len(calls) == 2


def _with_types(options) -> dict[str, tuple[object, type]]:
    return {key: (options[key], type(options[key])) for key in STORED_LUX_OPTIONS}


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
async def test_lux_sensor_ignores_non_finite_values(hass, caplog, value):
    """Non-finite readings are rejected at setup and when the sensor changes."""
    switch, calls = await _setup_lux_switch(hass, lux=value)
    attributes = switch.extra_state_attributes
    assert attributes["current_lux"] is None
    assert attributes["lux_samples_count"] == 0
    sun_based = replace(switch._sun_light_settings, brightness_mode="default")
    assert switch._settings["brightness_pct"] == pytest.approx(
        sun_based.get_settings(is_sleep=False, transition=0)["brightness_pct"],
        abs=0.01,
    )

    await _update_lux(hass, "500")
    await _update_lux(hass, value)
    assert len(calls) == 2
    assert _brightness_calls(calls)[-1] == _brightness(55)
    attributes = hass.states.get(switch.entity_id).attributes
    assert attributes["current_lux"] == 500
    assert attributes["lux_samples_count"] == 1
    assert attributes["brightness_pct"] == 55
    assert caplog.text.count(f"Ignoring invalid lux value: {float(value)}") == 2


async def test_options_flow_keeps_stored_lux_options(hass):
    """The options form offers illuminance sensors and keeps the saved lux options."""
    _set_lux(hass, "500")
    hass.states.async_set("sensor.temperature", "20", {"device_class": "temperature"})
    entry = _lux_entry()
    entry.add_to_hass(hass)

    result = await hass.config_entries.options.async_init(entry.entry_id)
    advanced = _advanced_section(result).schema
    defaults = _schema_defaults(advanced)
    assert {key: defaults[key] for key in STORED_LUX_OPTIONS} == STORED_LUX_OPTIONS
    lux_selector = next(
        value for key, value in advanced.schema.items() if key == CONF_LUX_SENSOR
    )
    assert [option["value"] for option in lux_selector.config["options"]] == [
        "",
        LUX_SENSOR,
    ]

    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input={CONF_LIGHTS: [ENTITY_LIGHT_1], "advanced": {}},
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY
    # Compare types too: 5 == 5.0, but saved entries hold floats for these two.
    assert _with_types(entry.options) == _with_types(STORED_LUX_OPTIONS)

    # The frontend sends JSON numbers, so an untouched 5.0 can arrive as 5.
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input={
            CONF_LIGHTS: [ENTITY_LIGHT_1],
            "advanced": {
                CONF_LUX_SMOOTHING_SAMPLES: 5,
                CONF_LUX_SMOOTHING_WINDOW: 300,
            },
        },
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY
    assert _with_types(entry.options) == _with_types(STORED_LUX_OPTIONS)

    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input={CONF_LIGHTS: [ENTITY_LIGHT_1], "advanced": {CONF_LUX_SENSOR: ""}},
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY
    assert entry.options[CONF_LUX_SENSOR] == ""
