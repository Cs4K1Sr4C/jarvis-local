"""Built-in tools.

These replace the placeholder registry that used to live in
``jarvis_llm/jarvis_llm.py``. The tool names the legacy ``jarvis-tool``
Modelfile advertises (``get_weather_report``, ``play_song``) are kept so that
model keeps working, but they are now real implementations behind declared
capabilities.
"""

import ast
import datetime as _dt
import json
import math
import operator
import urllib.parse
import urllib.request
import webbrowser
from typing import Optional

from jarvis_core.errors import ToolExecutionError
from jarvis_tools.engine import ToolContext
from jarvis_tools.registry import ToolRegistry, tool

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max, "log": math.log,
    "log10": math.log10, "sin": math.sin, "cos": math.cos, "tan": math.tan, "floor": math.floor, "ceil": math.ceil,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 512 or abs(left) > 1e6):
            raise ToolExecutionError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ToolExecutionError("only arithmetic expressions are supported")


@tool(
    "calculate",
    "Evaluate an arithmetic expression exactly, e.g. '(17.5 * 3) / 4' or 'sqrt(2) * pi'.",
    {"type": "object", "properties": {"expression": {"type": "string", "maxLength": 200}}, "required": ["expression"]},
    side_effects="none",
)
def calculate(expression: str) -> dict:
    try:
        value = _eval(ast.parse(expression.replace("^", "**"), mode="eval").body)
    except (SyntaxError, ZeroDivisionError, ValueError, OverflowError, TypeError) as exc:
        raise ToolExecutionError(f"cannot evaluate '{expression}': {exc}") from exc
    return {"expression": expression, "value": value}


@tool(
    "get_current_time",
    "Get the current local date, time and weekday.",
    {"type": "object", "properties": {}},
    side_effects="read",
)
def get_current_time() -> dict:
    now = _dt.datetime.now().astimezone()
    return {"iso": now.isoformat(timespec="seconds"), "date": now.strftime("%A, %d %B %Y"),
            "time": now.strftime("%H:%M"), "timezone": str(now.tzinfo)}


def _get_json(url: str, timeout: float = 8.0) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "jarvis-local"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https hosts
            return json.loads(response.read().decode("utf-8"))
    except OSError as exc:
        raise ToolExecutionError(f"weather service unreachable: {exc}", retryable=True) from exc


_WMO = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "rime fog",
        51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
        71: "light snow", 73: "snow", 75: "heavy snow", 80: "rain showers", 81: "rain showers", 82: "violent showers",
        95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail"}


@tool(
    "get_weather_report",
    "Get the weather forecast for a city on a date (default today). Use for any weather question.",
    {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name."},
            "date": {"type": "string", "description": "'today', 'tomorrow' or an ISO date (YYYY-MM-DD).", "default": "today"},
        },
        "required": ["city"],
    },
    side_effects="read",
    capabilities={"network"},
    timeout_s=20.0,
)
def get_weather_report(city: str, date: str = "today") -> dict:
    today = _dt.date.today()
    if date in ("today", "", None):
        day = today
    elif date == "tomorrow":
        day = today + _dt.timedelta(days=1)
    else:
        try:
            day = _dt.date.fromisoformat(date)
        except ValueError as exc:
            raise ToolExecutionError(f"date must be 'today', 'tomorrow' or YYYY-MM-DD, got '{date}'") from exc
    geo = _get_json("https://geocoding-api.open-meteo.com/v1/search?count=1&name=" + urllib.parse.quote(city))
    if not geo.get("results"):
        raise ToolExecutionError(f"unknown city '{city}'")
    place = geo["results"][0]
    query = urllib.parse.urlencode({
        "latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max",
        "start_date": day.isoformat(), "end_date": day.isoformat(),
    })
    daily = _get_json("https://api.open-meteo.com/v1/forecast?" + query).get("daily") or {}
    if not daily.get("time"):
        raise ToolExecutionError(f"no forecast available for {day.isoformat()}")
    return {
        "city": place["name"], "country": place.get("country"), "date": day.isoformat(),
        "conditions": _WMO.get(daily["weather_code"][0], "unknown"),
        "temperature_max_c": daily["temperature_2m_max"][0], "temperature_min_c": daily["temperature_2m_min"][0],
        "precipitation_probability_pct": daily["precipitation_probability_max"][0],
        "wind_max_kmh": daily["wind_speed_10m_max"][0],
    }


@tool(
    "play_song",
    "Play a song or video on YouTube in the user's browser.",
    {"type": "object", "properties": {"song_name": {"type": "string", "minLength": 1}}, "required": ["song_name"]},
    side_effects="external",
    capabilities={"browser"},
    resource_keys=("browser",),
    idempotent=False,
    timeout_s=45.0,
    # Opening a video the user just asked for aloud is its own confirmation.
    requires_approval=False,
)
def play_song(song_name: str, ctx: Optional[ToolContext] = None) -> str:
    services = ctx.services if ctx else {}
    config = services.get("tools_config")
    browser_path = getattr(config, "browser_path", None)
    user_data_dir = getattr(config, "browser_user_data_dir", None)
    url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(song_name)
    if not browser_path:
        # No automation browser configured: open the search in the default browser.
        if not webbrowser.open(url):
            raise ToolExecutionError("could not open a web browser")
        return f"Opened YouTube results for '{song_name}', sir."
    from jarvis_llm.tools.tools import play_first_youtube_result

    play_first_youtube_result(url, browser_path, user_data_dir)
    return "Playing your request, sir."


BUILTIN_TOOLS = (calculate, get_current_time, get_weather_report, play_song)


def register_builtin_tools(registry: ToolRegistry) -> None:
    for fn in BUILTIN_TOOLS:
        if not registry.has(fn.tool_spec.name):
            registry.register(fn.tool_spec, fn)
