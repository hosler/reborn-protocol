"""The text carried on the 3D link's text channel: message model, line formats and builders (sans-IO).

One codec for both ends. A text message is a BigData transfer (see :mod:`.bigdata`) with three short
strings and a data block. Evidence tags: **[bin]** read from a client binary, **[lab]** seen on a real
client, **[src]** the C++ port's source, **[inf]** inferred, **[none]** the sources are silent and this
module chooses a strict rule.

Server to client (``s2`` selects the action; a non-empty ``s1`` means "give the text to that weapon's
``onReceiveText(s2, s3, data)``") [bin] (``torque-engine-4x.md:217-235`` in the 3D engine analysis notes):

========================  ===================================================================
``set`` / ``unset``       one flag in the data [bin]; the data layout (``name`` or
                          ``name=value``) is [inf]
``events``                lines ``s <flag>`` and ``t <target>,<kind>,<action>,<params>`` [bin]
``addweapon``             s3 weapon name; the data is a 5-byte integer, a time stamp [inf]
``weaponscript``          s3 weapon name; the data is GS2 bytecode [lab]
``deleteweapon``          s3 weapon name
``addnpc``                s3 object name, the data its script (stored, not run)
``setmaterials``          terrain material list (layout not documented; kept as text)
``rpg``                   ``onRPGMessage(data)``
========================  ===================================================================

The Linux 4.20r6 note (``torque/3d-client-events-420r6-2026-11-25.md``) lists ``npcscript``,
``classscript`` and ``ganiscript`` instead of or beside ``addnpc``; they are modelled as
:class:`NamedScript`.

Client to server: one ``events`` message (``s1`` and ``s3`` empty) whose lines are joined by a newline,
none after the last [src] (the C++ port's ``link.cpp:780-800``: the 5.12 sent
``t gui,ConfProbe,cf,ready,1`` as 26 bytes). Lines: ``w <weapon>``, ``s <name>=<value>``,
``t <kind>,<name>,<params...>`` [bin][lab]. The 4.20r6 note also names ``o`` (object) and ``g``
(getclass/getgani) lines; they are refused here as ``unknown_code``.

Escaping: none of the sources describes any. A comma separates the ``t`` fields and a newline
separates lines, so a value holding either cannot be represented. [none] This module therefore refuses
a newline (and every control character) everywhere, and refuses a comma inside a ``t`` field. The
``s`` value is not split, so it may hold commas and ``=``. Text is latin-1; bytes 0x00-0x1F, 0x7F and
0x80-0x9F are refused (the link's own line cleaner drops the same ones).

Parsers never raise: they return a typed value or a :class:`Refusal`/refusal count. Builders raise
:class:`TextProtoError` so a server cannot produce an unsendable or over-long message.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .limits import MAX_BIGDATA_BYTES, MAX_CLIENT_TEXT_BYTES, MAX_NAME_BYTES

# -- limits ------------------------------------------------------------------------------
#: Longest client ``events`` line (bytes), and the default size of one packed message.
MAX_LINE_BYTES = 223
MAX_EVENTS_MESSAGE_BYTES = 4096
#: Lines one parsed ``events`` message may hold.
MAX_EVENT_LINES = 1024
#: One of s1/s2/s3 (a Huffman pstring holds at most 255 bytes).
MAX_FIELD_BYTES = 255
#: Largest weapon or NPC script the server pushes.
MAX_SCRIPT_BYTES = 256 * 1024
MAX_KIND_BYTES = 16

# -- message types -----------------------------------------------------------------------
S2_SET, S2_UNSET, S2_EVENTS = "set", "unset", "events"
S2_ADDWEAPON, S2_WEAPONSCRIPT, S2_DELETEWEAPON = "addweapon", "weaponscript", "deleteweapon"
S2_ADDNPC, S2_SETMATERIALS, S2_RPG = "addnpc", "setmaterials", "rpg"
S2_NAMED_SCRIPTS = ("npcscript", "classscript", "ganiscript")

# -- refusal reasons ---------------------------------------------------------------------
BAD_CHAR = "bad_char"            # NUL, control or C1 byte (or a non-latin-1 character)
BAD_NAME = "bad_name"
BAD_KIND = "bad_kind"
TOO_LONG = "too_long"
TOO_MANY_LINES = "too_many_lines"
EMPTY_LINE = "empty_line"
UNKNOWN_CODE = "unknown_code"
UNKNOWN_TYPE = "unknown_type"
MALFORMED = "malformed"
BAD_LENGTH = "bad_length"
BAD_STAMP = "bad_stamp"
BAD_COMPRESSION = "bad_compression"
NOT_EVENTS = "not_events"


class TextProtoError(ValueError):
    """A builder was given something that could not be sent."""


@dataclass(frozen=True)
class Refusal:
    reason: str
    detail: str = ""


# -- character and name rules --------------------------------------------------------------

def _ok_char(c: int) -> bool:
    return 0x20 <= c < 0x7F or c >= 0xA0


def clean_bytes_ok(raw: bytes) -> bool:
    """True when every byte is printable latin-1 (no NUL, C0, DEL or C1)."""
    return all(_ok_char(c) for c in raw)


def _text_ok(s: str) -> bool:
    return all(_ok_char(ord(c)) for c in s) and all(ord(c) < 256 for c in s)


def _name_ok(s: str, limit: int = MAX_NAME_BYTES) -> bool:
    """A weapon, flag or object name: printable latin-1, no comma, ``=`` or edge spaces, 1..limit bytes."""
    return (0 < len(s) <= limit and _text_ok(s) and "," not in s and "=" not in s
            and s == s.strip(" "))


def _kind_ok(s: str) -> bool:
    return 0 < len(s) <= MAX_KIND_BYTES and all(c.isascii() and (c.islower() or c.isdigit() or c == "_") for c in s)


def _need_name(s: object, what: str) -> str:
    if not isinstance(s, str) or not _name_ok(s):
        raise TextProtoError(f"bad {what}: {s!r}")
    return s


def _need_field(s: object, what: str, allow_empty: bool = True) -> str:
    if (not isinstance(s, str) or len(s) > MAX_FIELD_BYTES or not _text_ok(s) or (not s and not allow_empty)):
        raise TextProtoError(f"bad {what}: {s!r}")
    return s


# -- message model -------------------------------------------------------------------------

@dataclass(frozen=True)
class WireText:
    """One text-channel message: ``s1`` weapon/target, ``s2`` type, ``s3`` name, the data and the
    compression mode (0 none, 1 zlib, 2 bzip2) it travelled in. The BigData reassembler already
    inflates, so a message taken from a link has ``compression`` 0; builders always produce 0."""
    s1: str
    s2: str
    s3: str
    data: bytes
    compression: int = 0

    @property
    def text(self) -> str:
        return self.data.decode("latin-1")


def wire_text(source: Any) -> Optional[WireText]:
    """A :class:`WireText` from a ``TextChannelMessage`` (client link), ``TextReceived`` (server link),
    ``TextMessage`` or a :class:`WireText`; None for anything else."""
    inner = getattr(source, "message", source)
    if isinstance(inner, WireText):
        return inner
    try:
        s1, s2, s3, data = inner.s1, inner.s2, inner.s3, inner.data
    except AttributeError:
        return None
    if not (isinstance(s1, str) and isinstance(s2, str) and isinstance(s3, str) and isinstance(data, (bytes, bytearray))):
        return None
    return WireText(s1, s2, s3, bytes(data), 0)


def _msg(s1: str, s2: str, s3: str, data: bytes, cap: int = MAX_BIGDATA_BYTES) -> WireText:
    _need_field(s1, "s1")
    _need_field(s2, "s2")
    _need_field(s3, "s3")
    if len(data) > cap:
        raise TextProtoError(f"data {len(data)} bytes exceeds {cap}")
    return WireText(s1, s2, s3, bytes(data), 0)


def _latin1(s: str, what: str) -> bytes:
    if not isinstance(s, str) or not _text_ok(s):
        raise TextProtoError(f"bad {what}: control or non-latin-1 character")
    return s.encode("latin-1")


# -- addweapon stamp -------------------------------------------------------------------------

def encode_addweapon_stamp(value: int) -> bytes:
    """The ``addweapon`` data: a 5-byte integer (4/7/7/7/7-bit groups, each byte +32), the layout of
    ``CString::writeGInt5`` (``reborn_protocol/codec.py``). Evidence: ``torque-engine-4x.md:230`` says the
    data holds "a 5-byte integer (a time stamp)" -- the size is [bin], that it is a time stamp and
    that it uses this packing is [inf]; no capture shows the bytes."""
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 0xFFFFFFFF:
        raise TextProtoError(f"stamp out of range: {value!r}")
    return bytes(((value >> 28) + 32, ((value >> 21) & 0x7F) + 32, ((value >> 14) & 0x7F) + 32,
                  ((value >> 7) & 0x7F) + 32, (value & 0x7F) + 32))


def decode_addweapon_stamp(data: bytes) -> Optional[int]:
    """Inverse of :func:`encode_addweapon_stamp` ([inf], see there); None unless exactly 5 bytes that
    fold to a value under 2**32."""
    if len(data) != 5 or any(b < 32 for b in data):
        return None
    b = [x - 32 for x in data]
    if b[0] > 15 or any(x > 223 for x in b[1:]):
        return None
    v = (b[0] << 28) + (b[1] << 21) + (b[2] << 14) + (b[3] << 7) + b[4]
    return v if v <= 0xFFFFFFFF else None


# -- lines -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class WeaponRequest:
    """Client line ``w <weapon>``."""
    weapon: str


@dataclass(frozen=True)
class FlagSet:
    """Client line ``s <name>=<value>``."""
    name: str
    value: str


@dataclass(frozen=True)
class Trigger:
    """Client line ``t <kind>,<name>,<params...>`` (``kind`` weapon, gui, npc, rc, torque, ...)."""
    kind: str
    name: str
    params: Tuple[str, ...] = ()


ClientLine = Union[WeaponRequest, FlagSet, Trigger]


@dataclass(frozen=True)
class ServerFlagLine:
    """Server line ``s <flag>``; ``flag`` is the text after ``s ``, ``name=value`` or just a name."""
    flag: str

    @property
    def name(self) -> str:
        return self.flag.split("=", 1)[0]

    @property
    def value(self) -> Optional[str]:
        return self.flag.split("=", 1)[1] if "=" in self.flag else None


@dataclass(frozen=True)
class ServerTriggerLine:
    """Server line ``t <target>,<kind>,<action>,<params>`` [bin]: run ``action<action>`` on the weapon or
    GUI (``kind`` weapon, gui) or the NPC (``kind`` npc) named ``target``; ``kind`` rc is RC chat and
    torque is ignored. The field order is as written in ``torque-engine-4x.md``; the client's uplink
    order is kind first, so this order is [bin] prose only. ``params`` may hold commas (one string)."""
    target: str
    kind: str
    action: str
    params: str = ""


ServerLine = Union[ServerFlagLine, ServerTriggerLine]


def format_client_line(line: ClientLine) -> str:
    """The text of one client line; raises :class:`TextProtoError` when it cannot be sent."""
    if isinstance(line, WeaponRequest):
        out = "w " + _need_name(line.weapon, "weapon")
    elif isinstance(line, FlagSet):
        if not isinstance(line.value, str) or not _text_ok(line.value):
            raise TextProtoError("bad flag value")
        out = "s " + _need_name(line.name, "flag name") + "=" + line.value
    elif isinstance(line, Trigger):
        if not isinstance(line.kind, str) or not _kind_ok(line.kind):
            raise TextProtoError(f"bad kind: {line.kind!r}")
        parts = [line.kind, _need_name(line.name, "trigger name")]
        for p in line.params:
            if not isinstance(p, str) or not _text_ok(p) or "," in p:
                raise TextProtoError(f"bad trigger param: {p!r}")
            parts.append(p)
        out = "t " + ",".join(parts)
    else:
        raise TextProtoError(f"not a client line: {line!r}")
    if len(out.encode("latin-1")) > MAX_LINE_BYTES:
        raise TextProtoError("line too long")
    return out


def _parse_client_line(text: str, max_line: int) -> Union[ClientLine, Refusal]:
    if not text:
        return Refusal(EMPTY_LINE)
    if len(text) > max_line:
        return Refusal(TOO_LONG)
    if not _text_ok(text):
        return Refusal(BAD_CHAR)
    if len(text) < 3 or text[1] != " ":
        return Refusal(MALFORMED if text[0] in "wst" else UNKNOWN_CODE)
    code, rest = text[0], text[2:]
    if code == "w":
        return WeaponRequest(rest) if _name_ok(rest) else Refusal(BAD_NAME)
    if code == "s":
        name, eq, value = rest.partition("=")
        if not eq:
            return Refusal(MALFORMED)
        return FlagSet(name, value) if _name_ok(name) else Refusal(BAD_NAME)
    if code == "t":
        parts = rest.split(",")
        if len(parts) < 2:
            return Refusal(MALFORMED)
        if not _kind_ok(parts[0]):
            return Refusal(BAD_KIND)
        if not _name_ok(parts[1]):
            return Refusal(BAD_NAME)
        return Trigger(parts[0], parts[1], tuple(parts[2:]))
    return Refusal(UNKNOWN_CODE)


def _parse_server_line(text: str, max_line: int) -> Union[ServerLine, Refusal]:
    if not text:
        return Refusal(EMPTY_LINE)
    if len(text) > max_line:
        return Refusal(TOO_LONG)
    if not _text_ok(text):
        return Refusal(BAD_CHAR)
    if len(text) < 3 or text[1] != " ":
        return Refusal(MALFORMED)
    code, rest = text[0], text[2:]
    if code == "s":
        flag = rest.split("=", 1)[0]
        return ServerFlagLine(rest) if _name_ok(flag) else Refusal(BAD_NAME)
    if code == "t":
        parts = rest.split(",", 3)
        if len(parts) < 3:
            return Refusal(MALFORMED)
        target, kind, action = parts[0], parts[1], parts[2]
        if not _name_ok(target):
            return Refusal(BAD_NAME)
        if not _kind_ok(kind):
            return Refusal(BAD_KIND)
        if not _name_ok(action):
            return Refusal(BAD_NAME)
        return ServerTriggerLine(target, kind, action, parts[3] if len(parts) > 3 else "")
    return Refusal(UNKNOWN_CODE)


@dataclass(frozen=True)
class ParsedLines:
    """Typed lines of one ``events`` text, plus ``refused``: reason -> count of lines (or of the whole
    text, for ``too_many_lines``) that were dropped."""
    lines: Tuple[Any, ...] = ()
    refused: Mapping[str, int] = field(default_factory=dict)


def _parse_lines(data: bytes, one: Any, max_lines: int, max_line: int) -> ParsedLines:
    refused: Dict[str, int] = {}
    if not isinstance(data, (bytes, bytearray)):
        return ParsedLines((), {MALFORMED: 1})
    raw_lines = bytes(data).split(b"\n")
    if len(raw_lines) > max_lines:
        refused[TOO_MANY_LINES] = len(raw_lines) - max_lines
        raw_lines = raw_lines[:max_lines]
    out: List[Any] = []
    for raw in raw_lines:
        if len(raw) > max_line:
            refused[TOO_LONG] = refused.get(TOO_LONG, 0) + 1
            continue
        res = one(raw.decode("latin-1"), max_line)
        if isinstance(res, Refusal):
            refused[res.reason] = refused.get(res.reason, 0) + 1
        else:
            out.append(res)
    return ParsedLines(tuple(out), refused)


def parse_client_event_lines(data: bytes, max_lines: int = MAX_EVENT_LINES, max_line: int = MAX_LINE_BYTES) -> ParsedLines:
    """Typed client lines (:data:`ClientLine`) of an ``events`` text; never raises."""
    return _parse_lines(data, _parse_client_line, max_lines, max_line)


def parse_server_event_lines(data: bytes, max_lines: int = MAX_EVENT_LINES, max_line: int = 4 * MAX_LINE_BYTES) -> ParsedLines:
    """Typed server lines (:data:`ServerLine`) of an ``events`` text; never raises."""
    return _parse_lines(data, _parse_server_line, max_lines, max_line)


def format_server_line(line: ServerLine, max_line: int = 4 * MAX_LINE_BYTES) -> str:
    if isinstance(line, ServerFlagLine):
        _need_name(line.flag.split("=", 1)[0] if isinstance(line.flag, str) else None, "flag name")
        if not _text_ok(line.flag):
            raise TextProtoError("bad flag")
        out = "s " + line.flag
    elif isinstance(line, ServerTriggerLine):
        if not _kind_ok(line.kind):
            raise TextProtoError(f"bad kind: {line.kind!r}")
        if not isinstance(line.params, str) or not _text_ok(line.params):
            raise TextProtoError("bad params")
        out = "t " + ",".join((_need_name(line.target, "target"), line.kind, _need_name(line.action, "action"))) \
            + ("," + line.params if line.params else "")
    else:
        raise TextProtoError(f"not a server line: {line!r}")
    if len(out) > max_line:
        raise TextProtoError("line too long")
    return out


def _join(texts: Sequence[str]) -> bytes:
    return "\n".join(texts).encode("latin-1")


def pack_client_lines(lines: Iterable[Union[ClientLine, str]], cap: int = MAX_EVENTS_MESSAGE_BYTES
                      ) -> Tuple[List[WireText], List[Refusal]]:
    """Pack queued lines (typed, or already-formatted strings that are re-checked) into ``events``
    messages of at most ``cap`` bytes each (order kept, newline between lines, none after the last).
    Lines that cannot be sent are returned as refusals, not raised."""
    if not 0 < cap <= MAX_CLIENT_TEXT_BYTES:
        raise TextProtoError("cap out of range")
    msgs: List[WireText] = []
    bad: List[Refusal] = []
    cur: List[str] = []
    size = 0
    for item in lines:
        if isinstance(item, str):
            parsed = _parse_client_line(item, MAX_LINE_BYTES)
            if isinstance(parsed, Refusal):
                bad.append(parsed)
                continue
            text = item
        else:
            try:
                text = format_client_line(item)
            except TextProtoError as e:
                bad.append(Refusal(MALFORMED, str(e)))
                continue
        n = len(text) + (1 if cur else 0)
        if len(text) > cap:
            bad.append(Refusal(TOO_LONG))
            continue
        if cur and size + n > cap:
            msgs.append(WireText("", S2_EVENTS, "", _join(cur)))
            cur, size, n = [], 0, len(text)
        cur.append(text)
        size += n
    if cur:
        msgs.append(WireText("", S2_EVENTS, "", _join(cur)))
    return msgs, bad


# -- kind routing (server side), as data -----------------------------------------------------

ROUTE_SERVERSIDE = "serverside"
ROUTE_NPC = "servernpc"
ROUTE_DROP = "drop"
#: Client ``t`` kind -> what the server does. weapon/gui run the weapon's serverside; npc runs the
#: server NPC; rc and torque are dropped (``3d-client-events-420r6``: rc is RC chat, torque ignored).
TRIGGER_KIND_ROUTES: Mapping[str, str] = {"weapon": ROUTE_SERVERSIDE, "gui": ROUTE_SERVERSIDE,
                                          "npc": ROUTE_NPC, "rc": ROUTE_DROP, "torque": ROUTE_DROP}
SERVERSIDE_KINDS = ("weapon", "gui")
NPC_KINDS = ("npc",)
DROPPED_KINDS = ("rc", "torque")


def route_for_kind(kind: str) -> Optional[str]:
    """``serverside``, ``servernpc`` or ``drop``; None for a kind no source names."""
    return TRIGGER_KIND_ROUTES.get(kind)


# -- typed server-to-client messages ---------------------------------------------------------

@dataclass(frozen=True)
class WeaponText:
    """Text addressed to a weapon (s1 set): ``onReceiveText(s2, s3, data)``."""
    weapon: str
    s2: str
    s3: str
    data: bytes


@dataclass(frozen=True)
class FlagSetMsg:
    name: str
    value: Optional[str]


@dataclass(frozen=True)
class FlagUnsetMsg:
    name: str


@dataclass(frozen=True)
class EventsMsg:
    parsed: ParsedLines


@dataclass(frozen=True)
class AddWeapon:
    name: str
    stamp: Optional[int]          # [inf] a time stamp; None when the data was not a valid 5-byte integer


@dataclass(frozen=True)
class WeaponScript:
    name: str
    data: bytes                   # GS2 bytecode [lab]


@dataclass(frozen=True)
class DeleteWeapon:
    name: str


@dataclass(frozen=True)
class AddNpc:
    name: str
    data: bytes


@dataclass(frozen=True)
class NamedScript:
    kind: str                     # npcscript, classscript or ganiscript
    name: str
    data: bytes


@dataclass(frozen=True)
class SetMaterials:
    data: bytes


@dataclass(frozen=True)
class RpgMsg:
    text: str


ServerMessage = Union[WeaponText, FlagSetMsg, FlagUnsetMsg, EventsMsg, AddWeapon, WeaponScript, DeleteWeapon,
                      AddNpc, NamedScript, SetMaterials, RpgMsg]


def _flag_data(data: bytes) -> Union[Tuple[str, Optional[str]], Refusal]:
    if len(data) > MAX_LINE_BYTES * 4 or not clean_bytes_ok(data):
        return Refusal(BAD_CHAR if len(data) <= MAX_LINE_BYTES * 4 else TOO_LONG)
    text = data.decode("latin-1")
    name, eq, value = text.partition("=")
    if not _name_ok(name):
        return Refusal(BAD_NAME)
    return name, (value if eq else None)


def parse_server_message(source: Any) -> Union[ServerMessage, Refusal]:
    """Interpret a text message the server sent (as a client reads it). Never raises."""
    msg = wire_text(source)
    if msg is None:
        return Refusal(MALFORMED)
    try:
        return _parse_server(msg)
    except Exception as e:  # defensive: a parser must never raise
        return Refusal(MALFORMED, type(e).__name__)


def _parse_server(msg: WireText) -> Union[ServerMessage, Refusal]:
    if msg.compression != 0:
        return Refusal(BAD_COMPRESSION)
    if len(msg.data) > MAX_BIGDATA_BYTES or len(msg.s1) > MAX_FIELD_BYTES or len(msg.s3) > MAX_FIELD_BYTES:
        return Refusal(TOO_LONG)
    if msg.s1:
        return WeaponText(msg.s1, msg.s2, msg.s3, msg.data) if _name_ok(msg.s1) else Refusal(BAD_NAME)
    t = msg.s2
    if t in (S2_SET, S2_UNSET):
        r = _flag_data(msg.data)
        if isinstance(r, Refusal):
            return r
        return FlagSetMsg(*r) if t == S2_SET else FlagUnsetMsg(r[0])
    if t == S2_EVENTS:
        return EventsMsg(parse_server_event_lines(msg.data))
    if t in (S2_ADDWEAPON, S2_WEAPONSCRIPT, S2_DELETEWEAPON, S2_ADDNPC) or t in S2_NAMED_SCRIPTS:
        if not _name_ok(msg.s3):
            return Refusal(BAD_NAME)
        if t == S2_ADDWEAPON:
            return AddWeapon(msg.s3, decode_addweapon_stamp(msg.data))
        if t == S2_DELETEWEAPON:
            return DeleteWeapon(msg.s3)
        if len(msg.data) > MAX_SCRIPT_BYTES:
            return Refusal(TOO_LONG)
        if t == S2_WEAPONSCRIPT:
            return WeaponScript(msg.s3, msg.data)
        if t == S2_ADDNPC:
            return AddNpc(msg.s3, msg.data)
        return NamedScript(t, msg.s3, msg.data)
    if t == S2_SETMATERIALS:
        return SetMaterials(msg.data)
    if t == S2_RPG:
        return RpgMsg(msg.data.decode("latin-1"))
    return Refusal(UNKNOWN_TYPE)


def parse_client_message(source: Any) -> Union[ParsedLines, Refusal]:
    """Interpret a text message a client sent (as a server reads it): only ``events`` with empty s1 and
    s3 is accepted. Never raises."""
    msg = wire_text(source)
    if msg is None:
        return Refusal(MALFORMED)
    if msg.s2 != S2_EVENTS or msg.s1 or msg.s3:
        return Refusal(NOT_EVENTS)
    if msg.compression != 0:
        return Refusal(BAD_COMPRESSION)
    if len(msg.data) > MAX_CLIENT_TEXT_BYTES:
        return Refusal(TOO_LONG)
    return parse_client_event_lines(msg.data)


# -- builders (server to client) -------------------------------------------------------------

def build_to_weapon(weapon: str, s2: str, s3: str, data: Union[str, bytes]) -> WireText:
    """Text for ``weapon``'s ``onReceiveText(s2, s3, data)`` (s1 set)."""
    raw = data if isinstance(data, bytes) else _latin1(data, "data")
    return _msg(_need_name(weapon, "weapon"), s2, s3, raw)


def build_set(name: str, value: Optional[str] = None) -> WireText:
    """``set``: data ``name`` or ``name=value`` [inf layout]."""
    text = _need_name(name, "flag name") + ("" if value is None else "=" + _need_field(value, "value"))
    return _msg("", S2_SET, "", _latin1(text, "flag"), MAX_LINE_BYTES * 4)


def build_unset(name: str) -> WireText:
    return _msg("", S2_UNSET, "", _latin1(_need_name(name, "flag name"), "flag"), MAX_LINE_BYTES * 4)


def build_server_events(lines: Sequence[ServerLine]) -> WireText:
    """``events`` with the lines joined by a newline, none after the last."""
    if not lines or len(lines) > MAX_EVENT_LINES:
        raise TextProtoError("line count out of range")
    data = _join([format_server_line(x) for x in lines])
    return _msg("", S2_EVENTS, "", data)


def build_addweapon(name: str, stamp: int = 0) -> WireText:
    return _msg("", S2_ADDWEAPON, _need_name(name, "weapon"), encode_addweapon_stamp(stamp))


def build_weaponscript(name: str, bytecode: bytes) -> WireText:
    return _msg("", S2_WEAPONSCRIPT, _need_name(name, "weapon"), bytes(bytecode), MAX_SCRIPT_BYTES)


def build_deleteweapon(name: str) -> WireText:
    return _msg("", S2_DELETEWEAPON, _need_name(name, "weapon"), b"")


def build_addnpc(name: str, script: bytes) -> WireText:
    return _msg("", S2_ADDNPC, _need_name(name, "object"), bytes(script), MAX_SCRIPT_BYTES)


def build_setmaterials(data: Union[str, bytes]) -> WireText:
    raw = data if isinstance(data, bytes) else _latin1(data, "data")
    return _msg("", S2_SETMATERIALS, "", raw, MAX_CLIENT_TEXT_BYTES)


def build_rpg(text: Union[str, bytes]) -> WireText:
    raw = text if isinstance(text, bytes) else _latin1(text, "text")
    return _msg("", S2_RPG, "", raw, MAX_CLIENT_TEXT_BYTES)
