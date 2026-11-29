"""The text-channel codec: byte-checked vectors, round trips, hostile input, a seeded fuzz.

Evidence for the byte cases: the C++ port link.cpp:780-800 (in the third-party client repro; "Lines
joined by newlines, with none after the last: the 5.12 sent `t gui,ConfProbe,cf,ready,1` as 26 bytes",
conformance C008) and torque-engine-4x.md:217-235 for the line grammar. The addweapon stamp bytes are
checked against reborn_protocol.codec (CString::writeGInt5) because no capture shows them.
"""
import random
import time

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from link3d_server_support import Loopback

from reborn_protocol.codec import PacketBuilder
from reborn_protocol.link3d import textproto as tp
from reborn_protocol.link3d.bigdata import TextMessage
from reborn_protocol.link3d.link_events import TextChannelMessage
from reborn_protocol.link3d.server_link import TextReceived


# -- byte-exact: the 5.12 conformance line ---------------------------------------------------------

def test_conf_probe_is_26_bytes_and_has_no_trailing_newline():
    line = tp.Trigger("gui", "ConfProbe", ("cf", "ready", "1"))
    text = tp.format_client_line(line)
    assert text == "t gui,ConfProbe,cf,ready,1"
    assert len(text.encode("latin-1")) == 26                  # link.cpp:785-786
    msgs, bad = tp.pack_client_lines([line])
    assert not bad and len(msgs) == 1
    assert msgs[0].data == b"t gui,ConfProbe,cf,ready,1" and len(msgs[0].data) == 26
    assert (msgs[0].s1, msgs[0].s2, msgs[0].s3) == ("", "events", "")


def test_lines_are_joined_by_one_newline_none_after_the_last():
    msgs, _ = tp.pack_client_lines([tp.WeaponRequest("W"), tp.FlagSet("a", "b"), tp.Trigger("weapon", "W", ("x",))])
    assert msgs[0].data == b"w W\ns a=b\nt weapon,W,x"        # link.cpp:787-788; torque-engine-4x.md:240-244
    assert not msgs[0].data.endswith(b"\n")


def test_client_line_grammar_from_the_sources():
    r = tp.parse_client_event_lines(b"w -Move3D\ns client.evflag3=7\nt gui,Ev3D,a,b")
    assert r.lines == (tp.WeaponRequest("-Move3D"), tp.FlagSet("client.evflag3", "7"), tp.Trigger("gui", "Ev3D", ("a", "b")))
    assert not r.refused


def test_server_line_grammar_from_the_sources():
    r = tp.parse_server_event_lines(b"s flag=1\nt Weap,weapon,Go,1,2,3\nt N,npc,Hit")
    assert r.lines == (tp.ServerFlagLine("flag=1"), tp.ServerTriggerLine("Weap", "weapon", "Go", "1,2,3"),
                       tp.ServerTriggerLine("N", "npc", "Hit", ""))
    assert r.lines[0].name == "flag" and r.lines[0].value == "1"


# -- addweapon stamp ---------------------------------------------------------------------------------

@pytest.mark.parametrize("v", [0, 1, 127, 128, 0x3FFF, 1_700_000_000, 0xFFFFFFFF])
def test_stamp_matches_the_gint5_writer(v):
    enc = tp.encode_addweapon_stamp(v)
    assert enc == PacketBuilder().write_gint5(v).build()
    assert len(enc) == 5 and tp.decode_addweapon_stamp(enc) == v


@given(st.integers(0, 0xFFFFFFFF))
def test_stamp_round_trip(v):
    assert tp.decode_addweapon_stamp(tp.encode_addweapon_stamp(v)) == v


@pytest.mark.parametrize("bad", [b"", b"1234", b"123456", b"\x00" * 5, b"\xff" * 5])
def test_stamp_decoder_refuses_bad_data(bad):
    assert tp.decode_addweapon_stamp(bad) is None


@pytest.mark.parametrize("v", [-1, 2 ** 32, True, "1", 1.5])
def test_stamp_encoder_refuses(v):
    with pytest.raises(tp.TextProtoError):
        tp.encode_addweapon_stamp(v)


# -- server messages: build then parse ---------------------------------------------------------------

def test_every_server_type_round_trips():
    cases = [
        (tp.build_set("a.b", "1"), tp.FlagSetMsg("a.b", "1")),
        (tp.build_set("a"), tp.FlagSetMsg("a", None)),
        (tp.build_unset("a"), tp.FlagUnsetMsg("a")),
        (tp.build_addweapon("-Move3D", 77), tp.AddWeapon("-Move3D", 77)),
        (tp.build_weaponscript("W", b"\x00\x01\xff"), tp.WeaponScript("W", b"\x00\x01\xff")),
        (tp.build_deleteweapon("W"), tp.DeleteWeapon("W")),
        (tp.build_addnpc("npc1", b"code"), tp.AddNpc("npc1", b"code")),
        (tp.build_setmaterials("a,b"), tp.SetMaterials(b"a,b")),
        (tp.build_rpg("hello"), tp.RpgMsg("hello")),
        (tp.build_to_weapon("W", "chat", "x", "payload"), tp.WeaponText("W", "chat", "x", b"payload")),
    ]
    for msg, want in cases:
        assert msg.compression == 0
        assert tp.parse_server_message(msg) == want


def test_server_events_round_trip_and_no_trailing_newline():
    lines = [tp.ServerFlagLine("f=1"), tp.ServerTriggerLine("W", "gui", "Show", "a,b")]
    m = tp.build_server_events(lines)
    assert m.data == b"s f=1\nt W,gui,Show,a,b"
    got = tp.parse_server_message(m)
    assert isinstance(got, tp.EventsMsg) and list(got.parsed.lines) == lines


def test_named_scripts_and_unknown_types():
    m = tp.WireText("", "ganiscript", "x", b"d")
    assert tp.parse_server_message(m) == tp.NamedScript("ganiscript", "x", b"d")
    assert tp.parse_server_message(tp.WireText("", "bogus", "", b"")) == tp.Refusal(tp.UNKNOWN_TYPE)
    assert tp.parse_server_message(tp.WireText("", "set", "", b"", 1)) == tp.Refusal(tp.BAD_COMPRESSION)
    assert tp.parse_server_message(None) == tp.Refusal(tp.MALFORMED)


def test_bad_addweapon_data_parses_with_no_stamp():
    assert tp.parse_server_message(tp.WireText("", "addweapon", "W", b"xx")) == tp.AddWeapon("W", None)


# -- builders refuse the unsendable ------------------------------------------------------------------

@pytest.mark.parametrize("call", [
    lambda: tp.build_set("a b\n"), lambda: tp.build_set(""), lambda: tp.build_set("a=b"), lambda: tp.build_set("a", "x\ny"),
    lambda: tp.build_unset("x" * 65), lambda: tp.build_addweapon("W,x"), lambda: tp.build_addweapon("\x00"),
    lambda: tp.build_weaponscript("W", b"x" * (tp.MAX_SCRIPT_BYTES + 1)), lambda: tp.build_addnpc(" W", b""),
    lambda: tp.build_rpg("snow☃"), lambda: tp.build_rpg("a\x00b"), lambda: tp.build_to_weapon("", "a", "b", ""),
    lambda: tp.build_server_events([]), lambda: tp.build_server_events([tp.ServerFlagLine("a\nb")]),
    lambda: tp.build_server_events([tp.ServerTriggerLine("W", "Bad Kind", "A")]),
    lambda: tp.build_server_events([tp.ServerTriggerLine("W", "gui", "A", "x" * 2000)]),
    lambda: tp.build_to_weapon("W", "s" * 256, "", ""),
])
def test_builders_refuse(call):
    with pytest.raises(tp.TextProtoError):
        call()


@pytest.mark.parametrize("line", [
    tp.Trigger("gui", "W", ("a,b",)), tp.Trigger("gui", "W", ("a\nb",)), tp.Trigger("GUI", "W"), tp.Trigger("gui", ""),
    tp.Trigger("gui", "W", ("x" * 300,)), tp.FlagSet("a=b", "c"), tp.FlagSet("a", "line1\nline2"),
    tp.FlagSet("a", "\x00"), tp.WeaponRequest(""), tp.WeaponRequest("a\nw b"), "not a line",
])
def test_client_line_builder_refuses(line):
    if isinstance(line, str):
        msgs, bad = tp.pack_client_lines([line])
        assert not msgs and len(bad) == 1
        return
    with pytest.raises(tp.TextProtoError):
        tp.format_client_line(line)
    msgs, bad = tp.pack_client_lines([line])
    assert not msgs and len(bad) == 1


def test_flag_value_may_hold_commas_and_equals_but_trigger_params_may_not_hold_commas():
    s = tp.format_client_line(tp.FlagSet("a", "x=1,y=2"))
    assert tp.parse_client_event_lines(s.encode()).lines == (tp.FlagSet("a", "x=1,y=2"),)


# -- packing under a byte cap -------------------------------------------------------------------------

def test_packing_respects_the_cap_and_keeps_order():
    lines = [tp.FlagSet("f%d" % i, "v" * 30) for i in range(200)]
    msgs, bad = tp.pack_client_lines(lines, cap=300)
    assert not bad and len(msgs) > 1
    assert all(len(m.data) <= 300 and not m.data.endswith(b"\n") for m in msgs)
    back = []
    for m in msgs:
        r = tp.parse_client_message(m)
        assert not r.refused
        back += list(r.lines)
    assert back == lines


def test_pack_line_longer_than_cap_is_refused_not_split():
    msgs, bad = tp.pack_client_lines([tp.FlagSet("a", "x" * 150), tp.WeaponRequest("W")], cap=100)
    assert [m.data for m in msgs] == [b"w W"] and [b.reason for b in bad] == [tp.TOO_LONG]


# -- hostile input -------------------------------------------------------------------------------------

def test_thousands_of_lines_are_counted():
    data = b"\n".join(b"w W%d" % i for i in range(5000))
    r = tp.parse_client_event_lines(data)
    assert len(r.lines) == tp.MAX_EVENT_LINES and r.refused[tp.TOO_MANY_LINES] == 5000 - tp.MAX_EVENT_LINES


def test_over_long_lines_and_empty_lines():
    r = tp.parse_client_event_lines(b"s a=" + b"x" * 500 + b"\n\nw ok\n")
    assert r.lines == (tp.WeaponRequest("ok"),)
    assert r.refused == {tp.TOO_LONG: 1, tp.EMPTY_LINE: 2}


@pytest.mark.parametrize("bad", [b"w a\x00b", b"w a\rb", b"w a\x07", b"w a\x7f", b"s a=\x85", b"s a=\x1b[0m", b"t gui,W,\x00"])
def test_control_characters_refused(bad):
    r = tp.parse_client_event_lines(bad)
    assert not r.lines and r.refused == {tp.BAD_CHAR: 1}


@pytest.mark.parametrize("bad,reason", [
    (b"w", tp.MALFORMED), (b"w ", tp.MALFORMED), (b"w  W", tp.BAD_NAME), (b"w a,b", tp.BAD_NAME), (b"w a=b", tp.BAD_NAME),
    (b"s a", tp.MALFORMED), (b"s =v", tp.BAD_NAME), (b"s a,b=c", tp.BAD_NAME), (b"t gui", tp.MALFORMED),
    (b"t Gui,W", tp.BAD_KIND), (b"t ,W", tp.BAD_KIND), (b"t gui,,x", tp.BAD_NAME), (b"o x,y", tp.UNKNOWN_CODE),
    (b"g gani,x", tp.UNKNOWN_CODE), (b"zz", tp.UNKNOWN_CODE), (b"w\tx", tp.BAD_CHAR),
])
def test_names_separators_and_codes(bad, reason):
    r = tp.parse_client_event_lines(bad)
    assert not r.lines and r.refused == {reason: 1}


def test_latin1_high_bytes_round_trip_and_invalid_utf8_is_just_latin1():
    r = tp.parse_client_event_lines(b"s a=\xe9\xff\xc3\xa9")
    assert r.lines == (tp.FlagSet("a", "\xe9\xff\xc3\xa9"),)
    assert tp.format_client_line(r.lines[0]).encode("latin-1") == b"s a=\xe9\xff\xc3\xa9"


def test_client_message_must_be_a_plain_events_message():
    ok = tp.WireText("", "events", "", b"w W")
    assert tp.parse_client_message(ok).lines == (tp.WeaponRequest("W"),)
    for m in (tp.WireText("W", "events", "", b""), tp.WireText("", "events", "x", b""), tp.WireText("", "set", "", b"")):
        assert tp.parse_client_message(m) == tp.Refusal(tp.NOT_EVENTS)
    assert tp.parse_client_message(tp.WireText("", "events", "", b"", 2)) == tp.Refusal(tp.BAD_COMPRESSION)
    assert tp.parse_client_message(tp.WireText("", "events", "", b"x" * 70000)) == tp.Refusal(tp.TOO_LONG)


def test_kind_routes_as_data():
    assert tp.route_for_kind("weapon") == tp.route_for_kind("gui") == tp.ROUTE_SERVERSIDE == "serverside"
    assert tp.route_for_kind("npc") == "servernpc"
    assert tp.route_for_kind("rc") == tp.route_for_kind("torque") == "drop"
    assert tp.route_for_kind("zzz") is None
    assert set(tp.SERVERSIDE_KINDS) == {"weapon", "gui"} and tp.NPC_KINDS == ("npc",) and set(tp.DROPPED_KINDS) == {"rc", "torque"}


# -- properties and fuzz --------------------------------------------------------------------------------

NAME = st.text(alphabet=st.characters(min_codepoint=33, max_codepoint=126, blacklist_characters=",="), min_size=1, max_size=30)
VAL = st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=255, blacklist_categories=("Cc",)), max_size=40)
PARAM = VAL.filter(lambda s: "," not in s)
LINE = st.one_of(
    NAME.map(tp.WeaponRequest),
    st.builds(tp.FlagSet, NAME, VAL),
    st.builds(tp.Trigger, st.sampled_from(["weapon", "gui", "npc", "rc", "torque"]), NAME, st.lists(PARAM, max_size=5).map(tuple)),
)


@settings(deadline=500, max_examples=300, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(LINE, min_size=1, max_size=60), st.integers(250, 2000))
def test_pack_parse_round_trip(lines, cap):
    msgs, bad = tp.pack_client_lines(lines, cap)
    got = []
    for m in msgs:
        assert len(m.data) <= cap
        r = tp.parse_client_message(m)
        assert not r.refused
        got += r.lines
    refused = len(bad)
    assert len(got) + refused == len(lines)
    if not bad:
        assert got == lines


@settings(deadline=500, max_examples=200, suppress_health_check=[HealthCheck.too_slow])
@given(st.binary(max_size=3000))
def test_parsers_never_raise_on_random_bytes(data):
    tp.parse_client_event_lines(data)
    tp.parse_server_event_lines(data)
    for s2 in ("set", "events", "addweapon", "weaponscript", "rpg", "x"):
        tp.parse_server_message(tp.WireText("", s2, "n", data))
        tp.parse_client_message(tp.WireText("", s2, "", data))
    tp.decode_addweapon_stamp(data)


def test_seeded_fuzz_with_a_deadline():
    rng = random.Random(20261129)
    alphabet = b"wst ,=\n\x00\x07\xe9\xff-.abcXYZ019"
    end = time.monotonic() + 5.0
    n = 0
    while time.monotonic() < end and n < 20000:
        data = bytes(rng.choice(alphabet) for _ in range(rng.randint(0, 400)))
        tp.parse_client_event_lines(data)
        tp.parse_server_event_lines(data)
        tp.parse_server_message(tp.WireText(rng.choice(["", "W"]), rng.choice(["events", "set", "addweapon", "x"]), "n", data))
        n += 1
    assert n >= 1000


# -- wired into the links ---------------------------------------------------------------------------------

def test_wire_text_accepts_link_event_shapes():
    tm = TextMessage("", "rpg", "", b"hi")
    for src in (tm, TextChannelMessage(tm), TextReceived("", "events", "", b"w W")):
        assert tp.wire_text(src) is not None
    assert tp.wire_text(object()) is None


def test_loopback_typed_both_ways():
    lb = Loopback(seed=3)
    lb.run(60, until=lambda: lb.server is not None and lb.client.state.name == "CONNECTED")
    lb.run(20)
    lb.client_events.clear()
    lb.server_events.clear()
    assert lb.server.send_message(tp.build_addweapon("W", 5))
    assert lb.server.send_message(tp.build_server_events([tp.ServerFlagLine("f=1")]))
    assert lb.client.send_client_line(tp.Trigger("gui", "ConfProbe", ("cf", "ready", "1")))
    assert not lb.client.send_client_line(tp.Trigger("gui", "W", ("a\nb",)))
    lb.run(60, until=lambda: len([e for e in lb.client_events if isinstance(e, TextChannelMessage)]) == 2
           and any(isinstance(e, TextReceived) for e in lb.server_events))
    typed = [lb.client.parse_text_message(e) for e in lb.client_events if isinstance(e, TextChannelMessage)]
    assert typed[0] == tp.AddWeapon("W", 5) and typed[1].parsed.lines == (tp.ServerFlagLine("f=1"),)
    got = [lb.server.parse_text_message(e) for e in lb.server_events if isinstance(e, TextReceived)]
    assert got[0].lines == (tp.Trigger("gui", "ConfProbe", ("cf", "ready", "1")),)
