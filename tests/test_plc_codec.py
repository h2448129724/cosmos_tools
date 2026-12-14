import pytest
from apps.plc_debug.codec import encode, decode, width


def test_width():
    assert width("BOOL") == width("INT16") == width("UINT16") == 1
    assert width("INT32") == width("UINT32") == width("FLOAT32") == 2
    assert width("FLOAT64") == 4 and width("ASCII", 7) == 7 and width("UTF8", 60) == 60
    for kind, words in (("ASCII", 0), ("UTF8", 61), ("NOPE", 1)):
        with pytest.raises(ValueError):
            width(kind, words)


def test_bool_and_int_bounds():
    for text in ("ON", "1", "true"):
        assert encode(text, "BOOL") == (1,)
    for text in ("OFF", "0", "false"):
        assert encode(text, "BOOL") == (0,)
    assert decode((1,), "BOOL") == "ON" and decode((0,), "BOOL") == "OFF"
    assert encode("-1", "INT16") == (65535,) and decode((32768,), "INT16") == "-32768"
    assert encode("32767", "INT16") == (32767,) and encode("65535", "UINT16") == (65535,)
    assert encode("0x10", "UINT16") == (16,) and encode("0b1010", "INT16") == (10,)
    assert encode("2147483647", "INT32") == (0x7FFF, 0xFFFF)
    assert encode("-2147483648", "INT32") == (0x8000, 0) and encode("4294967295", "UINT32") == (0xFFFF, 0xFFFF)
    for text, kind in (
        ("32768", "INT16"),
        ("-32769", "INT16"),
        ("-1", "UINT16"),
        ("65536", "UINT16"),
        ("4294967296", "UINT32"),
        ("maybe", "BOOL"),
    ):
        with pytest.raises(ValueError):
            encode(text, kind)
    with pytest.raises(ValueError):
        decode((2,), "BOOL")


def test_orders_and_float():
    assert encode("0x12345678", "UINT32") == (0x1234, 0x5678)
    assert encode("0x12345678", "UINT32", "BADC") == (0x3412, 0x7856)
    assert encode("0x12345678", "UINT32", "CDAB") == (0x5678, 0x1234)
    assert encode("0x12345678", "UINT32", "DCBA") == (0x7856, 0x3412)
    assert decode((0x7856, 0x3412), "UINT32", "DCBA") == "305419896"
    assert encode("1", "FLOAT32") == (0x3F80, 0)
    assert encode("1", "FLOAT32", "BADC") == (0x803F, 0)
    assert encode("1", "FLOAT32", "CDAB") == (0, 0x3F80)
    assert encode("1", "FLOAT32", "DCBA") == (0, 0x803F)
    assert encode("1", "FLOAT64") == (0x3FF0, 0, 0, 0)
    assert encode("1", "FLOAT64", "DCBA") == (0, 0, 0, 0xF03F)
    assert float(decode((0x3F80, 0), "FLOAT32")) == 1.0
    assert float(decode(encode("-12.5", "FLOAT64", "CDAB"), "FLOAT64", "CDAB")) == -12.5
    for text in ("nan", "inf", "-inf"):
        with pytest.raises(ValueError):
            encode(text, "FLOAT32")


def test_text_and_rejects():
    assert encode("AB", "ASCII") == (0x4142,) and encode("A", "ASCII") == (0x4100,)
    assert encode("AB", "ASCII", "BADC") == (0x4241,)
    assert encode("ABCD", "ASCII", "CDAB", 2) == (0x4344, 0x4142)
    assert encode("ABCD", "ASCII", "DCBA", 2) == (0x4443, 0x4241)
    assert decode((0x4142, 0), "ASCII", words=2) == "AB" and encode("", "UTF8", words=2) == (0, 0)
    assert encode("é", "UTF8") == (0xC3A9,) and decode((0xC3A9,), "UTF8") == "é"
    for args in (("ABC", "ASCII"), ("A\x00B", "ASCII", "ABCD", 2), ("éé", "UTF8"), ("1", "INT16", "XXXX")):
        with pytest.raises(ValueError):
            encode(*args)
    with pytest.raises(ValueError):
        decode((1, 2), "INT16")


def test_out_of_range_float_and_truncated_values():
    with pytest.raises(ValueError):
        encode("1e100", "FLOAT32")
    for text, kind in (("1e-50", "FLOAT32"), ("1E-900", "FLOAT64"), ("1_2", "FLOAT64")):
        with pytest.raises(ValueError):
            encode(text, kind)
    assert encode("-0.0e-100", "FLOAT32") == (0x8000, 0)
    with pytest.raises(ValueError):
        decode((0x7F80, 0), "FLOAT32")
    with pytest.raises(ValueError):
        decode((0x4100, 0x4200), "ASCII", words=2)
    with pytest.raises(ValueError):
        decode((0xFFFF,), "UTF8")
    for kind in ("UINT16", "INT16", "UINT32", "INT32", "FLOAT32", "FLOAT64"):
        for order in ("ABCD", "BADC", "CDAB", "DCBA"):
            raw = encode("0123" if "INT" in kind else "2.51367", kind, order)
            assert encode(decode(raw, kind, order), kind, order) == raw
