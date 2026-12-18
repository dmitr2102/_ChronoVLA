"""Точный разбор длительностей в тексте команды (этап 1, решение 5).

Длительность — число и единица: «12.5 seconds», «2 minutes», «twenty-five seconds», «half a minute»,
«a minute and a half», «90 s». Значение в секундах считает код, сеть его не читает и выдумать не может.
Число без единицы длительностью не считается.

    quantities(text) -> [(начало, конец, секунд), ...] в порядке текста
    counts(text)     -> [(начало, конец, сколько раз), ...] — счётчик повторов: «five times», «5 times», «twice»
"""
import re

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_VAL = {w: i for i, w in enumerate(_ONES)}
_VAL.update({w: 20 + 10 * i for i, w in enumerate(_TENS)})
_UNIT = {"s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
         "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
         "h": 3600.0, "hour": 3600.0, "hours": 3600.0}

_W = (rf"(?:(?:{'|'.join(_TENS)})(?:[- ](?:{'|'.join(_ONES[1:10])}))?"
      rf"|{'|'.join(sorted(_ONES, key=len, reverse=True))})")
_D = r"\d+(?:\.\d+)?"
_UW = r"(?:seconds?|minutes?|hours?)"                 # единица словом
_UA = r"(?:seconds?|secs?|s|minutes?|mins?|hours?|h)"  # единица словом или сокращением (только после цифр)
_RX = re.compile("|".join([
    rf"\bhalf an? (?P<u1>{_UW})\b",                                       # half a minute
    rf"(?<![\w.])(?P<n2>{_D}|{_W}|an?) and a half (?P<u2>{_UW})\b",       # one and a half minutes
    rf"(?<![\w.])(?P<n3>{_D}|{_W}|an?) (?P<u3>{_UW}) and a half\b",       # a minute and a half
    rf"(?<![\w.])(?P<n4>{_D})\s?(?P<u4>{_UA})\b",                         # 12.5 seconds, 90s, 2 min
    rf"\b(?P<n5>{_W}|an?) (?P<u5>{_UW})\b",                               # twenty-five seconds, a minute
]), re.I)


def _num(s):
    s = s.lower()
    if s in ("a", "an"):
        return 1.0
    if s[0].isdigit():
        return float(s)
    return float(sum(_VAL[w] for w in re.split(r"[- ]", s)))


def quantities(text):
    """Все длительности в тексте: [(начало, конец, секунд)]."""
    out = []
    for m in _RX.finditer(text):
        g = m.groupdict()
        if g["u1"]:
            v = 0.5 * _UNIT[g["u1"].lower()]
        elif g["u2"]:
            v = (_num(g["n2"]) + 0.5) * _UNIT[g["u2"].lower()]
        elif g["u3"]:
            v = (_num(g["n3"]) + 0.5) * _UNIT[g["u3"].lower()]
        elif g["u4"]:
            v = _num(g["n4"]) * _UNIT[g["u4"].lower()]
        else:
            v = _num(g["n5"]) * _UNIT[g["u5"].lower()]
        out.append((m.start(), m.end(), round(v, 6)))
    return out


_CNT = re.compile(rf"(?<![\w.])(?:(?P<n>\d+|{_W}) times|(?P<w>twice|thrice))\b", re.I)


def counts(text):
    """Счётчики повторов в тексте: [(начало, конец, сколько раз)]. Число читает код (этап 2, повтор).
    «once» счётчиком не считается: «once every 3 seconds» — это период."""
    out = []
    for m in _CNT.finditer(text):
        if m.group("w"):
            v = {"twice": 2, "thrice": 3}[m.group("w").lower()]
        else:
            v = int(_num(m.group("n")))
        out.append((m.start(), m.end(), v))
    return out


def words(n):
    """Целое 0–99 словами: 25 -> «twenty-five»."""
    n = int(n)
    assert 0 <= n < 100, n
    if n < 20:
        return _ONES[n]
    return _TENS[n // 10 - 2] + ("-" + _ONES[n % 10] if n % 10 else "")


if __name__ == "__main__":
    tests = {
        "Place the blue cube on the red disc 12.5 seconds after the green lamp lights up.": [12.5],
        "Wait 7 seconds, then put the blue cube on the red disc.": [7.0],
        "Tap the blue cube in twenty-five seconds and put it on the red disc 2 minutes after the lamp turns yellow.": [25.0, 120.0],
        "Pick up the blue cube half a minute after the green light comes on.": [30.0],
        "Wait a minute and a half, then tap the blue cube.": [90.0],
        "Wait one and a half minutes, then tap the blue cube.": [90.0],
        "Put it there 90s from now; the second 1.5 min after the lamp turns green.": [90.0, 90.0],
        "Grab the blue cube in an hour, the first ninety seconds after that.": [3600.0, 90.0],
        "Put the blue cube on the red disc as soon as the second lamp lights up.": [],
        "Do the second forty seconds after the lamp turns green, the first 3 secs after it.": [40.0, 3.0],
        "Tap the blue cube exactly 0.75 seconds from now, then again in 2 and a half seconds.": [0.75, 2.5],
        "Tap the cube a second after the green lamp lights up.": [1.0],
    }
    for t, want in tests.items():
        got = [v for _, _, v in quantities(t)]
        assert got == want, (t, got, want)
    assert [words(n) for n in (0, 7, 13, 20, 25, 99)] == ["zero", "seven", "thirteen", "twenty", "twenty-five", "ninety-nine"]
    ctests = {"Tap the blue cube every 3 seconds, five times.": [5], "Press it twice, once every 2.5 seconds.": [2],
              "Every 4 seconds tap the cube, 12 times in total.": [12], "Tap the cube twenty-one times, every two seconds.": [21],
              "Wait 5 seconds, then tap the cube.": [], "Tap it 3 times.": [3]}
    for t, want in ctests.items():
        got = [v for _, _, v in counts(t)]
        assert got == want, (t, got, want)
    assert [v for _, _, v in quantities("Tap the blue cube every 3 seconds, five times.")] == [3.0]
    print(f"quant: {len(tests)} примеров разобраны верно")
