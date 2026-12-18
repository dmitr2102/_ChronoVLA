"""Held-out group test3 of command templates, written by an independent author on 2026-12-17
without seeing the training templates."""

ACTIONS3 = {
    "place": ("drop the blue cube onto the red disc", "transfer the blue cube onto the red disc"),
    "place_it": ("drop it onto the red disc", "transfer it onto the red disc"),
    "pick": ("seize the blue cube", "close the gripper around the blue cube"),
    "tap": ("give the blue cube a tap", "poke the top of the blue cube"),
    "lift": ("hoist the blue cube", "lift the blue cube off the disc"),
}

EVENTS3 = ("the {c} lamp starts to glow", "the {c} light flashes on")

SINGLE3 = {
    ("ACC", "lamp"): (
        "[once {E},] {A} [{Q} later]{R}.",
        "{A} [exactly {Q} after {E}]{R}, please.",
        "could you {A} [{Q} from the moment {E}]{R}?",
        "[{Q} after {E},] {A}{R}.",
    ),
    ("ACC", "now"): (
        "{A} [in {Q}]{R}.",
        "[{Q} from now,] {A}{R}.",
        "please {A} [{Q} from now]{R}.",
        "i'd like you to {A} [in exactly {Q}]{R}.",
    ),
    ("BEG", "lamp"): (
        "[after {E}, wait {Q} and then] {A}{R}.",
        "[wait for {E}, then let {Q} pass, and] {A}{R}.",
        "[as soon as {E}, count off {Q}, then] {A}{R}.",
        "[once {E}, give it {Q}, then] {A}{R}.",
    ),
    ("BEG", "now"): (
        "[wait {Q}, then] {A}{R}.",
        "[let {Q} go by and then] {A}{R}.",
        "[hold still for {Q}, after that] {A}{R}.",
        "[pause for {Q} first, and then] {A}{R}.",
    ),
}

UNTIMED3 = (
    "please {A}{R}.",
    "{A}{R} [right now].",
    "could you {A}{R}, please?",
    "go ahead and {A}{R}.",
)

DOUBLE3 = (
    ("{A1} [{Q1} after {E1}], and {A2} [{Q2} after {E2}].", "ACC", "ACC", "E1", "E2"),
    ("[when {E1},] {A1} [{Q1} later]; [when {E2},] {A2} [{Q2} later].", "ACC", "ACC", "E1", "E2"),
    ("[after {E1}, wait {Q1} and then] {A1}; [after {E2}, wait {Q2} and then] {A2}.", "BEG", "BEG", "E1", "E2"),
    ("[once {E1}, wait {Q1}, then] {A1}, and [counting from that same moment, wait {Q2}, then] {A2}.",
     "BEG", "BEG", "E1", "E1"),
    ("[wait for {E1}, let {Q1} pass, then] {A1}, and {A2} [{Q2} after {E2}].", "BEG", "ACC", "E1", "E2"),
    ("{A1} [in {Q1}], and [after {E1}, wait {Q2}, then] {A2}.", "ACC", "BEG", "now", "E1"),
    ("[{Q1} from now,] {A1}; {A2} [{Q2} after {E1}].", "ACC", "ACC", "now", "E1"),
    ("[after {E1}, wait {Q1} and] {A1}; also {A2} [{Q2} from now].", "BEG", "ACC", "E1", "now"),
    ("[counting from when {E1},] {A1} [after {Q1}] and {A2} [after {Q2}].", "ACC", "ACC", "E1", "E1"),
    ("{A1} and {A2}: [do the second one {Q2} after {E1} and the first one {Q1} after {E2}].",
     "ACC", "ACC", "E2", "E1"),
    ("{A1} and {A2}: [the latter {Q2} from now, the former {Q1} after {E1}].", "ACC", "ACC", "E1", "now"),
    ("{A1} and {A2}. [For the second, wait {Q2} after {E1} before starting; "
     "for the first, wait {Q1} from now before starting].", "BEG", "BEG", "now", "E1"),
    ("{A1} [{Q1} after {E1}], and [once {E2}, wait {Q2} before you] {A2}.", "ACC", "BEG", "E1", "E2"),
    ("{A1} [in {Q1}] and {A2} [in {Q2}].", "ACC", "ACC", "now", "now"),
)
