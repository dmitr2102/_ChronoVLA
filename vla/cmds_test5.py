"""Held-out group test5 of command templates (stage 2: holding and repetition), written by an independent
author on 2026-12-18 without seeing the training templates."""

ACTIONS5 = {
    "lift": (
        "pick the blue cube up off the table",
        "hoist the blue cube into the air",
    ),
    "tap": (
        "push down on the top of the blue cube",
        "give the blue cube a firm press from above",
    ),
}

EVENTS5 = (
    "the {c} light comes on",
    "the {c} lamp starts to glow",
)

SINGLE5 = {
    ("ACC", "lamp"): (
        "[when {E},] {A} [{Q} later]{R}.",
        "{A} [{Q} from the moment {E}]{R}.",
        "[exactly {Q} after {E},] please {A}{R}.",
        "[time it so that you] {A} [{Q} after the instant {E}]{R}.",
    ),
    ("ACC", "now"): (
        "[{Q} from now is when you should] {A}{R}.",
        "{A} [{Q} after receiving this command]{R}.",
        "{A} [not right away but in {Q}]{R}.",
        "would you {A} [exactly {Q} from now]{R}?",
    ),
    ("BEG", "lamp"): (
        "[once {E}, let {Q} pass before you] {A}{R}.",
        "[as soon as {E}, count off {Q}; only then] {A}{R}.",
        "[after {E}, pause for {Q}; next,] {A}{R}.",
        "[when {E}, stay put for another {Q} before starting to] {A}{R}.",
    ),
    ("BEG", "now"): (
        "[hold off for {Q} before you] {A}{R}.",
        "[count down {Q}; when the count runs out,] {A}{R}.",
        "[first stay still for {Q}; only afterwards] {A}{R}.",
        "[give it {Q}, after which you may] {A}{R}.",
    ),
}

UNTIMED5 = (
    "could you {A}{R}?",
    "your job is to {A}{R}.",
    "robot, {A}{R}.",
    "be so kind as to {A}{R}.",
)

HOLD_CONT5 = {
    "lift": (
        "keep it suspended",
        "do not set it back down",
    ),
    "tap": (
        "keep pressing down on it",
        "stay pressed against it",
    ),
}

HOLD_ACT5 = {
    "lift": (
        "keep the blue cube up off the table",
        "suspend the blue cube above the table",
    ),
    "tap": (
        "maintain pressure on the top of the blue cube",
        "keep the closed gripper pressed onto the blue cube",
    ),
}

HOLD_CONN5 = (
    " then ",
    ", making sure you ",
    ", after that ",
)

HOLD_FOR5 = (
    "for the next {D}",
    "for a total of {D}",
    "for a period of {D}",
    "throughout the following {D}",
)

# The start time is stated AFTER the hold. (template, "BEG", True if counted from the lamp event {E} else False)
HOLD_CROSS5 = (
    ("{A}{T}[, but begin only {Q} after {E}].", "BEG", True),
    ("{A}{T}[; get started on that {Q} after {E}].", "BEG", True),
    ("{A}{T}[, but do not begin until {Q} from now].", "BEG", False),
    ("{A}{T}[; kick this off {Q} from now].", "BEG", False),
)

# Repetition tail attached after the action (it will be substituted for {R}): (tail, "count") uses {P} and {N};
# (tail, "total") uses {P} and {M}. The whole tail is one bracketed time expression preceded by a space.
REPEAT_TAIL5 = (
    (" [{N}, at intervals of {P}]", "count"),
    (" [{N} in a row, each {P} after the last]", "count"),
    (" [every {P}, but only {N}]", "count"),
    (" [every {P}, stopping after {M}]", "total"),
    (" [repeatedly for {M}, {P} apart]", "total"),
    (" [at intervals of {P} throughout the next {M}]", "total"),
)

# Repetition stated BEFORE the action (complete templates with {A}, no {R}): (template, "count" | "total")
REPEAT_PRE5 = (
    ("[do the following {N}, leaving {P} from each start to the next:] {A}.", "count"),
    ("[{N} in all, {P} apart,] {A}.", "count"),
    ("[throughout the next {M},] {A} [every {P}].", "total"),
    ("[keep doing the following for {M}, with a fresh start every {P}:] {A}.", "total"),
)
