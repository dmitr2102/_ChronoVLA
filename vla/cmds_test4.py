"""Held-out group test4 of command templates (stage 2: holding and repetition), written by an independent
author on 2026-12-18 without seeing the training templates."""

ACTIONS4 = {
    "lift": (
        "bring the blue cube up off the table",
        "get the blue cube up in the air",
    ),
    "tap": (
        "push down on the top of the blue cube with the gripper closed",
        "touch the blue cube from above with the closed gripper",
    ),
}

EVENTS4 = (
    "the {c} lamp comes on",
    "you see the {c} light switch on",
)

SINGLE4 = {
    ("ACC", "lamp"): (
        "[exactly {Q} after {E},] {A}{R}.",
        "{A} [{Q} from the moment {E}]{R}.",
        "[once {E},] {A} [{Q} later]{R}.",
        "[keep an eye on the lamps and, {Q} after {E},] {A}{R}.",
    ),
    ("ACC", "now"): (
        "{A} [after exactly {Q}]{R}.",
        "can you[, {Q} from now,] {A}{R}?",
        "[start the clock: at {Q},] {A}{R}.",
        "[{Q} from this moment is when you should] {A}{R}.",
    ),
    ("BEG", "lamp"): (
        "[once {E}, hold off for {Q} and only then] {A}{R}.",
        "[after {E}, wait another {Q} before you] {A}{R}.",
        "[do nothing until {E}; stay still for {Q} longer, and then] {A}{R}.",
        "[sit tight until {E} and for {Q} after that, then] {A}{R}.",
    ),
    ("BEG", "now"): (
        "[hang on for {Q} before you] {A}{R}.",
        "[give it {Q}, and then] {A}{R}.",
        "could you[ first let {Q} pass and then] {A}{R}?",
        "[pause for {Q}; after that, go ahead and] {A}{R}.",
    ),
}

UNTIMED4 = (
    "go ahead and {A}{R}.",
    "could you {A}{R}?",
    "robot, {A}{R}.",
    "your task is to {A}{R}.",
)

HOLD_CONT4 = {
    "lift": (
        "keep it aloft",
        "hold it up there",
    ),
    "tap": (
        "keep the pressure on it",
        "keep it pinned down",
    ),
}

HOLD_ACT4 = {
    "lift": (
        "keep the blue cube up off the table",
        "hold the blue cube in mid-air",
    ),
    "tap": (
        "hold the blue cube down with the closed gripper",
        "keep pushing down on the top of the blue cube",
    ),
}

HOLD_CONN4 = (
    " and just ",
    " and afterwards ",
    ", and after that ",
)

HOLD_FOR4 = (
    "for a solid {D}",
    "for a whole {D}",
    "for a duration of {D}",
    "for a stretch of {D}",
)

# The start time is stated AFTER the hold. (template, "BEG", True if counted from the lamp event {E} else False)
HOLD_CROSS4 = (
    ("{A}{T}[, but only start {Q} after {E}].", "BEG", True),
    ("{A}{T}[, and get going on this {Q} after {E}].", "BEG", True),
    ("{A}{T}[, but don't begin for another {Q}].", "BEG", False),
    ("could you {A}{T}[, but first let {Q} pass]?", "BEG", False),
)

# Repetition tail attached after the action (it will be substituted for {R}): (tail, "count") uses {P} and {N};
# (tail, "total") uses {P} and {M}. The whole tail is one bracketed time expression preceded by a space.
REPEAT_TAIL4 = (
    (" [{N}, spaced {P} apart]", "count"),
    (" [at intervals of {P}, {N} altogether]", "count"),
    (" [{N} in a row, repeating every {P}]", "count"),
    (" [every {P} over the next {M}]", "total"),
    (" [every {P}, and keep that up for {M}]", "total"),
    (" [again and again for {M}, {P} apart]", "total"),
)

# Repetition stated BEFORE the action (complete templates with {A}, no {R}): (template, "count" | "total")
REPEAT_PRE4 = (
    ("[do this {N}, every {P}:] {A}.", "count"),
    ("[spacing your moves {P} apart,] {A} [{N}].", "count"),
    ("[over the next {M}, every {P},] {A}.", "total"),
    ("[keep this going for {M}, with a repeat every {P}:] {A}.", "total"),
)
