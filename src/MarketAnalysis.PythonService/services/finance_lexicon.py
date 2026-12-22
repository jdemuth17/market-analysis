"""Finance and trading vocabulary for VADER.

VADER's word list comes from general social media: it has no entry for "surge", "plunge",
"beat", "downgrade" or "bullish", and counts "shares" as positive. Values use VADER's own
scale, -4 (most negative) to +4 (most positive).
"""

import re

# Word -> value, applied to every listed form
_GROUPS: list[tuple[float, str]] = [
    (2.5, "surge surges surged surging soar soars soared soaring skyrocket skyrockets skyrocketed"),
    (2.0, "rally rallies rallied rallying jump jumps jumped beat beats topped upgrade upgrades upgraded "
          "outperform outperforms outperformed bullish breakout undervalued"),
    (1.3, "rise rises rising climb climbs climbed rebound rebounds rebounded uptrend buyback buybacks "
          "bull bulls exceeds exceeded overweight"),
    (-2.5, "plunge plunges plunged plunging plummet plummets plummeted crash crashes crashed crashing "
           "bankruptcy bankrupt fraud tank tanks tanked tanking nosedive nosedives delisted delisting"),
    (-2.0, "slump slumps slumped tumble tumbles tumbled downgrade downgrades downgraded miss misses missed "
           "underperform underperforms underperformed bearish selloff overvalued sink sinks sank layoff layoffs"),
    (-1.3, "fall falls fell falling drop drops dropped slide slides slid decline declines declined slip slips "
           "slipped downtrend bear bears lawsuit lawsuits probe recall recalls underweight halted bagholder "
           "bagholders bagholding dilution"),
    # Ordinary finance terms that VADER reads as emotional
    (0.0, "share shares interest gross crude energy security securities trust fine vice"),
]

# Phrases whose meaning is lost word by word, joined into one token
_PHRASES: dict[str, tuple[str, float]] = {
    r"(?:record|all[- ]time|52[- ]week|new) highs?": ("phrasehigh", 2.0),
    r"(?:record|all[- ]time|52[- ]week|new) lows?": ("phraselow", -2.0),
    r"(?:raises?|raised|raising|boosts?|boosted|lifts?|lifted|hikes?|hiked) (?:\w+ ){0,3}?(?:guidance|outlook|forecast|target|dividend)":
        ("phraseraise", 2.0),
    r"(?:cuts?|cutting|lowers?|lowered|slashe[sd]|slash|trims?|trimmed) (?:\w+ ){0,3}?(?:guidance|outlook|forecast|target|dividend)":
        ("phrasecut", -2.0),
    r"(?:to|at|with|as) (?:a )?(?:strong )?buy": ("phrasebuy", 1.5),
    r"(?:to|at|with|as) (?:a )?(?:strong )?sell": ("phrasesell", -1.5),
    r"to the moon": ("phrasemoon", 2.5),
    r"short squeeze": ("phrasesqueeze", 1.5),
    r"sell[- ]off": ("selloff", -2.0),
}

FINANCE_LEXICON: dict[str, float] = {w: value for value, words in _GROUPS for w in words.split()}
FINANCE_LEXICON.update({token: value for token, value in _PHRASES.values()})

_COMPILED = [(re.compile(rf"\b{pattern}\b", re.IGNORECASE), token) for pattern, (token, _) in _PHRASES.items()]


def normalize_phrases(text: str) -> str:
    """Replace known multi-word finance phrases with the single tokens listed in FINANCE_LEXICON."""
    for pattern, token in _COMPILED:
        text = pattern.sub(token, text)
    return text
