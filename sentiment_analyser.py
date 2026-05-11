"""
Sentiment Analyser
==================
A lexicon-based sentiment analysis tool using the AFINN word list.
Analyses text and returns sentiment scores, keywords, and visualisations.

Author: [Your Name]
"""

import re
import json
from collections import Counter


# AFINN-111 lexicon (subset) — maps words to sentiment scores (-5 to +5)
AFINN = {
    "abandon": -2, "abhor": -3, "abominable": -3, "abuse": -3, "ache": -2,
    "adverse": -2, "afraid": -2, "aggravate": -2, "aggression": -2, "agony": -3,
    "alarm": -2, "anger": -2, "angry": -2, "anguish": -3, "annoy": -2,
    "annoyance": -2, "annoyed": -2, "annoying": -2, "anxiety": -2, "anxious": -2,
    "appalling": -3, "awful": -3, "bad": -2, "bizarre": -1, "bleak": -2,
    "boring": -2, "broken": -2, "brutal": -3, "burden": -2, "catastrophe": -3,
    "chaos": -2, "cheat": -3, "clumsy": -2, "conflict": -2, "confuse": -2,
    "confused": -2, "confusing": -2, "corruption": -3, "costly": -2, "crazy": -2,
    "crime": -3, "cruel": -3, "cruelty": -3, "damage": -2, "dangerous": -2,
    "dead": -2, "death": -2, "decay": -2, "deceit": -3, "defeat": -2,
    "depressing": -2, "depressed": -2, "despair": -3, "desperate": -3,
    "destroy": -2, "disaster": -3, "disgust": -3, "disgusting": -3,
    "dishonest": -3, "dreadful": -3, "dull": -1, "failure": -2, "fake": -2,
    "fear": -2, "flawed": -2, "foolish": -2, "fraud": -3, "frustrated": -2,
    "frustrating": -2, "frustration": -2, "grief": -3, "guilt": -2, "harm": -2,
    "harmful": -2, "hate": -3, "hateful": -3, "hatred": -3, "horrible": -3,
    "horrifying": -3, "horror": -3, "hostile": -2, "hurt": -2, "ill": -1,
    "inadequate": -2, "incompetent": -2, "inferior": -2, "insane": -2,
    "insult": -2, "irresponsible": -2, "jealous": -2, "lazy": -1, "lie": -2,
    "loathe": -3, "lonely": -2, "loss": -2, "mediocre": -2, "miserable": -3,
    "nasty": -3, "neglect": -2, "terrible": -3, "nervous": -2, "nightmare": -3,
    "offensive": -2, "overwhelmed": -2, "pain": -2, "panic": -2, "pathetic": -2,
    "poor": -2, "punish": -2, "rage": -3, "reckless": -2, "regret": -2,
    "reject": -2, "resentment": -2, "rude": -2, "sad": -2, "sadness": -2,
    "scary": -2, "selfish": -2, "shame": -2, "shocking": -2, "slow": -1,
    "sorrow": -2, "struggle": -2, "stupid": -3, "suffer": -2, "suffering": -3,
    "threat": -2, "toxic": -3, "tragedy": -3, "ugly": -2, "unfair": -2,
    "unfortunate": -2, "unhappy": -2, "upset": -2, "useless": -2, "vile": -3,
    "violent": -3, "waste": -2, "weak": -1, "worst": -3, "worthless": -3,
    "wrong": -2,
    # Positive words
    "excellent": 3, "great": 3, "good": 2, "love": 3, "loved": 3, "lovely": 3,
    "amazing": 3, "awesome": 3, "brilliant": 3, "best": 3, "beautiful": 3,
    "happy": 3, "happiness": 3, "joy": 3, "joyful": 3, "fantastic": 3,
    "wonderful": 3, "superb": 3, "extraordinary": 3, "outstanding": 3,
    "perfect": 3, "impressive": 3, "magnificent": 3, "marvelous": 3,
    "exceptional": 3, "phenomenal": 3, "spectacular": 3, "terrific": 3,
    "triumph": 3, "fun": 2, "easy": 1, "nice": 2, "pleasant": 2, "positive": 2,
    "delight": 3, "delightful": 3, "enjoy": 2, "enjoyable": 3, "enthusiastic": 2,
    "exciting": 3, "celebrate": 2, "cheerful": 2, "comfortable": 2, "creative": 2,
    "elegant": 2, "fair": 1, "friendly": 2, "generous": 2, "gentle": 2,
    "helpful": 2, "honest": 2, "hope": 2, "hopeful": 2, "inspiring": 2,
    "kind": 2, "motivated": 2, "optimistic": 2, "peaceful": 2, "pretty": 2,
    "productive": 2, "proud": 2, "reliable": 2, "remarkable": 2, "rewarding": 2,
    "safe": 1, "smart": 2, "special": 2, "success": 2, "successful": 3,
    "thankful": 2, "uplifting": 2, "vibrant": 2, "worthy": 2, "like": 1,
    "liked": 2, "better": 2, "glad": 2, "pleased": 2, "praise": 2,
    "effective": 2, "efficient": 2, "clear": 1, "clean": 1, "innovative": 2,
}


def tokenise(text: str) -> list[str]:
    """Lowercase and split text into word tokens."""
    return re.findall(r"\b[a-z']+\b", text.lower())


def analyse(text: str) -> dict:
    """
    Analyse the sentiment of a given text.

    Returns a dictionary with:
        - score: normalised sentiment score (-1.0 to +1.0)
        - label: 'Positive', 'Negative', or 'Neutral'
        - raw_score: sum of AFINN scores for matched words
        - word_count: total words in text
        - positive_words: list of positive keywords found
        - negative_words: list of negative keywords found
        - breakdown: per-word scores for matched words
    """
    tokens = tokenise(text)
    word_count = len(text.split())

    raw_score = 0
    positive_words = []
    negative_words = []
    breakdown = {}

    for token in tokens:
        score = AFINN.get(token)
        if score is not None:
            raw_score += score
            breakdown[token] = score
            if score > 0 and token not in positive_words:
                positive_words.append(token)
            elif score < 0 and token not in negative_words:
                negative_words.append(token)

    # Normalise score to [-1, 1]
    max_possible = len(tokens) * 3 if tokens else 1
    normalised = max(min(raw_score / max_possible, 1.0), -1.0)

    # Label thresholds
    if normalised > 0.05:
        label = "Positive"
    elif normalised < -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    confidence = min(99, round(abs(normalised) * 100 + 40))

    return {
        "score": round(normalised, 4),
        "label": label,
        "confidence": confidence,
        "raw_score": raw_score,
        "word_count": word_count,
        "positive_words": positive_words,
        "negative_words": negative_words,
        "breakdown": breakdown,
    }


def analyse_multiple(texts: list[str]) -> list[dict]:
    """Analyse a list of texts and return results for each."""
    return [{"text": t[:80] + "..." if len(t) > 80 else t, **analyse(t)} for t in texts]


def print_result(result: dict, text: str = "") -> None:
    """Pretty-print the analysis result to the terminal."""
    bar_width = 40
    score = result["score"]
    filled = int((score + 1) / 2 * bar_width)

    print("\n" + "=" * 50)
    if text:
        preview = text[:70] + "..." if len(text) > 70 else text
        print(f"Text: \"{preview}\"")
    print(f"Label:          {result['label']}")
    print(f"Score:          {result['score']:+.4f}  (range: -1.0 to +1.0)")
    print(f"Confidence:     {result['confidence']}%")
    print(f"Raw AFINN:      {result['raw_score']}")
    print(f"Word count:     {result['word_count']}")
    print(f"Positive words: {', '.join(result['positive_words']) or 'none'}")
    print(f"Negative words: {', '.join(result['negative_words']) or 'none'}")

    bar = "[" + "+" * filled + "-" * (bar_width - filled) + "]"
    print(f"Sentiment:      {bar}  {result['score']:+.2f}")
    print("=" * 50)


if __name__ == "__main__":
    # Demo examples
    examples = [
        "This product is absolutely brilliant! I love how easy and enjoyable it is to use.",
        "Terrible experience. The product broke after two days and customer support was useless.",
        "The design looks beautiful but the performance is frustratingly slow. Decent overall.",
    ]

    print("SENTIMENT ANALYSER — Demo")
    for text in examples:
        result = analyse(text)
        print_result(result, text)
