"""
AI Chatbot - Task 1, IncodeVision AI internship.

A retrieval-based chatbot. It scores the user's message against every example
phrase in intents.json using TF-IDF and cosine similarity, then replies with
the best-matching intent - or admits it doesn't know when nothing clears the
confidence threshold.

Run:  python chatbot.py
      python chatbot.py --explain     (show the match score for every reply)
"""

import argparse
import json
import random
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent

STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "do",
    "does", "did", "of", "to", "in", "on", "for", "and", "or", "it", "its",
    "this", "that", "i", "me", "my", "you", "your", "please", "can", "could",
}


def normalise(text: str) -> str:
    """Lowercase, strip punctuation, drop stopwords, and crudely de-pluralise.

    The stemming here is deliberately naive - 'chatbots' and 'chatbot' should
    hit the same intent, and that is most of the value for a bot this size.
    """
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    words = []
    for word in text.split():
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return " ".join(words) or text.strip()


class Chatbot:
    def __init__(self, knowledge_base: Path = ROOT / "intents.json"):
        data = json.loads(knowledge_base.read_text(encoding="utf-8"))
        self.threshold = data["confidence_threshold"]
        self.fallback = data["fallback"]
        self.intents = data["intents"]

        self.corpus, self.owners = [], []
        for index, intent in enumerate(self.intents):
            for pattern in intent["patterns"]:
                self.corpus.append(normalise(pattern))
                self.owners.append(index)

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(self.corpus)

    def coverage(self, message: str) -> float:
        """Share of the user's words that exist in the trained vocabulary.

        Without this, TF-IDF silently drops every unknown word: "how do I bake
        a cake" collapses to "how", matches "how are you" perfectly and scores
        1.0. Scaling by coverage makes unfamiliar vocabulary count against the
        match instead of disappearing.
        """
        words = normalise(message).split()
        if not words:
            return 0.0
        known = sum(1 for word in words if word in self.vectorizer.vocabulary_)
        return known / len(words)

    def match(self, message: str):
        """Return (intent_or_None, confidence, matched_example_phrase)."""
        vector = self.vectorizer.transform([normalise(message)])
        scores = cosine_similarity(vector, self.matrix)[0]
        best = int(scores.argmax())
        confidence = float(scores[best]) * self.coverage(message)

        if confidence < self.threshold:
            return None, confidence, self.corpus[best]
        return self.intents[self.owners[best]], confidence, self.corpus[best]

    def reply(self, message: str):
        intent, confidence, _ = self.match(message)
        if intent is None:
            return random.choice(self.fallback), "fallback", confidence
        return random.choice(intent["responses"]), intent["tag"], confidence

    @property
    def size(self) -> int:
        return len(self.corpus)


BANNER = """
  AI Chatbot  ·  IncodeVision Task 1
  {n} example phrases across {t} intents · confidence threshold {c:.2f}
  Type 'help' for topics, 'bye' to exit.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Rule-based AI chatbot")
    parser.add_argument(
        "--explain",
        action="store_true",
        help="print the matched intent and confidence with every reply",
    )
    args = parser.parse_args()

    bot = Chatbot()
    print(BANNER.format(n=bot.size, t=len(bot.intents), c=bot.threshold))

    while True:
        try:
            message = input("you  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbot  > Bye.")
            break

        if not message:
            continue

        answer, tag, confidence = bot.reply(message)
        print(f"bot  > {answer}")
        if args.explain:
            print(f"       [intent: {tag} · confidence: {confidence:.3f}]")
        print()

        if tag == "goodbye":
            break


if __name__ == "__main__":
    main()
