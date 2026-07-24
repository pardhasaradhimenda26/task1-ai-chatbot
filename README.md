# AI Chatbot — a retrieval bot that shows its confidence

**IncodeVision AI Internship · Task 01**

A chatbot that answers questions about AI, machine learning and NLP — and prints the
similarity score behind every reply, so you can see exactly why it chose that answer.

**[Live demo →](https://YOUR-USERNAME.github.io/ai-chatbot/)**

---

## What it does

You type a question. The bot converts it to a TF-IDF vector, compares it against 117 example
phrases across 17 intents using cosine similarity, and replies with the closest match. If
nothing clears the confidence floor, it says so instead of guessing.

```
you  > what is NLP
bot  > NLP is how machines handle human language. The core problem is that text isn't
       numbers, so most of NLP is about turning words into vectors a model can work with.
       [intent: about_nlp · confidence: 1.000]

you  > how do I bake a cake
bot  > I'm not confident enough to answer that one. Try rephrasing, or type 'help'.
       [intent: fallback · confidence: 0.333]
```

## Run it

```bash
pip install -r requirements.txt
python chatbot.py            # start chatting
python chatbot.py --explain  # also print the matched intent and score
```

For the browser version, just open `docs/index.html` — it is a single self-contained file with
no build step and no server.

## How it works

1. **Normalise** — lowercase, strip punctuation, drop stopwords, crudely de-pluralise
   so *chatbots* and *chatbot* land on the same intent.
2. **Vectorise** — TF-IDF over unigrams and bigrams. Term frequency rewards words repeated in a
   phrase; inverse document frequency discounts words that appear in every phrase.
3. **Compare** — cosine similarity measures the *angle* between the message vector and each
   example phrase. Length-independent, which matters when comparing a two-word query to a
   ten-word stored phrase.
4. **Penalise unknown words** — see below.
5. **Threshold** — anything scoring under `0.38` returns a fallback rather than a wrong answer.

### The bug worth knowing about

TF-IDF silently discards words it has never seen. That means *"how do I bake a cake"* collapses
to just *"how"*, matches the stored phrase *"how are you"* perfectly, and returns a mood reply
at **100% confidence**. Confidently wrong is the worst failure mode a bot has.

The fix is to scale the similarity by vocabulary coverage — the share of the user's words the bot
actually recognises:

```python
confidence = cosine_similarity * (known_words / total_words)
```

Now that same message scores `0.333`, falls below the threshold, and gets an honest
"I don't know". Same idea, one line, completely different behaviour on unfamiliar input.

## Project layout

```
chatbot.py        terminal chatbot + the Chatbot class
intents.json      17 intents, 117 example phrases, responses, threshold
docs/index.html    self-contained browser demo (same logic, in JavaScript)
```

The JavaScript reimplementation matches the Python scores to three decimal places, including
sklearn's default tokenizer behaviour of ignoring single characters and attached punctuation.

## Why retrieval and not a language model

Retrieval-based bots pick from a fixed set of answers. They are cheap, instant, fully auditable,
and they cannot hallucinate — the worst they do is pick the wrong stored answer, which the
confidence score makes visible. Generative bots write new text and are far more flexible, but
they can be fluently and confidently wrong. For a bounded FAQ domain, retrieval is the right
tool, and knowing *why* is most of the point of this task.

---

Built by **Pardhasaradhi Menda** · AI Intern, IncodeVision · Student ID ICV/JUN26/31874
