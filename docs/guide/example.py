"""The example data of the guide. `python example.py` writes it to text files."""
import random

said = [
    "turn on the light",
    "turn off the kitchen light",
    "open the front door",
    "close the back door",
    "set the timer to ten minutes",
    "play some music in the kitchen",
    "what is the weather today",
    "lock the front door",
]
ann = [
    "turn on the light please",
    "turn off the kitchen light",
    "open the front door",
    "close the black door",
    "set the timer to ten minutes",
    "play sum music in the kitchen",
    "what is the weather today",
    "lock the front door",
]
bob = [
    "turn on a light",
    "turn of the kitchen light",
    "open the front door",
    "close the back door",
    "set a timer to ten minutes",
    "play some music in kitchen",
    "what is the weather to day",
    "lock the front door",
]
cleo = [
    "turn the light",
    "turn off the chicken light",
    "open the font door",
    "close the back door",
    "set the timer to tin minutes",
    "play some music in the kitchen",
    "what is weather today",
    "look the front door",
]


sounds_like = {
    "open": "often", "close": "clothes", "lock": "look", "check": "deck", "clean": "green", "paint": "faint",
    "front": "font", "back": "black", "kitchen": "chicken", "garage": "carriage", "garden": "pardon", "cellar": "seller",
    "door": "floor", "window": "widow", "gate": "late", "light": "night", "heater": "cheetah", "camera": "cannon",
    "now": "no", "today": "to day", "tonight": "to night", "tomorrow": "to borrow", "ten": "tin", "noon": "moon",
}


def commands(count, seed=0):
    """`count` invented voice commands."""
    rng = random.Random(seed)
    verbs = ["open", "close", "lock", "check", "clean", "paint"]
    places = ["front", "back", "kitchen", "garage", "garden", "cellar"]
    things = ["door", "window", "gate", "light", "heater", "camera"]
    times = ["now", "today", "tonight", "tomorrow", "at noon", "at ten"]
    return [" ".join([rng.choice(verbs), "the", rng.choice(places), rng.choice(things), rng.choice(times)]) for _ in range(count)]


def mishear(texts, rate, seed):
    """An invented recogniser: it hears each word as a similar one with the probability `rate`."""
    rng = random.Random(seed)
    return [" ".join(sounds_like.get(word, "a") if rng.random() < rate else word for word in text.split()) for text in texts]


if __name__ == "__main__":
    for name, lines in {"said": said, "ann": ann, "bob": bob, "cleo": cleo}.items():
        with open(f"{name}.txt", "w", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")
    print("said.txt, ann.txt, bob.txt and cleo.txt are ready")
