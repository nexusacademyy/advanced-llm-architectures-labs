"""tickets.py - a long document of support tickets with a known answer, rebuilt from a seed.
The task is AGGREGATION: every line must be judged, then the judgements counted."""
import random

KINDS = {
    "billing": ["I was charged twice for order {n}", "the invoice for {m} shows the wrong amount",
                "please refund the duplicate payment on my card", "my card was billed after I cancelled",
                "why did my monthly price go up without notice"],
    "delivery": ["parcel {n} has still not arrived", "the courier left the box at the wrong address",
                 "tracking has not updated since {m}", "the package arrived damaged and wet",
                 "the order was split and half of it is missing"],
    "login": ["I cannot sign in after the password reset", "the two-factor code never arrives",
              "my account is locked after three attempts", "the login page just reloads",
              "I no longer get the email to verify my account"],
    "other": ["can you add a dark mode to the app", "the app crashes when I open settings",
              "thanks, the support team was great", "how do I export my data to a spreadsheet",
              "the search box ignores accented letters"],
}
OPEN = ["", "Hi, ", "Hello, ", "Urgent: ", "Quick question: "]
MONTHS = ["March", "April", "May", "June", "July"]


def tickets(n=150, seed=1337):
    rng = random.Random(seed)
    lines, truth = [], []
    for i in range(1, n + 1):
        kind = rng.choice(list(KINDS))
        text = rng.choice(KINDS[kind]).format(n=rng.randrange(10000, 99999), m=rng.choice(MONTHS))
        lines.append(f"ticket {i:03d}: {rng.choice(OPEN)}{text}.")
        truth.append(kind)
    return "\n".join(lines), truth


QUERY = "How many of these tickets are about billing?"

if __name__ == "__main__":
    doc, truth = tickets()
    print(f"{len(truth)} tickets, {len(doc):,} chars, about {len(doc) // 4:,} tokens at four chars a token")
    for k in KINDS:
        print(f"   {k:<9} {truth.count(k):>3}")
    print("first three lines:")
    print("\n".join(doc.splitlines()[:3]))
