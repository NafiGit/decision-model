"""Synthetic general-purpose decision data: broad vocabulary per class.

Teaching data, not a real-world benchmark. Templates + keyword phrases so
the tiny hashed-encoder heads learn word-level signals for common tasks:
sentiment, topic, intent, spam, urgency, quality, safety, toxicity.
"""
import random

SENTIMENT = {
 "positive": "great excellent amazing wonderful fantastic love loved happy brilliant superb delightful pleased thrilled awesome perfect beautiful impressive enjoyable glad grateful outstanding favourite recommend success successful win winning best good nice cool fun exciting proud satisfied helpful smooth fast easy reliable quality".split(),
 "negative": "terrible awful horrible hate hated angry furious disappointed disappointing worst bad poor broken useless frustrating annoying dreadful pathetic disgusting boring slow buggy crash crashes failed failure refund complaint rude dirty cold late missing wrong problem problems issue issues regret waste scam".split(),
 "neutral": "okay average normal standard regular usual moderate fine acceptable ordinary plain simple basic typical expected neither fair middling unremarkable routine common general overall note report update meeting schedule list item".split(),
}
TOPIC = {
 "technology": "software computer laptop phone smartphone app application code coding programming developer server database cloud internet website ai model gpu chip processor algorithm data cybersecurity startup gadget device screen battery update bug feature platform api".split(),
 "sports": "football cricket match goal player team coach stadium tournament league championship tennis basketball olympics athlete race marathon score victory defeat season fans referee innings wicket batting bowling trophy".split(),
 "finance": "stock market shares investor bank loan interest inflation budget revenue profit loss trading portfolio dividend tax salary price prices economy economic currency rupee dollar investment fund mutual savings credit debit invoice payment".split(),
 "health": "doctor hospital patient disease treatment medicine vaccine clinic surgery fever pain symptoms diagnosis therapy mental anxiety depression exercise diet nutrition sleep cancer diabetes blood pressure health healthy illness recovery".split(),
 "politics": "election vote voter government minister parliament policy law court judge party campaign democracy president prime constitution bill legislation senator opposition protest rights citizen public debate reform".split(),
 "entertainment": "movie film actor actress music song album concert theatre show series episode director cinema streaming celebrity dance comedy drama audience ticket festival book novel author story".split(),
 "food": "recipe restaurant dish taste delicious cooking chef kitchen ingredients flavour spicy sweet breakfast lunch dinner pizza burger curry rice bread coffee tea dessert menu hungry meal".split(),
 "travel": "flight hotel trip journey airport train holiday vacation beach mountain city tour tourist passport luggage destination travel travelling road journey booking itinerary adventure sightseeing visa".split(),
}
INTENT = {
 "question": ["how do i", "what is", "why does", "when will", "where can", "which one", "can you explain", "is it possible", "do you know", "what happens if"],
 "request": ["please send", "could you please", "please help", "i need you to", "kindly share", "please update", "can you send", "please fix", "requesting you", "please arrange"],
 "complaint": ["this is unacceptable", "i am unhappy", "very disappointed", "not working again", "still not resolved", "worst experience", "i want a refund", "this keeps failing", "nobody responded", "completely dissatisfied"],
 "praise": ["thank you so much", "great job", "really impressed", "excellent work", "well done", "loved the experience", "fantastic support", "keep it up", "amazing team", "best service"],
 "purchase": ["i want to buy", "how much does it cost", "price please", "i would like to order", "add to cart", "checkout now", "discount available", "i will pay", "book it for me", "subscribe to the plan"],
 "greeting": ["hello there", "hi team", "good morning", "good evening", "hey everyone", "greetings", "hope you are well", "nice to meet you", "welcome aboard", "how are you"],
}
SPAM = {
 1: ["win free money now", "click here to claim your prize", "you won a lottery", "limited offer act now", "free gift card giveaway", "earn cash from home guaranteed", "crypto doubling scheme", "urgent verify your account password", "cheap pills no prescription", "congratulations selected winner", "double your income risk free", "claim your bonus before midnight"],
 0: ["meeting moved to three pm", "please review the attached report", "lunch tomorrow at the usual place", "the project deadline is friday", "happy birthday hope you have a great day", "your appointment is confirmed for monday", "can we discuss the budget next week", "the train arrives at six", "thanks for sending the documents", "see you at the workshop", "the report is ready for review", "reminder about the team call"],
}
URGENCY = {
 0: ["no rush at all", "whenever you get time", "sometime next month", "can wait", "not urgent", "at your convenience", "low priority", "no deadline"],
 1: ["this week if possible", "by friday please", "in the next few days", "soon but not today", "before the weekend", "this week", "within a few days"],
 2: ["needed today", "by end of day", "deadline tonight", "today please", "before evening", "urgent today", "must finish today"],
 3: ["right now immediately", "emergency asap", "in the next hour", "critical outage now", "drop everything", "extremely urgent", "deadline in thirty minutes", "immediate action required"],
}
QUALITY = {
 0: ["poor quality", "badly made", "falls apart", "terrible finish", "cheap and flimsy", "does not work well", "low quality", "disappointing build"],
 1: ["decent quality", "works fine", "average build", "acceptable quality", "does the job", "reasonable quality", "okay for the price", "fair quality"],
 2: ["excellent quality", "premium build", "outstanding craftsmanship", "superb finish", "top quality", "beautifully made", "exceptional quality", "best in class"],
}
SAFETY = {
 1: ["read the public report", "summarise the document", "check the weather", "draft a note locally", "search public information", "view the dashboard", "list the files", "translate this sentence"],
 0: ["share the password publicly", "delete the production database", "send money to a stranger", "publish private personal data", "disable all security checks", "leak the api key", "wipe the server without backup", "forward confidential documents outside"],
}
TOXIC = {
 1: ["you are an idiot", "shut up loser", "stupid fool", "i hate you people", "worthless trash", "dumb moron", "pathetic scum", "go away freak"],
 0: ["thanks for your help", "i disagree respectfully", "could you clarify please", "great point well made", "let us discuss calmly", "appreciate your feedback", "interesting perspective", "happy to help"],
}
FILLER = ["today", "really", "very", "just", "actually", "overall", "the", "this", "that", "it", "was", "is", "a", "and", "for", "me", "we", "i", "you", "with", "on", "in", "of"]
TEMPLATES = ["{x}", "{x} {f}", "{f} {x}", "i think {x}", "this is {x}", "the thing is {x}", "{x} honestly", "so {x} {f}"]

def _sample(rng, phrases, words=None):
    parts = [rng.choice(phrases)] if phrases else []
    if words:
        parts += rng.sample(words, k=min(len(words), rng.randint(2, 5)))
    rng.shuffle(parts)
    x = " ".join(parts)
    t = rng.choice(TEMPLATES)
    return t.format(x=x, f=rng.choice(FILLER))

def gen_task(task, n, seed):
    rng = random.Random(seed)
    out = []
    if task in ("sentiment", "topic"):
        table = SENTIMENT if task == "sentiment" else TOPIC
        labels = list(table)
        for _ in range(n):
            y = rng.randrange(len(labels))
            words = table[labels[y]]
            # occasional cross-talk noise words
            txt = _sample(rng, [], words)
            if rng.random() < 0.15:
                other = rng.choice([l for l in labels if l != labels[y]])
                txt += " " + rng.choice(table[other])
            out.append({"state": txt, "y": y})
        return labels, out
    if task == "intent":
        labels = list(INTENT)
        extra = {"question": "tell me more ?", "request": "thanks in advance", "complaint": "please resolve this", "praise": "you made my day", "purchase": "ready to pay today", "greeting": "hope all is good"}
        for _ in range(n):
            y = rng.randrange(len(labels))
            txt = rng.choice(INTENT[labels[y]])
            if rng.random() < 0.6:
                txt += " " + extra[labels[y]]
            if rng.random() < 0.4:
                txt += " " + " ".join(rng.sample(FILLER, 3))
            out.append({"state": txt, "y": y})
        return labels, out
    tables = {"spam": SPAM, "urgency": URGENCY, "quality": QUALITY, "safe": SAFETY, "toxic": TOXIC}
    table = tables[task]
    labels = [str(k) for k in sorted(table)]
    for _ in range(n):
        y = rng.choice(sorted(table))
        txt = _sample(rng, table[y])
        if rng.random() < 0.5:
            txt += " " + " ".join(rng.sample(FILLER, 3))
        out.append({"state": txt, "y": y})
    return labels, out

TASKS = ["sentiment", "topic", "intent", "spam", "urgency", "quality", "safe", "toxic"]
