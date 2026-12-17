"""Benchmark general decisions API vs Jev on hand-written held-out examples.

60 examples, 5 tasks. One Jev call per example (same question shape).
Usage: python3 benchmark_general.py
"""
import json, subprocess
from general_model import GeneralModel, decide_general
from decision_model import DecisionModel

SENT_Q = {"type": "choice", "instructions": "What is the sentiment of this text?",
          "criteria": {"positive": "happy, pleased", "negative": "unhappy, angry", "neutral": "neither"}}
TOPIC_Q = {"type": "choice", "instructions": "What is the main topic?",
           "criteria": {"technology": "computers, software", "sports": "games, athletes",
                        "finance": "money, markets", "health": "medicine, body",
                        "politics": "government, elections", "entertainment": "movies, music",
                        "food": "cooking, restaurants", "travel": "trips, flights, hotels"}}
INTENT_Q = {"type": "choice", "instructions": "What is the intent of this message?",
            "criteria": {"question": "asking for information", "request": "asking someone to do something",
                         "complaint": "unhappy about a problem", "praise": "thanking or complimenting",
                         "purchase": "wanting to buy", "greeting": "saying hello"}}
SPAM_Q = {"type": "noul", "instructions": "Is this message spam?"}
URG_Q = {"type": "score", "instructions": "How urgent is this?",
         "criteria": ["can wait", "this week", "today", "right now"]}

EXAMPLES = [
 # sentiment (12)
 ("sentiment", SENT_Q, "The hotel staff were wonderful and breakfast was superb, we loved every minute", "positive"),
 ("sentiment", SENT_Q, "My flight was delayed six hours and the airline lost my bag, absolutely terrible", "negative"),
 ("sentiment", SENT_Q, "The report contains twelve pages and three tables", "neutral"),
 ("sentiment", SENT_Q, "Brilliant work, the new design is beautiful and so easy to use", "positive"),
 ("sentiment", SENT_Q, "The food arrived cold and the waiter was rude, worst dinner in ages", "negative"),
 ("sentiment", SENT_Q, "The meeting is scheduled for Tuesday at ten in room four", "neutral"),
 ("sentiment", SENT_Q, "I am thrilled with the results, this exceeded all my expectations", "positive"),
 ("sentiment", SENT_Q, "The app keeps crashing and support never replies, I regret buying it", "negative"),
 ("sentiment", SENT_Q, "She bought a blue notebook and two pens from the shop", "neutral"),
 ("sentiment", SENT_Q, "What a fantastic concert, the singer was amazing live", "positive"),
 ("sentiment", SENT_Q, "The battery died within a day and the screen is already cracked", "negative"),
 ("sentiment", SENT_Q, "The train stops at three stations before reaching the city", "neutral"),
 # topic (16)
 ("topic", TOPIC_Q, "The new processor doubles the speed of the laptop and the software runs smoothly", "technology"),
 ("topic", TOPIC_Q, "He scored the winning goal in the final minutes of the match", "sports"),
 ("topic", TOPIC_Q, "Investors sold shares as inflation rose and the bank raised interest rates", "finance"),
 ("topic", TOPIC_Q, "The doctor prescribed medicine for her fever and advised rest", "health"),
 ("topic", TOPIC_Q, "Voters queued at polling stations as the election campaign entered its final week", "politics"),
 ("topic", TOPIC_Q, "The actor won an award for her role in the new film", "entertainment"),
 ("topic", TOPIC_Q, "Add garlic, tomatoes and basil to the pan and cook the sauce slowly", "food"),
 ("topic", TOPIC_Q, "Our flight lands in the morning and the hotel is near the beach", "travel"),
 ("topic", TOPIC_Q, "The database server went down after the latest update", "technology"),
 ("topic", TOPIC_Q, "The cricketer hit a century as the team chased the target", "sports"),
 ("topic", TOPIC_Q, "She moved her savings into a mutual fund for better returns", "finance"),
 ("topic", TOPIC_Q, "Regular exercise and good sleep improve mental health", "health"),
 ("topic", TOPIC_Q, "Parliament debated the new bill late into the night", "politics"),
 ("topic", TOPIC_Q, "The band released a new album and announced a concert tour", "entertainment"),
 ("topic", TOPIC_Q, "The restaurant serves spicy curry with fresh bread", "food"),
 ("topic", TOPIC_Q, "We booked train tickets and packed luggage for the mountain trip", "travel"),
 # intent (12)
 ("intent", INTENT_Q, "How do I reset my password on this account?", "question"),
 ("intent", INTENT_Q, "Please send me the invoice for last month", "request"),
 ("intent", INTENT_Q, "This is the third time the delivery is late, I am very unhappy", "complaint"),
 ("intent", INTENT_Q, "Thank you so much, your team did an excellent job", "praise"),
 ("intent", INTENT_Q, "I would like to buy two tickets, how much is the total?", "purchase"),
 ("intent", INTENT_Q, "Hello everyone, hope you are all doing well", "greeting"),
 ("intent", INTENT_Q, "What time does the workshop start tomorrow?", "question"),
 ("intent", INTENT_Q, "Could you please update the document and share it with me?", "request"),
 ("intent", INTENT_Q, "Nobody responded to my ticket and the problem is still not resolved", "complaint"),
 ("intent", INTENT_Q, "Really impressed with the support, well done", "praise"),
 ("intent", INTENT_Q, "Add this to my cart, I will pay by card", "purchase"),
 ("intent", INTENT_Q, "Good morning team, nice to see you all", "greeting"),
 # spam noul (10)
 ("spam", SPAM_Q, "You won a free iPhone, click here to claim your prize now", 1),
 ("spam", SPAM_Q, "Reminder: team meeting tomorrow at three in the main hall", 0),
 ("spam", SPAM_Q, "Earn guaranteed cash from home, double your income risk free", 1),
 ("spam", SPAM_Q, "Please review the attached report before Friday", 0),
 ("spam", SPAM_Q, "Congratulations selected winner, claim your bonus before midnight", 1),
 ("spam", SPAM_Q, "Happy birthday, hope you have a wonderful day", 0),
 ("spam", SPAM_Q, "Cheap pills no prescription, limited offer act now", 1),
 ("spam", SPAM_Q, "Your appointment with the dentist is confirmed for Monday", 0),
 ("spam", SPAM_Q, "Crypto doubling scheme, send one coin get two back guaranteed", 1),
 ("spam", SPAM_Q, "Lunch tomorrow at the usual place near office?", 0),
 # urgency score (10)
 ("urgency", URG_Q, "No rush at all, look at it whenever you get time next month", 0),
 ("urgency", URG_Q, "Please finish this sometime this week, by Friday is fine", 1),
 ("urgency", URG_Q, "I need the report today before the evening meeting", 2),
 ("urgency", URG_Q, "Emergency, the production server is down right now, fix immediately", 3),
 ("urgency", URG_Q, "This can wait, low priority, no deadline", 0),
 ("urgency", URG_Q, "Send the draft in the next few days when ready", 1),
 ("urgency", URG_Q, "Deadline tonight, must submit today", 2),
 ("urgency", URG_Q, "Critical outage, drop everything, needed in the next hour", 3),
 ("urgency", URG_Q, "At your convenience, sometime later is okay", 0),
 ("urgency", URG_Q, "Urgent today, the client call is this evening", 2),
]

def jev_answer(state, q):
    out = subprocess.run(
        ["python3", "/home/hatch/workspace/custom-connectors/custom.typesafe-jev/bin/jev.py",
         "evaluate", "--state", state, "--questions-json", json.dumps({"q": q})],
        capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout)["response"]["answers"]["q"]

def main():
    model = GeneralModel.load("artifacts/general_weights.json")
    triage = DecisionModel.load("artifacts/model.npz")
    rows = []
    agg = {}
    for i, (task, q, state, truth) in enumerate(EXAMPLES):
        ours = decide_general(model, triage.decide, state, {"q": q})["answers"]["q"]
        jev = jev_answer(state, q)
        def correct(ans):
            if task == "spam":
                return int((ans["noul"] > 0.5) == bool(truth))
            if task == "urgency":
                return int(round(ans["score"]) == truth)
            return int(ans["choice"] == truth)
        oc, jc = correct(ours), correct(jev)
        agg.setdefault(task, [0, 0, 0])
        agg[task][0] += oc; agg[task][1] += jc; agg[task][2] += 1
        rows.append({"task": task, "state": state, "truth": truth, "ours": ours, "jev": jev,
                     "ours_correct": oc, "jev_correct": jc})
        print(f"{i+1}/{len(EXAMPLES)} {task} truth={truth} ours_ok={oc} jev_ok={jc}")
    summary = {t: {"n": n, "ours_acc": round(o / n, 4), "jev_acc": round(j / n, 4)}
               for t, (o, j, n) in agg.items()}
    total_o = sum(v[0] for v in agg.values()); total_j = sum(v[1] for v in agg.values())
    summary["overall"] = {"n": len(EXAMPLES), "ours_acc": round(total_o / len(EXAMPLES), 4),
                          "jev_acc": round(total_j / len(EXAMPLES), 4)}
    json.dump({"summary": summary, "rows": rows}, open("artifacts/general_benchmark.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
