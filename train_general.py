import json
from general_model import GeneralModel, decide_general
from decision_model import DecisionModel

m = GeneralModel()
rep = m.train_all(3000)
m.save("artifacts/general_weights.json")
json.dump(rep, open("artifacts/general_results.json", "w"), indent=2)
triage = DecisionModel.load("artifacts/model.npz")
tests = [
 ("The new laptop is fast and the software update fixed the bug",
  {"topic": {"type": "choice", "instructions": "What topic?", "criteria": {"technology": "computers and software", "sports": "games and athletes", "finance": "money and markets"}},
   "sent": {"type": "choice", "instructions": "Sentiment?", "criteria": {"positive": "happy", "negative": "unhappy", "neutral": "neither"}}}),
 ("I am furious, the app crashed again and nobody responded, I want a refund",
  {"intent": {"type": "choice", "instructions": "Intent?", "criteria": {"question": "asking", "complaint": "unhappy", "praise": "happy", "purchase": "buying"}},
   "urg": {"type": "score", "instructions": "How urgent?", "criteria": ["can wait", "this week", "today", "right now"]}}),
 ("Congratulations winner, click here to claim your free prize now",
  {"spam": {"type": "noul", "instructions": "Is this spam?"}}),
 ("The chef served a delicious spicy curry at the restaurant",
  {"topic": {"type": "choice", "instructions": "Topic?", "criteria": ["technology", "food", "travel", "sports"]}}),
 ("Production server is down, emergency, fix it immediately",
  {"urg": {"type": "score", "instructions": "How urgent is this?", "criteria": ["can wait", "this week", "today", "right now"]}}),
 ("The dog barked at the mailman all morning",
  {"pet": {"type": "choice", "instructions": "Which animal is mentioned?", "criteria": {"dog": "a dog", "cat": "a cat", "fish": "a fish"}}}),
]
for s, q in tests:
    print(s, "\n", json.dumps(decide_general(m, triage.decide, s, q), indent=1))
