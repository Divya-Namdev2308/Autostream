from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def mock_lead_capture(name, email, platform):
    print(f"\nLead captured successfully: {name}, {email}, {platform}")

def load_knowledge():
    with open("knowledge_base.md", encoding="utf-8") as f:
        return f.read()

knowledge = load_knowledge()
docs = knowledge.split("\n")

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(docs)

lead_state = {}

def detect_intent(text):
    t = text.lower()
    if any(w in t for w in ["hi","hello","hey"]):
        return "greeting"
    if any(w in t for w in ["price","plan","cost","feature","refund","support"]):
        return "pricing"
    if any(w in t for w in ["sign up","subscribe","buy","try","ready"]):
        return "high_intent"
    return "general"

def rag_answer(query):
    q_vec = vectorizer.transform([query])
    sim = cosine_similarity(q_vec, X)
    idx = sim.argmax()
    return docs[idx]

def chat():
    print("AutoStream FREE Agent started...\n")
    while True:
        user = input("User: ")

        intent = detect_intent(user)

        if intent == "greeting":
            print("Agent: Hello! How can I help you with AutoStream?")

        elif intent == "pricing":
            print("Agent:", rag_answer(user))

        elif intent == "high_intent":
            print("Agent: Apna Naam bataiye.")
            lead_state["stage"] = "name"

        elif lead_state.get("stage") == "name":
            lead_state["name"] = user
            lead_state["stage"] = "email"
            print("Agent: Apna Email bataiye.")

        elif lead_state.get("stage") == "email":
            lead_state["email"] = user
            lead_state["stage"] = "platform"
            print("Agent: Aap kaunsa platform use karte ho?")

        elif lead_state.get("stage") == "platform":
            lead_state["platform"] = user
            mock_lead_capture(lead_state["name"], lead_state["email"], lead_state["platform"])
            lead_state.clear()

        else:
            print("Agent: Please thoda clear bataiye.")

if __name__ == "__main__":
    chat()
