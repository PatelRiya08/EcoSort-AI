
# ==========================================================
# ECOSORT AI - LOCAL CHATBOT KNOWLEDGE BASE
# No API key or internet-based AI required
# ==========================================================

KNOWLEDGE_BASE = {
    "battery": {
        "keywords": ["battery", "cell", "power bank"],
        "answer": """
🔋 **Battery E-Waste**

Batteries may contain chemicals and metals that need
special handling.

• Keep batteries away from heat and water.
• Do not put batteries in regular household waste.
• Do not open, crush or burn batteries.
• Give them to an authorised battery collection
  or recycling centre.
"""
    },

    "cable": {
        "keywords": ["cable", "wire", "charger", "usb"],
        "answer": """
🔌 **Cable E-Waste**

Old cables contain materials such as copper and plastic.

• Collect unwanted cables separately.
• Avoid burning cables to recover copper.
• Send them to an authorised e-waste recycler.
"""
    },

    "keyboard": {
        "keywords": ["keyboard", "key board"],
        "answer": """
⌨️ **Keyboard E-Waste**

Keyboards contain plastic, electronic circuits
and metal components.

• Do not throw them into regular waste.
• Keep them dry.
• Send them to an authorised e-waste recycler.
"""
    },

    "laptop": {
        "keywords": ["laptop", "notebook computer"],
        "answer": """
💻 **Laptop E-Waste**

Laptops contain reusable components and electronic
materials.

• Back up your important data.
• Sign out of accounts and erase personal data
  before handing it over.
• Keep the battery intact.
• Use an authorised e-waste recycler.
"""
    },

    "mobile": {
        "keywords": ["mobile", "phone", "smartphone"],
        "answer": """
📱 **Mobile Phone E-Waste**

Old phones contain valuable recyclable materials.

• Back up your data.
• Sign out of accounts and factory reset the phone.
• Remove personal SIM and memory cards.
• Hand it over to an authorised collection centre.
"""
    },

    "mouse": {
        "keywords": ["mouse", "computer mouse"],
        "answer": """
🖱️ **Computer Mouse E-Waste**

Computer mice contain plastic, circuits and
electronic components.

• Collect old mice separately.
• Do not burn or dismantle them.
• Send them to an authorised recycler.
"""
    },

    "pcb": {
        "keywords": ["pcb", "circuit board", "motherboard"],
        "answer": """
🔧 **PCB E-Waste**

Printed Circuit Boards contain metals and
electronic components.

• Do not burn circuit boards.
• Avoid dismantling them yourself.
• Send them to an authorised e-waste recycler.
"""
    },

    "recycling": {
        "keywords": ["recycling", "recycle", "recycler"],
        "answer": """
♻️ **E-Waste Recycling**

E-waste recycling helps recover useful materials
and reduces environmental pollution.

1. Identify the electronic waste.
2. Keep it separate from household waste.
3. Find an authorised e-waste collection centre.
4. Hand it over for responsible recycling.
"""
    },

    "environment": {
        "keywords": ["environment", "pollution", "earth", "nature"],
        "answer": """
🌍 **E-Waste and the Environment**

Improper e-waste disposal can release harmful
substances into the environment.

Responsible recycling helps:
• Recover valuable materials.
• Reduce landfill waste.
• Conserve natural resources.
• Support a cleaner environment.
"""
    },

    "about": {
        "keywords": ["ecosort", "what can you do", "your features"],
        "answer": """
🤖 **Welcome to EcoSort AI!**

I am your local e-waste assistant.

I can help you with:
• Seven e-waste categories.
• Recycling guidance.
• Safe disposal information.
• Environmental awareness.

Ask me anything about e-waste!
"""
    }
}


def get_chatbot_response(user_message):
    """Find the best matching answer in the local knowledge base."""

    message = user_message.lower().strip()

    if not message:
        return "Please enter a question."

    best_answer = None
    best_score = 0

    for topic, details in KNOWLEDGE_BASE.items():
        score = 0

        for keyword in details["keywords"]:
            if keyword in message:
                score += len(keyword.split())

        if score > best_score:
            best_score = score
            best_answer = details["answer"]

    if best_answer:
        return best_answer

    return """
🤖 **I'm still learning!**

I don't have an answer for that question yet.

Try asking me about:
• Batteries
• Cables
• Keyboards
• Laptops
• Mobile phones
• Computer mice
• Circuit boards
• E-waste recycling
• Environmental impact
"""
