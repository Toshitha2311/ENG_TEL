import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import time

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Transformer QA Bot",
    page_icon="🤖"
)

# ==========================================
# DATASET
# ==========================================

pairs = [
    ("hello", "హలో"),
    ("hi", "హాయ్"),
    ("good morning", "శుభోదయం"),
    ("good afternoon", "శుభ మధ్యాహ్నం"),
    ("good evening", "శుభ సాయంత్రం"),
    ("good night", "శుభరాత్రి"),
    ("thank you", "ధన్యవాదాలు"),
    ("thanks", "కృతజ్ఞతలు"),
    ("welcome", "స్వాగతం"),
    ("how are you", "నేను బాగున్నాను"),
    ("i am fine", "నేను బాగానే ఉన్నాను"),
    ("what is your name", "నా పేరు ట్రాన్స్ఫార్మర్ చాట్‌బాట్"),
    ("who are you", "I am a Transformer chatbot"),
    ("goodbye", "వీడ్లు"),
    ("bye", "వీడ్లు"),
    ("see you", "కలుద్దాం"),
    ("yes", "అవును"),
    ("no", "కాదు"),
    ("please", "దయచేసి"),
    ("sorry", "క్షమించండి"),
    ("excuse me", "క్షమించండి"),
    ("what is ai", "AI stands for Artificial Intelligence"),
    ("what is machine learning", "Machine Learning is a subset of AI"),
    ("what is deep learning", "Deep Learning uses Neural Networks"),
    ("what is bert", "BERT is an encoder-only Transformer"),
    ("what is gpt", "GPT is a decoder-only Transformer"),
    ("what is neural network", "Neural Networks mimic the human brain"),
    ("what is nlp", "NLP is Natural Language Processing"),
    ("what is computer vision", "Computer Vision enables machines to see"),
    ("who is kavya", "I just can't say who is she"),
    ("translate water", "నీరు"),
    ("translate fire", "అగ్ని"),
    ("translate earth", "భూమి"),
    ("translate sky", "ఆకాశం"),
    ("translate sun", "సూర్యుడు"),
    ("translate moon", "చంద్రుడు"),
    ("translate star", "నక్షత్రం"),
    ("translate tree", "చెట్టు"),
    ("translate flower", "పూవు"),
    ("translate fruit", "పండు"),
    ("translate book", "పుస్తకం"),
    ("translate pen", "పెన్ను"),
    ("translate house", "ఇల్లు"),
    ("translate car", "కారు"),
    ("translate food", "ఆహారం"),
    ("translate love", "ప్రేమ"),
    ("translate peace", "శాంతి"),
    ("translate happiness", "సుఖం"),
    ("translate knowledge", "జ్ఞానం"),
    ("translate time", "సమయం"),
    ("translate life", "జీవితం"),
    ("translate god", "దేవుడు"),
    ("translate friend", "స్నేహితుడు"),
    ("translate family", "కుటుంబం"),
    ("translate mother", "తల్లి"),
    ("translate father", "తండ్రి"),
    ("translate brother", "సోదరుడు"),
    ("translate sister", "సోదరి"),
    ("translate teacher", "గురువు"),
    ("translate student", "విద్యార్థి"),
    ("translate doctor", "వైద్యుడు"),
    ("translate engineer", "ఇంజనీర్")
]

# ==========================================
# TRAIN MODEL ONLY ONCE
# ==========================================

@st.cache_resource
def load_model():

    PAD = "<pad>"
    SOS = "<sos>"
    EOS = "<eos>"

    src_words = {PAD}
    tgt_words = {PAD, SOS, EOS}

    for q, a in pairs:
        src_words.update(q.lower().split())
        tgt_words.update(a.split())

    src_vocab = {w: i for i, w in enumerate(src_words)}
    tgt_vocab = {w: i for i, w in enumerate(tgt_words)}

    tgt_inv = {i: w for w, i in tgt_vocab.items()}

    MAX_LEN = 25

    def encode_src(text):
        ids = [src_vocab.get(w, 0) for w in text.lower().split()]
        ids += [0] * (MAX_LEN - len(ids))
        return ids[:MAX_LEN]

    def encode_tgt(text):
        ids = [tgt_vocab[SOS]]
        ids.extend([tgt_vocab[w] for w in text.split() if w in tgt_vocab])
        ids.append(tgt_vocab[EOS])

        ids += [tgt_vocab[PAD]] * (MAX_LEN - len(ids))
        return ids[:MAX_LEN]

    src_data = torch.tensor(
        [encode_src(q) for q, a in pairs]
    )

    tgt_data = torch.tensor(
        [encode_tgt(a) for q, a in pairs]
    )

    class Translator(nn.Module):
        def __init__(self, src_size, tgt_size, d_model=64):
            super().__init__()

            self.src_emb = nn.Embedding(src_size, d_model)
            self.tgt_emb = nn.Embedding(tgt_size, d_model)

            self.transformer = nn.Transformer(
                d_model=d_model,
                nhead=4,
                num_encoder_layers=2,
                num_decoder_layers=2,
                batch_first=True
            )

            self.fc = nn.Linear(d_model, tgt_size)

        def forward(self, src, tgt):
            src = self.src_emb(src)
            tgt = self.tgt_emb(tgt)

            out = self.transformer(src, tgt)

            return self.fc(out)

    model = Translator(
        len(src_vocab),
        len(tgt_vocab)
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=tgt_vocab[PAD]
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    for epoch in range(300):

        optimizer.zero_grad()

        decoder_in = tgt_data[:, :-1]
        target_out = tgt_data[:, 1:]

        output = model(src_data, decoder_in)

        loss = criterion(
            output.reshape(-1, len(tgt_vocab)),
            target_out.reshape(-1)
        )

        loss.backward()
        optimizer.step()

    qa_lookup = {
        q.lower(): a for q, a in pairs
    }

    return model, qa_lookup

# Load once
model, qa_lookup = load_model()

# ==========================================
# CHATBOT
# ==========================================

def transformer_answer(question):

    q = question.lower().strip()

    if q in qa_lookup:
        return qa_lookup[q]

    for key in qa_lookup:
        if key in q:
            return qa_lookup[key]

    return (
        "Sorry, I don't know the answer. "
        "Try asking about AI, GPT, BERT or greetings."
    )

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("### 🤖 Transformer Bot")
    st.markdown("English to Telugu Translator")
    st.markdown("---")
    
    st.markdown("**📝 Translation Examples:**")
    st.markdown("- hello → హలో")
    st.markdown("- water → నీరు")
    st.markdown("- sun → సూర్యుడు")
    st.markdown("- mother → తల్లి")
    
    st.markdown("---")
    st.markdown("**🤖 AI Questions:**")
    st.markdown("- what is ai")
    st.markdown("- what is gpt")
    st.markdown("- what is bert")

# ==========================================
# MAIN UI
# ==========================================

st.title("🤖 Welcome to Translator")

st.markdown("Ask me questions about AI, translate English to Telugu, or just say hello!")

st.info("💡 Tip: Try typing 'translate [word]' to translate English to Telugu")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Clear chat button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.write(msg["content"])

prompt = st.chat_input(
    "Ask your question..."
)

if prompt:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):
        st.write(prompt)

    # Show typing indicator
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            time.sleep(0.5)
            answer = transformer_answer(prompt)
        st.write(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )