import torch, math, re
import torch.nn.functional as F
import torch.nn as nn
from transformer_model import TransformerChatModel, generate_square_subsequent_mask
from train import Vocab, load_data

def sample_topk(probs, k=10, temperature=0.8):
    probs = F.softmax(probs/temperature, dim=-1)
    topk_p, topk_i = torch.topk(probs, k)
    topk_p = topk_p / topk_p.sum()
    return topk_i[torch.multinomial(topk_p, 1)].item()

def preprocess(t): return re.sub(r"\s+", " ", re.sub(r"([,.!?])", r" \\1 ", t)).lower().strip()

def generate(model, vocab, sentence, device, max_len=30):
    sentence = preprocess(sentence)
    src = torch.tensor([vocab.encode(sentence)], device=device)
    tgt = torch.tensor([[vocab.word2idx["<sos>"]]], device=device)

    with torch.no_grad():
        memory = model.encoder(model.pos_encoder(model.embedding(src) * math.sqrt(model.d_model)))
        for step in range(max_len):
            tgt_emb = model.pos_encoder(model.embedding(tgt) * math.sqrt(model.d_model))
            mask = generate_square_subsequent_mask(tgt.size(1)).to(device)
            logits = model.decoder(tgt_emb, memory, tgt_mask=mask)
            logits = model.fc_out(logits)[0, -1]

            next_id = sample_topk(logits, k=10, temperature=0.8)
            if step < 2 and next_id == vocab.word2idx["<eos>"]:
                continue
            tgt = torch.cat([tgt, torch.tensor([[next_id]], device=device)], 1)
            if next_id == vocab.word2idx["<eos>"]:
                break
    return vocab.decode(tgt[0,1:].tolist())

def chat():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = load_data(); vocab = Vocab(pairs)

    model = TransformerChatModel(len(vocab.word2idx)).to(device)
    model.load_state_dict(torch.load("chat_transformer_best.pth",
                                     map_location=device, weights_only=True))
    model.eval()

    print("Zibo's Transformer Chatbot. Type '/stop' to quit.")
    while True:
        inp = input("You: ").strip()
        if inp.lower() == "/stop": print("AI: Goodbye!"); break
        if not inp: print("AI: ...?"); continue
        print("AI:", generate(model, vocab, inp, device))

if __name__ == "__main__":
    chat()
