import torch, random
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from transformer_model import TransformerChatModel, generate_square_subsequent_mask

def load_data():
    with open("corpus.txt", encoding="utf-8") as f:
        pairs = [l.strip().split("=>") for l in f if "=>" in l]
    return [(q.strip(), a.strip()) for q, a in pairs]

class Vocab:
    def __init__(self, pairs):
        self.word2idx = {"<pad>":0, "<sos>":1, "<eos>":2}
        self.idx2word = {0:"<pad>", 1:"<sos>", 2:"<eos>"}
        idx = 3
        for q, a in pairs:
            for w in (q + " " + a).split():
                if w not in self.word2idx:
                    self.word2idx[w] = idx
                    self.idx2word[idx] = w
                    idx += 1
    def encode(self, s): return [self.word2idx.get(w,0) for w in s.split()] + [2]
    def decode(self, ids):
        words = []
        for i in ids:
            if i == self.word2idx["<eos>"]:
                break
            words.append(self.idx2word.get(i, "<unk>"))
        return " ".join(words)


def pad_batch(batch, vocab, device):
    src = [torch.tensor(vocab.encode(q), device=device) for q, _ in batch]
    tgt = [torch.tensor([1]+vocab.encode(a), device=device) for _, a in batch]
    return (pad_sequence(src, True, vocab.word2idx["<pad>"]),
            pad_sequence(tgt, True, vocab.word2idx["<pad>"]))

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = load_data(); vocab = Vocab(pairs)

    model = TransformerChatModel(len(vocab.word2idx)).to(device)
    opt = optim.Adam(model.parameters(), lr=5e-4)
    loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.word2idx["<pad>"])

    best = 1e9; bs = 32; epochs = 40
    for ep in range(epochs):
        random.shuffle(pairs); total = 0
        model.train()
        for i in range(0, len(pairs), bs):
            batch = pairs[i:i+bs]
            src, tgt = pad_batch(batch, vocab, device)
            out = model(src, tgt[:,:-1],
                        generate_square_subsequent_mask(tgt.size(1)-1).to(device))
            loss = loss_fn(out.reshape(-1, out.size(-1)), tgt[:,1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        avg = total / (len(pairs)//bs)
        print(f"Epoch {ep+1}/{epochs}  Loss {avg:.4f}")
        if avg < best:
            best = avg
            torch.save(model.state_dict(), "chat_transformer_best.pth")
            torch.save(vocab.word2idx, "vocab.pth")
            print("  Best model saved.")

if __name__ == "__main__":
    train()
