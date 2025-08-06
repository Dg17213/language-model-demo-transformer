import torch, random, time, os
import torch.nn as nn
from sklearn.metrics import precision_score, recall_score, f1_score
from torch.nn.utils.rnn import pad_sequence
from tabulate import tabulate
from transformer_model import TransformerChatModel, generate_square_subsequent_mask
from train import Vocab, load_data

def pad_batch(batch, vocab, device):
    src = [torch.tensor(vocab.encode(q), device=device) for q, _ in batch]
    tgt = [torch.tensor([1] + vocab.encode(a), device=device) for _, a in batch]
    return (
        pad_sequence(src, True, vocab.word2idx["<pad>"]),
        pad_sequence(tgt, True, vocab.word2idx["<pad>"])
    )

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = load_data()
    vocab = Vocab(pairs)

    test_size = max(1, int(len(pairs) * 0.1))
##    random.seed(42)
    test_pairs = random.sample(pairs, test_size)

    model = TransformerChatModel(len(vocab.word2idx)).to(device)
    model.load_state_dict(torch.load("chat_transformer_best.pth", map_location=device))
    model.eval()

    loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.word2idx["<pad>"])
    y_true, y_pred, total_loss = [], [], 0.0
    start = time.time()

    with torch.no_grad():
        for q, a in test_pairs:
            src, tgt = pad_batch([(q, a)], vocab, device)
            out = model(src, tgt[:, :-1], generate_square_subsequent_mask(tgt.size(1) - 1).to(device))
            loss = loss_fn(out.reshape(-1, out.size(-1)), tgt[:, 1:].reshape(-1))
            total_loss += loss.item()

            pred_ids = out.argmax(dim=-1)[0].tolist()
            true_ids = tgt[0, 1:].tolist()

            y_true.extend(true_ids)
            y_pred.extend(pred_ids)

    end = time.time()

    precision = precision_score(y_true, y_pred, average="micro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="micro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
    avg_loss = total_loss / len(test_pairs)

    model_size = os.path.getsize("chat_transformer_best.pth") / (1024 * 1024)
    total_params = sum(p.numel() for p in model.parameters())

    table = [
        ["Precision", f"{precision:.4f}"],
        ["Recall", f"{recall:.4f}"],
        ["F1 Score", f"{f1:.4f}"],
        ["Average Loss", f"{avg_loss:.4f}"],
        ["Evaluation Time (s)", f"{end - start:.2f}"],
        ["Model Size (MB)", f"{model_size:.2f}"],
        ["Parameter Count", f"{total_params}"]
    ]
    print(tabulate(table, headers=["Metric", "Value"], tablefmt="grid"))

if __name__ == "__main__":
    evaluate()
