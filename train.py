import torch
from tokenizer.word_tokenizer import WordTokenizer
from model.minigpt import MiniGPT

# hyperparameters
block_size = 32
batch_size = 8
max_steps = 500
learning_rate = 3e-4
device = "cuda" if torch.cuda.is_available() else "cpu"

# load tokenizer
tokenizer = WordTokenizer()

# load data
with open("data/cleaned/balti_clean.txt", "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]
text = " <eos> ".join(lines)

data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# model
model = MiniGPT(
    vocab_size=tokenizer.vocab_size,
    block_size=block_size,
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

def get_batch(split):
    source = train_data if split == "train" else val_data
    ix = torch.randint(0, len(source) - block_size - 1, (batch_size,))
    x = torch.stack([source[i:i+block_size] for i in ix])
    y = torch.stack([source[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    model.eval()
    losses = {"train": 0.0, "val": 0.0}
    for split in ["train", "val"]:
        loss_total = 0.0
        for _ in range(10):
            x, y = get_batch(split)
            _, loss = model(x, y)
            loss_total += loss.item()
        losses[split] = loss_total / 10
    model.train()
    return losses

# training loop
for step in range(max_steps):
    x, y = get_batch("train")
    logits, loss = model(x, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 50 == 0:
        losses = estimate_loss()
        print(
            f"step {step} | train {losses['train']:.4f} | val {losses['val']:.4f}"
        )
torch.save(model.state_dict(), "model.pth")
