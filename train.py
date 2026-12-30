#!/usr/bin/env python3
import argparse
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

LENGTH = 250
ALPHABET = tuple(chr(i) for i in range(32, 127) if chr(i) not in {"'", '"'})
CLASSES = len(ALPHABET)  # 93; excludes single and double quotes
PHRASES = """The cat chased a red ball.
A small dog found a bone.
My friend built a paper boat.
The quick fox watched the stars.
Two students shared a map.""".splitlines()


def encode(texts):
    ids = torch.zeros(len(texts), LENGTH, dtype=torch.long)
    mask = torch.zeros(len(texts), LENGTH)
    for i, text in enumerate(texts):
        text = text[:LENGTH]
        ids[i, : len(text)] = torch.tensor(
            [ord(c) % 128 for c in text], dtype=torch.long
        )
        mask[i, : len(text)] = 1
    return ids, mask


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(128, 4)
        self.hidden = nn.Linear(4, 2)
        self.out = nn.Linear(2, 32 * CLASSES)

    def forward(self, ids, mask):
        x = self.emb(ids) * mask[..., None]
        x = x.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.out(torch.tanh(self.hidden(x))).view(-1, 32, CLASSES)


def sample(net, text, temperature=1.0):
    ids, mask = encode([text])
    with torch.no_grad():
        logits = net(ids, mask)[0] / temperature
        actions = Categorical(logits=logits).sample()
    return "".join(ALPHABET[i] for i in actions.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--text", default="Hello, world!")
    parser.add_argument("--model", default="model.pt")
    parser.add_argument("-t", "--temperature", type=float, default=1.0)
    args = parser.parse_args()
    if args.temperature <= 0:
        parser.error("temperature must be positive")

    if not args.sample:
        random.seed(7)
        torch.manual_seed(7)
    net = Net()
    print("parameters:", sum(p.numel() for p in net.parameters()))

    if args.sample:
        checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
        net.load_state_dict(checkpoint["net"])
        print(repr(sample(net, args.text, args.temperature)))
        return

    data = Path("training_data.txt")
    if not data.exists():
        data.write_text("\n".join(random.choice(PHRASES) for _ in range(1000)))
    phrases = data.read_text().splitlines()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.03)

    for step in range(args.steps):
        batch = [random.choice(phrases) for _ in range(64)]
        ids, mask = encode(batch)
        distribution = Categorical(logits=net(ids, mask))
        actions = distribution.sample()
        counts = F.one_hot(actions, CLASSES).sum(1)
        rewards = (counts.gt(0).sum(1) - 32).float()
        advantages = rewards - rewards.mean()
        loss = -(
            distribution.log_prob(actions).sum(1) * advantages
        ).mean()
        loss = loss - 0.1 * distribution.entropy().mean() / math.log(CLASSES)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            print(step, "duplicates:", -rewards.mean().item())

    torch.save({"net": net.state_dict()}, args.model)
    print("saved", args.model)
    print(repr(sample(net, "Hello, world!")))


if __name__ == "__main__":
    main()
