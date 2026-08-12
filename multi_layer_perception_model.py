import torch
import torch.nn.functional as F

words = open('names.txt', 'r').read().splitlines()

stoi = { s: i+1 for i, s in enumerate(sorted(set("".join(words))))}
stoi['.'] = 0
itos = { i: s for s, i in stoi.items()}

g = torch.Generator().manual_seed(2147483647)

print(stoi)
block_size = 3

X, Y = [], []

for w in words:
    # print(w)
    context = [0] * block_size
    for ch in  w + '.':
        ix = stoi[ch]
        X.append(context)  # [[0, 0, 0], [0, 0, 5], [0, 5, 13], [5, 13, 14], [13, 14, 1]]
        Y.append(ix) # [5, 13, 14, 1]
        # print(''.join(itos[i] for i in context) , '---->' , itos[ix])
        context = context[1:] + [ix]

X = torch.tensor(X)
Y = torch.tensor(Y)

# print(X)
# print(Y)

# print(X.shape, Y.shape, )

C = torch.randn((27, 2), generator=g, requires_grad=True)

# F.one_hot(torch.tensor(5), num_classes=27).float() @ C 

# emb = C[torch.tensor(X)] # this is the embedding of the context

W1 = torch.randn((6, 100), generator=g, requires_grad=True)
# print(W1)
b1 = torch.randn(100, generator=g, requires_grad=True)

# h = torch.tanh(emb.view(emb.shape[0], 6) @ W1 + b1)  # this is the hidden state
# print(h)

w2 = torch.randn((100, 27), generator=g, requires_grad=True)
b2 = torch.randn(27, generator=g, requires_grad=True)

parameters = [C, W1, b1, w2, b2] 

# logits = h @ w2 + b2  # this is the logits of the output

# probs = logits.exp()
# probs = probs / probs.sum(1, keepdim=True)

# p = probs[torch.arange(emb.shape[0]), torch.tensor(Y)]

# print(p)

# loss = -p.log().mean()

# the above can be simplified to the following:

# loss = F.cross_entropy(logits, torch.tensor(Y))  # this is the loss function
# this approach is more efficient for few reasons:

# 1. It's more numerically stable.
# 2. It's more efficient.
# 3. It's more easy to implement.

for i in range(100):
    ix = torch.randint(0, X.shape[0], (32,), generator=g)

    embAct = C[X[ix]]
    h = torch.tanh(embAct.view(-1, 6) @ W1 + b1)
    logits = h @ w2 + b2

    lossAct = F.cross_entropy(logits, Y[ix])

    for p in parameters:
        p.grad = None

    lossAct.backward()

    for p in parameters:
        p.data += -0.2 * p.grad

    print(lossAct.item())


embAct = C[X]
h = torch.tanh(embAct.view(-1, 6) @ W1 + b1)
logits = h @ w2 + b2

lossAct = F.cross_entropy(logits, Y)
print(lossAct.item())


