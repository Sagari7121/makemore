import torch.nn.functional as F
import torch

words = open('names.txt', 'r').read().splitlines()

xs, ys = [], [] # building input and output training set
chars = sorted(set("".join(words)))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}

for w in words:
    w = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(w, w[1:]):
        idx1 = stoi[ch1]
        idx2 = stoi[ch2]
        # print(ch1, ch2)
        xs+=[idx1]
        ys+=[idx2]


xs = torch.tensor(xs)
ys = torch.tensor(ys)
print(xs.shape, ys.shape)

xcen = F.one_hot(xs, num_classes = 27).float()
# print(xcen)
g = torch.Generator().manual_seed(2147483647 + 100)
W = torch.randn((27, 27), generator=g, requires_grad=True)
# print(xcen @ W)


# xcen @ w has negative and positive values, which is not what we want
# because, in bigram model, we had count which represents the frequency of col char appearing after row char
# and then we took probability 
# here, since we have negative and positive values, we need to normalize them to get the probability
# so we are gonna use exp(x) e(power of x) to normalize the values
# why?? because, exp(x) is always positive , for x < 0 it return value between 0 and 1, for x > 0 it return value greater than 1
# so, exp(x) is a good candidate to normalize the values
# why 1, keepdim=True? because, we want to divide the counts by the sum of the counts of the row
# and keepdim=True means, we want to keep the dimension of the counts tensor

logits = xcen @ W # random name
counts = logits.exp()
probs = counts / counts.sum(1, keepdim=True) # now it's normalized
# print(probs[0].sum()) # gives 1.0, since it's normalized
# last two lines are called "softmax", which is a function that normalizes the values to get the probability

# print(probs)

# now calculating loss

nllm = torch.zeros(5)
for i in range(5):
    x = xs[i].item()
    y = ys[i].item()
    p = probs[i, y]
    loglikelihood = torch.log(p)
    nllm[i] = -loglikelihood
# print(nllm)
# print(nllm.mean())

# in the above code, we are calculating the loss for 5 with all 27 as next character, which is not what we want
# we want to calculate the loss for 5 with only the next character that actually appears in the data
# so we are gonna use the data to calculate the loss
torch.arange(5) # gives [0, 1, 2, 3, 4]
P = probs[torch.arange(len(xs)), ys] # gives the probability of the next character that actually appears in the data
# probs[0, 5] .e prob[0] is probability of character appearing after . character
# probs[1, 13]  probs[1] is probability of character appearing after e character
# so, probs[torch.arange(5), ys] gives the probability of the next character that actually appears in the data

logProb = P.log()
actual_log_likelihood = -logProb.mean()
print(actual_log_likelihood)

# backward pass

W.grad = None # initialize the gradient to zero

actual_log_likelihood.backward()
# print(W.grad)

W.data += -1 * W.grad
# print(W.data)


while True:

    # Forward pass
    logits = xcen @ W
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdim=True)

    P = probs[torch.arange(len(xs)), ys]
    loss = -P.log().mean()

    # Backward pass
    W.grad = None
    loss.backward()

    # Gradient descent
    W.data += -10 * W.grad

    print(loss.item())
    if loss.item() < 2.5:
        break

for i in range(10):
    ix = 0
    out = []
    while True:
        xcen = F.one_hot(torch.tensor([ix]), num_classes = 27).float()
        logits = xcen @ W
        counts = logits.exp()
        p = counts / counts.sum(1, keepdim=True)
        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        out.append(itos[ix])
        if ix == 0:
            break
    print(''.join(out))
    # print()
# print(W)
