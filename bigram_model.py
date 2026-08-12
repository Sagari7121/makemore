import torch
import matplotlib.pyplot as plt

words = open('names.txt', 'r').read().splitlines()
N = torch.zeros((27, 27), dtype=torch.int32)
chars = sorted(set(''.join(words)))

stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.']=0

itos = {i:s for s,i in stoi.items()}


for w in words:
    w = ['.' ]+ list(w) + ['.']
    for ch1, ch2 in zip(w, w[1:]):
        idx1 = stoi[ch1]
        idx2 = stoi[ch2]
        N[idx1, idx2] +=1

plt.figure(figsize=(16,16))
plt.imshow(N, cmap='Blues')
for i in range(27):
    for j in range(27):
        chstr = itos[i]+ itos[j]
        plt.text(j,i,chstr, ha='center', va='bottom', color='gray')
        plt.text(j,i, N[i, j].item(),ha='center', va='top', color='gray')

# plt.axis('off')
# plt.show()

# p = N[0].float()
# p = p/p.sum()
# print(p)

g = torch.Generator().manual_seed(2147483647)

P = (N+1).float()
P /= P.sum(1, keepdim=True)


for i in range(20):
    out = []
    idx = 0
    while True:
        # p = N[idx].float()
        # p = p/p.sum()
        p =P[idx]
        idx = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        out.append(itos[idx])
        if idx == 0:
            break
    
    print(''.join(out))
# print(itos[idx1])

log_likelihood = 0.0
n = 0

for w in words:
    for ch1, ch2 in zip(w, w[1:]):
        idx1 = stoi[ch1]
        idx2 = stoi[ch2]
        prob = P[idx1, idx2]
        n+=1
        log_prob = torch.log(prob)
        log_likelihood +=log_prob

        # print(f"{ch1}, {ch2}, {prob:.4f}, {log_prob:.4f}")

nll = -log_likelihood
avgNLL = nll/n
print(f"{nll=} , {avgNLL=}")



