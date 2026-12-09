import torch as t

n=10
k=2
steps = 500
samples = []
W = t.linalg.qr(t.normal(0,1,(n,k)))[0]
eta = 100
# for i in range(steps):
#     x_i = np.random.normal(size=(10,1))
#     samples.append(x_i)
#     W, _ = np.linalg.qr(W + eta * x_i @ np.transpose(x_i) @ W)

def oja_step(W, x, eta):
    # xW = torch.einsum("n,nk->rk", x, W)            # x^T W
    W = W + eta * x @ (x.transpose(0,1) @ W)     # W + eta * x x^T W
    W, _ = t.linalg.qr(W)                         # re-orthonormalize
    return W

for i in range(steps):
    x_i = t.normal(0,1,(10,1))
    samples.append(x_i)
    oja_step(W, x_i, eta)

s = t.tensor(samples, dtype=t.float32)
covariance = s @ s.transpose(0,1)
print(shape(covariance))
