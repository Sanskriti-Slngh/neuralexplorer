"""Run the authors' own pure-PyTorch SRWM loop on CPU and save inputs, outputs and gradients.

Usage: .venv/bin/python make_srwm_fixture.py PATH/TO/modern-srwm/supervised_learning/self_ref_v0/__init__.py
The file cannot be imported without CUDA, so the reference loop inside its self-test is cut out and run.
"""
import sys
import textwrap

import torch
import torch.nn.functional as F

src = open(sys.argv[1]).read()
start = src.index("    x2 = x2.permute(2, 0, 1, 3)")
end = src.index("out2 = out2.view(slen, bsz, n_head, d_head)")
loop = textwrap.dedent(src[start:end] + "out2 = out2.view(slen, bsz, n_head, d_head)\n")

torch.manual_seed(111)
bsz, n_head, slen, d_head = 3, 4, 11, 16
leaf = lambda *s, r=1.0: (torch.randn(*s, dtype=torch.double) * r).requires_grad_()
x0 = leaf(bsz, n_head, slen, d_head)
W_y2_slow, W_q2_slow, W_k2_slow = (leaf(bsz, n_head, d_head, d_head, r=0.5) for _ in range(3))
w_b2_slow = leaf(bsz, n_head, d_head, 4, r=0.5)
env = dict(torch=torch, F=F, bsz=bsz, n_head=n_head, slen=slen, d_head=d_head, x2=x0 * 1.0, x0=x0,
           W_y2_slow=W_y2_slow, W_q2_slow=W_q2_slow, W_k2_slow=W_k2_slow, w_b2_slow=w_b2_slow)
exec(loop, env)
out = env["out2"]  # [slen, bsz, n_head, d_head]
leaves = [x0, W_y2_slow, W_q2_slow, W_k2_slow, w_b2_slow]
grads = torch.autograd.grad(out.square().sum(), leaves)
torch.save({"leaves": [a.detach() for a in leaves], "out": out.detach(), "grads": grads}, "srwm_fixture.pt")
print("saved", tuple(out.shape))
