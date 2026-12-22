---
layout: post
title: "The Shape of a Step, Part 4: Muon, or the Sign of a Matrix"
date: 2026-12-09
---

{% include shape-of-a-step-style.html %}

*The point of this post: Muon is sign descent for matrices. It keeps the directions of a layer's gradient and sets every one of its stretches to the same size, and that is exactly the steepest step when a layer is measured as the map it is.*

[Part 3](/2026/12/08/shape-of-a-step-3-noise.html) ended with Adam, and with a complaint about it. Adam updates each entry of a weight matrix $$W$$ one at a time, independently, as if a $$1000 \times 1000$$ layer were a million unrelated knobs. **Muon** does something different. It uses momentum to estimate a good update direction, then transforms that direction into an approximately **orthogonal** matrix: one whose stretches all equal 1, so it rotates but doesn't stretch.

That sounds like an odd thing to do to a gradient. By the end of this post it will look inevitable. In Part 2, measuring steps with the max norm turned gradient descent into sign descent. Muon is what you get when you ask: **what is the sign of a matrix?**

## In this post, we will go over:
1. What a layer's gradient looks like, and why a few directions dominate it
2. What Muon does about it, in four steps
3. The rotation test: why Adam's step depends on bookkeeping and Muon's doesn't
4. Why that's the right fix: the step budget, and the spectral norm
5. Why the best step is $$UV^\top$$
6. How Muon computes it in practice

---

## A layer and its gradient

Suppose part of our network is a single linear layer,

$$
Y = XW,
$$

where each row of $$X$$ is an input vector and $$W$$ is the weight matrix. During training, backpropagation gives the gradient of the loss with respect to the whole matrix, $$G = \partial L/\partial W$$, the same shape as $$W$$. SGD updates with

$$
W_{t+1} = W_t - \eta\, G_t .
$$

The problem is that the gradient can have very different magnitudes in different directions. So what? To answer that, we first need to say what a matrix's "directions" are.

**A matrix is a stretch in disguise.** Any matrix factors as $$G = U\Sigma V^\top$$, its singular value decomposition (SVD): rotate, stretch each axis by a **singular value** $$\sigma_i$$, rotate again. Equivalently, $$G = \sum_i \sigma_i\, u_i v_i^\top$$. Each piece is one **direction** of the matrix: it takes inputs along $$v_i$$ to outputs along $$u_i$$, at strength $$\sigma_i$$.

Say our gradient factors with

$$
\Sigma = \begin{pmatrix} 100 & 0 & 0 \\ 0 & 10 & 0 \\ 0 & 0 & 1 \end{pmatrix}.
$$

Its condition number, the same ratio as Part 1's $$\kappa$$ but now of the gradient itself, is $$\kappa(G) = 100/1 = 100$$. That means the update is heavily dominated by a few directions. With gradient descent, the update's magnitude is heavily concentrated in direction 1. Direction 3 might still contain useful learning signal, but its contribution to the update is small.

This isn't a contrived example. For the weight matrices inside transformers, Keller Jordan observed that the updates from SGD-momentum and Adam tend to have a very large condition number, with a handful of directions dominating, and suggested that boosting the quieter directions is what helps[^1]. And because Muon works on momentum, an average of recent gradients, a quiet direction that keeps showing up survives the averaging, while one-off noise partly cancels.

Still, "direction 1 is bigger" is only a problem if making it bigger costs the other directions something. Is there a fixed **update budget**? Hold that question. First, here's what Muon does.

## What Muon does

Muon transforms the momentum matrix into an orthogonal one. If the momentum factors as $$M = U\Sigma V^\top$$, Muon updates with

$$
O = UV^\top,
$$

effectively setting the magnitude of every direction to 1.

<div class="box-algorithm" markdown="1">

**Muon**, for each weight matrix. Start with $$M_0 = 0$$. Repeat:

1. **Calculate the gradient:** $$G_t = \nabla_W L(W_t)$$.
2. **Accumulate momentum:** $$M_t = \beta M_{t-1} + G_t$$. This is Part 1's memory; the public implementation uses a Nesterov-style variant with $$\beta = 0.95$$.
3. **Orthogonalize the momentum:** factor $$M_t = U\Sigma V^\top$$, then take $$O_t = UV^\top$$.
4. **Update the weights:** $$W_{t+1} = W_t - \eta\, O_t$$.

</div>

The name says it: **M**oment**U**m **O**rthogonalized by **N**ewton–Schulz. Newton–Schulz is how step 3 gets done cheaply, and we'll come back to it at the end.

Why should flattening every direction to 1 be the right fix, rather than a hack? Here's a first clue: a test that Adam fails and Muon passes.

## The rotation test

Recall from Part 2 that a per-weight norm keeps just one number per entry, and that it breaks as soon as the loss is tilted: a rotated square is a different square. Adam has the same weakness, and a layer makes it easy to see.

**Two engineers, one network.** Take the simplest gradient there is, a diagonal one that pushes direction 1 twice as hard as direction 2:

$$
G = \begin{pmatrix} 2 & 0 \\ 0 & 1 \end{pmatrix}.
$$

Engineer A stores the layer's weights $$W$$ as is. Engineer B, for some reason, stores her inputs in rotated coordinates: each input row $$x$$ arrives as $$x' = xR$$, with

$$
R = \begin{pmatrix} 0.6 & -0.8 \\ 0.8 & 0.6 \end{pmatrix},
$$

a rotation by about 53° (a 3-4-5 triangle, so its entries are friendly). To compute the same outputs, she stores $$W' = R^\top W$$, since $$x'W' = xRR^\top W = xW$$. Same network, different bookkeeping. Her gradient is

$$
G' = R^\top G = \begin{pmatrix} 1.2 & 0.8 \\ -1.6 & 0.6 \end{pmatrix}.
$$

Now each takes one step. To keep it simple, use Adam without averaging, which by Part 3 is just sign descent. To compare the two steps, we translate B's back into A's bookkeeping by multiplying by $$R$$.

| | Adam (entry-by-entry sign) | Muon ($$UV^\top$$) |
| --- | --- | --- |
| **A's step** | $$\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$$ | $$\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$$ |
| **B's step** | $$\begin{pmatrix} 1 & 1 \\ -1 & 1 \end{pmatrix}$$ | $$\begin{pmatrix} 0.6 & 0.8 \\ -0.8 & 0.6 \end{pmatrix}$$ |
| **B's step, in A's bookkeeping** | $$\begin{pmatrix} 1.4 & -0.2 \\ 0.2 & 1.4 \end{pmatrix}$$ | $$\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$$ |

In A's bookkeeping, Adam and Muon even agree: both step by the identity. **Pause and predict:** after B's rotation, which of them still does?

Only Muon. For Adam, B's step translated back is a different update from A's: it moves both weights by 1.4 instead of 1 and mixes them a little. So after one step, A and B have different networks, only because of how they stored the numbers. For Muon, B's step is exactly $$R^\top$$, which translates back to A's identity: after the step they still have the same network.

**Another way to see it: does the order matter?** Forget the bookkeeping for a moment and ask a purely algebraic question. Start from A's gradient $$G$$ and get to a step for B in two ways: rotate first and then apply the step rule, or apply the rule first and then rotate. A rule that doesn't care how the numbers are stored has to give the same answer both ways.

For Adam's sign, the two orders disagree:

$$
\mathrm{sign}(R^\top G) = \begin{pmatrix} 1 & 1 \\ -1 & 1 \end{pmatrix}
\;\;\ne\;\;
\begin{pmatrix} 0.6 & 0.8 \\ -0.8 & 0.6 \end{pmatrix} = R^\top\,\mathrm{sign}(G).
$$

For Muon's $$UV^\top$$, they agree:

$$
UV^\top\text{ of }(R^\top G) = \begin{pmatrix} 0.6 & 0.8 \\ -0.8 & 0.6 \end{pmatrix} = R^\top\,(UV^\top\text{ of } G).
$$

**Taking signs entry by entry doesn't commute with a rotation; orthogonalizing does.** (If you write inputs as columns instead of rows, the rotation sits on the other side and the same statement reads $$\mathrm{sign}(G)\,R \ne \mathrm{sign}(G R)$$.) The table above is this fact in disguise: "B's step, translated back" is just the second order of operations, undone.

**Why Muon passes.** Look inside the SVD. A's gradient has $$U = V = I$$ and $$\Sigma = \mathrm{diag}(2, 1)$$. Rotating the inputs only rotates the input-side directions:

$$
R^\top G = (R^\top U)\,\Sigma\, V^\top .
$$

The stretches $$\Sigma$$ and the output-side directions $$V$$ are the same for A and B; only $$U$$ changes, tracking the bookkeeping. $$UV^\top$$ keeps the directions and drops the stretches, so it rotates right along: $$(R^\top U)V^\top = R^\top(UV^\top)$$. It describes what the gradient wants done, which input directions to push toward which output directions, not how the numbers happen to be stored.

**Muon's step doesn't depend on how a layer's numbers are stored; Adam's does.** That makes $$UV^\top$$ a natural choice. It doesn't yet make it the *best* one. For that, we need the budget.

## The budget: steepest descent

Back to the open question from earlier: is there a fixed update budget? There is, and we've met it twice already. Recall that we want to minimize $$\langle G, \Delta W\rangle = \sum_{i,j} G_{ij}\,\Delta W_{ij}$$, the first-order Taylor forecast of how the loss changes, because that decreases the loss the most. But the forecast is linear, so taken alone it says "step infinitely far." We need a constraint: we limit the **size** of $$\Delta W$$, and refer to that limit as the **budget**, $$\eta$$.

For ordinary gradient descent, size is the ordinary length: the L2 norm for a vector $$w$$, and the **Frobenius norm** $$\lVert W\rVert_F = \sqrt{\sum_{i,j} W_{ij}^2}$$ for a matrix $$W$$. Side by side, vector on the left and matrix on the right:

$$
\min_{\Delta w}\; g^\top \Delta w \;\;\text{s.t.}\;\; \lVert \Delta w\rVert_2 \le \eta
\qquad\qquad
\min_{\Delta W}\; \langle G, \Delta W\rangle \;\;\text{s.t.}\;\; \lVert \Delta W\rVert_F \le \eta ,
$$

and the solutions are

$$
\Delta w = -\eta\, \frac{g}{\lVert g\rVert_2}
\qquad\qquad
\Delta W = -\eta\, \frac{G}{\lVert G\rVert_F} .
$$

The two columns look alike because they are the same problem. The Frobenius norm is just the ordinary length of $$G$$ flattened into one long list of numbers, and $$\langle G, \Delta W\rangle$$ is the ordinary dot product of the two flattened lists. Flatten, solve the vector problem, fold back.

**Picture the vector case** (left panel below), with $$g = (3, 4)$$. The budget is a circle of radius $$\eta$$ around where we stand. The forecast $$g^\top \Delta w$$ is constant along lines perpendicular to $$g$$. The best step is the last point of the circle those lines touch as they slide against $$g$$: $$\Delta w = -\eta\,(0.6,\ 0.8)$$, with forecast $$-\lVert g\rVert_2\,\eta = -5\eta$$. In words: we move opposite the gradient, and each coordinate's step is its share of the gradient, $$g_i/\lVert g\rVert_2$$ (here $$3/5$$ and $$4/5$$), times the budget $$\eta$$.

**The matrix case is the same move** (right panel). For $$G = \begin{pmatrix} 4 & 2 \\ -2 & 1 \end{pmatrix}$$, the flattened list $$(4, 2, -2, 1)$$ has length 5, so every entry steps by $$-\eta/5$$ times itself.

![Gradient descent as the best step on a budget](/assets/posts/shape-of-a-step/p3fig0_gd_budget.svg)
*Left: with an ordinary-length budget, the best step is where the forecast lines last touch the circle, straight against the gradient. Right: a matrix with a Frobenius budget is the same problem in disguise. Flatten it, and the step is the gradient shrunk: same pattern, every entry scaled by $$-\eta/\lVert G\rVert_F$$.*

That last picture is the catch. Flattening treats $$W$$ as a bag of numbers and forgets that it is a map with directions. To see what that costs, look at the same step through the SVD.

Back to our layer's gradient, with stretches 100, 10 and 1. The step is $$G$$ rescaled, so it has the same directions and stretches $$\eta\,\sigma_i/\lVert G\rVert_F$$. The Frobenius norm is also $$\sqrt{\sum_i \sigma_i^2}$$, so these squared stretches add up to exactly $$\eta^2$$. **The budget is one shared pot,** split in proportion to $$\sigma_i^2$$: direction 1 takes 99% of it, direction 2 gets 1%, and direction 3 gets 0.01%. Its stretch is $$0.01\,\eta$$.

![Where the step's budget goes](/assets/posts/shape-of-a-step/p3fig1_budget.svg)
*Two ways to budget a step, for a gradient with stretches 100, 10 and 1. Left: a Frobenius budget is one shared pot, and direction 1 takes almost all of it. Right: a spectral budget gives each direction its own cap of η.*

That's the "so what." Under a Frobenius budget, the loud direction spends the pot, and the quiet directions starve.

## Muon uses the spectral norm

The Frobenius norm treats $$W$$ as a bag of numbers: it's Part 2's Euclidean norm, applied to a million entries. But a layer isn't a bag of numbers. It's a map from input vectors to output vectors, so the natural way to measure an update is by what it does to inputs.

Muon uses the **spectral norm**. The spectral norm of a matrix is its largest singular value, and it tells us the maximum amplification of any unit-length input:

$$
\lVert A\rVert_2 = \sigma_{\max}(A) = \max_{\lVert x\rVert_2 = 1} \lVert A x\rVert_2 .
$$

(Why the largest singular value? The rotations in the SVD don't stretch anything, so the biggest stretch is the biggest $$\sigma$$. For a matrix, $$\lVert\cdot\rVert_2$$ always means this.)

And so if we have the constraint $$\lVert\Delta W\rVert_2 \le \eta$$, we are implying: **no matter which direction an input vector points in, our weight update can't amplify it by more than $$\eta$$.** That's exactly the guarantee you'd want from a small step to a layer: small changes in what it outputs[^2].

**The Frobenius norm constrains just the aggregate; the spectral norm constrains its maximum directional amplitude.** In budget terms: Frobenius is one shared pot, while spectral gives each direction its own cap of $$\eta$$. Under the spectral budget, direction 3 no longer has to compete with direction 1. It can use its whole cap.

![What each update does to inputs](/assets/posts/shape-of-a-step/p3fig2_maps.svg)
*A circle of unit-length inputs, and how much each update changes their outputs, in a 2-D version of our example (stretches 10 and 1). The gradient-descent step inherits the gradient's shape, a thin ellipse: one direction gets almost the whole budget. Muon's step changes every input's output by exactly η: a circle, along the same axes as the gradient.*

Isn't Muon cheating, then, by moving further? In total, yes: its step has every stretch equal to $$\eta$$, so its Frobenius size is $$\eta\sqrt{3}$$ here, against gradient descent's $$\eta$$. But it never amplifies any single input direction by more than $$\eta$$, and that's the budget it was given.

## Why $$UV^\top$$ is optimal

So under a spectral budget, which step is best? Again, we want to solve

$$
\min_{\Delta W}\; \langle G, \Delta W\rangle \qquad \text{s.t.} \qquad \lVert \Delta W\rVert_2 \le \eta .
$$

**The picture first.** Look only at the step's stretches along the gradient's directions. That turns the matrix problem into Part 2's vector problem. A Frobenius budget is a circle, and the best point lies along the gradient. A spectral budget caps each stretch separately, so it's a square, and the best point is a corner.

![The norms again, in singular-value space](/assets/posts/shape-of-a-step/p3fig4_sv_rulers.svg)
*Part 2's picture again, now for a matrix's stretches. The gradient has stretches 10 and 1. A Frobenius budget (circle) puts the step along the gradient: (0.995, 0.10). A spectral budget (square) sends it to the corner: every stretch equal to the full budget.*

**A worked example.** Take the gradient diagonal, $$G = \mathrm{diag}(100, 10, 1)$$, so $$U = V = I$$. Then the objective is just

$$
\langle G, \Delta W\rangle = 100\,\Delta W_{11} + 10\,\Delta W_{22} + 1\,\Delta W_{33} ,
$$

and a spectral budget of $$\eta$$ means no diagonal entry can be bigger than $$\eta$$ in size (we'll see why below). The best you can do is make each one as negative as allowed: $$\Delta W = -\eta I$$, every direction at its full cap. The general case is this one in disguise. $$U$$ and $$V$$ just rotate any gradient into a diagonal one.

So the best step sets every stretch to the full budget: $$\Delta W = -\eta\, U V^\top$$, where $$G = U\Sigma V^\top$$ is the gradient's singular value decomposition. The box below proves it for any gradient.

<details markdown="1">
<summary><b>Going deeper: the proof that UVᵀ is optimal</b></summary>

Suppose $$G = U\Sigma V^\top$$ with $$\Sigma = \mathrm{diag}(\sigma_1, \sigma_2, \dots, \sigma_n)$$. Also recall that the matrix inner product is the Frobenius inner product, $$\langle A, B\rangle = \mathrm{Tr}(A^\top B)$$. Applying it, with $$G^\top = V\Sigma U^\top$$ and the fact that a trace doesn't change when you cycle its factors:

$$
\langle G, \Delta W\rangle = \mathrm{Tr}(V\Sigma U^\top \Delta W) = \mathrm{Tr}(\Sigma\, U^\top \Delta W V).
$$

Let's define $$B = U^\top \Delta W V$$: the step written in the gradient's own directions. Its entry $$B_{ij} = u_i^\top \Delta W\, v_j$$ says how much the step sends the gradient's input direction $$j$$ to its output direction $$i$$. And because $$\Sigma$$ is diagonal,

$$
\langle G, \Delta W\rangle = \sum_{i=1}^n \sigma_i\, B_{ii} .
$$

Let's switch gears and turn our attention from the objective function to the constraint. Now recall we must satisfy $$\lVert\Delta W\rVert_2 \le \eta$$. Since $$U$$ and $$V$$ have orthonormal columns, they can't stretch anything, and we have the constraint

$$
\lVert B\rVert_2 = \lVert U^\top \Delta W V\rVert_2 \le \lVert\Delta W\rVert_2 \le \eta .
$$

Now the property that connects the two. A diagonal entry can't be bigger than the spectral norm:

$$
\lvert B_{ii}\rvert = \lvert e_i^\top (B e_i)\rvert \;\le\; \lVert B e_i\rVert_2 \;\le\; \lVert B\rVert_2 \;\le\; \eta .
$$

In words: $$B_{ii}$$ is the shadow of the arrow $$Be_i$$ on the axis $$e_i$$. A shadow is no longer than its arrow, and the arrow is no longer than the most $$B$$ can stretch a unit vector. So $$-\eta \le B_{ii} \le \eta$$, and in particular $$B_{ii} \ge -\eta$$.

Multiply by $$\sigma_i \ge 0$$: $$\;\sigma_i B_{ii} \ge -\eta\,\sigma_i$$ for every $$i$$. We can sum all of these inequalities, and recall from the objective function that the left side is exactly $$\langle G, \Delta W\rangle$$:

$$
\langle G, \Delta W\rangle = \sum_{i=1}^n \sigma_i B_{ii} \;\ge\; -\eta \sum_{i=1}^n \sigma_i .
$$

That's a lower bound: no step within the budget can do better. So if we can pick a step that stays within budget and makes $$\sum_i \sigma_i B_{ii} = -\eta\sum_i \sigma_i$$, that step is optimal. Let $$B = -\eta I$$: every $$B_{ii} = -\eta$$, so it attains the lower bound. A step that produces it is

$$
\Delta W = -\eta\, U V^\top ,
$$

since $$U^\top(-\eta\, UV^\top)V = -\eta I$$, and it stays within the budget: $$\lVert -\eta\, UV^\top\rVert_2 = \eta$$. $$\blacksquare$$

</details>

The step keeps the gradient's directions, $$U$$ and $$V$$, and throws away its stretches, $$\Sigma$$. That's sign descent one level up. Part 2's max norm kept each coordinate's sign and threw away its magnitude. The spectral norm keeps each direction and throws away its size. **$$UV^\top$$ is the sign of a matrix,** and that's exactly what Muon steps along.

<details markdown="1">
<summary><b>Going deeper: the nuclear norm</b></summary>

**The nuclear norm.** The best decrease, $$\eta\sum_i \sigma_i$$, is $$\eta$$ times the sum of the gradient's singular values, called its **nuclear norm** $$\lVert G\rVert_*$$. It's the dual of the spectral norm, just as $$\lVert g\rVert_1$$ was the dual of the max norm in Part 2.

</details>

---

## Orthogonalizing without an SVD

An exact SVD of every weight matrix at every step is too slow on a GPU. Newton–Schulz gets close to $$UV^\top$$ using only matrix multiplications, in two moves:

- **Scale down.** Divide $$M$$ by its Frobenius norm. Since $$\lVert M\rVert_F^2 = \sum_i \sigma_i^2$$, every singular value is now at most 1.
- **Repeat a polynomial.** $$X \leftarrow aX + b\,(XX^\top)X + c\,(XX^\top)^2 X$$. Each product keeps the directions and changes only the stretches, since $$(XX^\top)X = U\Sigma V^\top V\Sigma U^\top U\Sigma V^\top = U\Sigma^3 V^\top$$. So the whole update applies the same polynomial $$p(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$$ to every singular value at once, without ever computing them.

<div class="box-algorithm" markdown="1">

**Newton–Schulz, as Muon uses it.** Input: the momentum matrix $$M$$. With $$(a, b, c) = (3.4445,\ -4.7750,\ 2.0315)$$:

1. Scale down: $$X \leftarrow M / \lVert M\rVert_F$$.
2. Repeat 5 times: $$X \leftarrow aX + b\,(XX^\top)X + c\,(XX^\top)^2 X$$.
3. Return $$X \approx UV^\top$$, used as $$O_t$$ in step 3 of Muon.

</div>

Choose $$p$$ to push everything in $$(0, 1]$$ toward 1, apply it a few times, and the stretches bunch up near 1 while $$U$$ and $$V$$ never change. Five rounds of Muon's polynomial act like a rough version of the sign function, applied to the singular values: it wiggles, but everything that isn't tiny ends up close to 1.

![Newton–Schulz at work](/assets/posts/shape-of-a-step/p3fig3_newton_schulz.svg)
*Left: Muon's polynomial applied five times, as a function of a singular value. Anything above about 0.05 lands in a band near 1, between 0.68 and 1.13: a rough sign. Right: the singular values of a 64×64 matrix over five rounds, on a log scale. Most bunch up near 1, while the tiniest grow about 3.4× per round and lag behind.*

<details markdown="1">
<summary><b>How close does it get?</b></summary>

Muon's polynomial is tuned for speed over exactness: $$(a, b, c) = (3.4445, -4.7750, 2.0315)$$, run for five rounds[^1]. In our check, singular values that start anywhere between 0.05 and 1 end up between about 0.68 and 1.13. That's not exactly 1, but close enough in practice. Very small ones lag: near zero, $$p(\sigma) \approx 3.44\,\sigma$$, so five rounds multiply a tiny singular value by about $$3.44^5 \approx 485$$, which still leaves $$10^{-5}$$ far below 1.

</details>

## Muon in practice

Muon is for the 2D weight matrices inside a network. The embeddings, the output layer, and scalar or vector parameters such as gains and biases are still trained with AdamW[^3]. And it works. On CIFAR-10 it cut the record time to reach 94% accuracy from 3.3 to 2.6 A100-seconds, and in the NanoGPT speedrun, switching from AdamW to Muon made training about 35% faster[^1]. Moonshot AI then showed it scales to large language models[^4], and it has since been used to train large open models such as Kimi K2[^5].

---

## The map, finished

Every optimizer in this series answers two questions. **Memory:** which estimate of the gradient? **Geometry:** which norm measures a step?

| | Euclidean norm | H-norm (Hessian-shaped) | Max norm (per weight) | Spectral norm (per matrix) |
| --- | --- | --- | --- | --- |
| **No memory** | gradient descent | Newton | sign descent, RMSProp | orthogonalized gradient |
| **Memory** | momentum | | Adam, Lion | **Muon** |

Three posts ago, gradient descent needed 346 steps on a two-weight bowl because its step was round: one curvature, $$1/\eta$$, for every direction. Momentum added memory and cut the cost from $$\kappa$$ to $$\sqrt\kappa$$. Changing the norm gave Newton, sign descent, RMSProp and Adam. Muon is the same move for a whole matrix. It measures a step by the most it can amplify any input, and the steepest step under that norm, the spectral norm, is the sign of a matrix, $$UV^\top$$.

Gradient descent, Adam and Muon looked like three unrelated recipes. They're one derivation, minimize a forecast within a budget, with three different shapes of step.

[^1]: [Keller Jordan et al., "Muon: An optimizer for hidden layers in neural networks", 2024.](https://kellerjordan.github.io/posts/muon/)
[^2]: Jeremy Bernstein and Laker Newhouse, "Old Optimizer, New Norm: An Anthology", 2024, develops this view of optimizers as steepest descent under a chosen norm.
[^3]: [Keller Jordan, Muon reference implementation and usage notes.](https://github.com/KellerJordan/Muon)
[^4]: [Jingyuan Liu, Jianlin Su, et al., "Muon is Scalable for LLM Training", 2025.](https://arxiv.org/abs/2502.16982)
[^5]: See, for example, the background section of [arXiv:2606.04058](https://arxiv.org/abs/2606.04058), which lists recent open models trained with Muon.

<!-- MathJax -->
<script type="text/javascript"
  src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.3/MathJax.js?config=TeX-AMS_CHTML">
</script>
