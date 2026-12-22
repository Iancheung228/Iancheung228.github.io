---
layout: post
title: "The Shape of a Step, Part 2: Every Optimizer Is a Choice of Norm"
date: 2026-12-07
---

{% include shape-of-a-step-style.html %}

*The point of this post: an optimizer's step depends on how it measures the size of a step. Change that measure, a norm, and the same gradient points somewhere else. This one idea explains why throwing information away can speed gradient descent up, and why rotating the coordinates can slow it down again.*

[Part 1](/2026/12/06/shape-of-a-step-1-gradient-descent.html) worked with one quadratic loss function,

$$
L(w_1, w_2) = \tfrac{1}{2}\left(w_1^2 + 100\, w_2^2\right),
$$

on which gradient descent needs 346 steps to get 1000 times closer to the minimizer $$w^\ast = (0, 0)$$, because one learning rate has to serve, simultaneously, a direction with curvature 1 and one with curvature 100. It ended with two observations about **sign descent**, $$w \leftarrow w - \eta\,\mathrm{sign}(g)$$.

**Observation 1: throwing information away helped.** Each gradient entry carries two pieces of information: its sign and its magnitude. Sign descent keeps the sign and throws the magnitude away, replacing every entry with $$\pm 1$$. Yet with a shrinking learning rate, it got 1000 times closer in about **95 steps**, against gradient descent's **346**.

**Observation 2: rotating the coordinates broke it.** Describe the same weights in coordinates turned by 30° (Part 1's rotation $$R$$). The loss function is only rewritten: its Hessian's eigenvalues are still 1 and 100, and $$\kappa$$ is still 100. Gradient descent's step $$-\eta\, g$$ rotates with the coordinates, so it takes the same path, rotated, in the same **346 steps**. Sign descent does not: it now needs about **460 steps**, slower than gradient descent.

One idea answers both: an optimizer measures the size of its step with a **norm**, and the norm, together with the gradient, decides the direction of the step. In this post, we will go over:

1. [**Size, direction and the norm:**](#size-direction-and-the-norm) one derivation that gives gradient descent, Newton and sign descent.
2. [**Question 1:**](#question-1-why-throwing-away-the-gradients-magnitudes-helps) why can throwing away the gradient's magnitudes help?
3. [**Question 2:**](#question-2-why-a-rotation-hurts-sign-descent-but-not-gradient-descent) why does a rotation hurt sign descent but not gradient descent?

---

## Size, direction and the norm

First, the objects this post works with. Each one is listed with its value for our loss function:

<dl class="norm-spec">
<dt>Weights <span class="math inline">\(w\)</span></dt>
<dd>The numbers the optimizer adjusts. Here there are two, <span class="math inline">\(w = (w_1, w_2)\)</span>. A network has millions, stored as one weight matrix per layer, and <span class="math inline">\(w\)</span> lists them all as one long vector.</dd>
<dt>Loss <span class="math inline">\(L(w)\)</span></dt>
<dd>A single number that scores the weights, which training tries to lower. Here <span class="math inline">\(L = \tfrac{1}{2}(w_1^2 + 100\, w_2^2)\)</span>, lowest at <span class="math inline">\(w^\ast = (0, 0)\)</span>.</dd>
<dt>Gradient <span class="math inline">\(g\)</span></dt>
<dd>The slope of the loss along each weight, with one entry per weight. Here <span class="math inline">\(g = (w_1,\ 100\, w_2)\)</span>.</dd>
<dt>Hessian <span class="math inline">\(H\)</span></dt>
<dd>How those slopes change, i.e. the loss's curvature, with one row and one column per weight. Here <span class="math inline">\(H = \mathrm{diag}(1, 100)\)</span>.</dd>
<dt>Curvatures</dt>
<dd>The eigenvalues of <span class="math inline">\(H\)</span>: how steeply the loss bends along each of its eigenvectors. Here they are 1 and 100, along the two axes.</dd>
<dt>Condition number <span class="math inline">\(\kappa\)</span></dt>
<dd>The largest curvature divided by the smallest. Here <span class="math inline">\(\kappa = 100\)</span>.</dd>
</dl>

The weights are the inputs; everything below them describes the loss at the current weights. The gradient, the Hessian, its eigenvalues and $$\kappa$$ are derivatives of $$L$$, not properties of the weights themselves. (A layer's weight matrix has eigenvalues and singular values of its own; those are a different thing, and they only matter in Part 4.)

Every optimizer in this post updates the weights by a step $$\Delta$$, the vector it adds to the weights at each iteration: $$w_{k+1} = w_k + \Delta_k$$. To compare steps, we first need a way to measure how large a step is.

<div class="box-definition" markdown="1">

A **norm** $$\lVert \cdot \rVert$$ gives every step $$\Delta$$ a size. It is never negative and is zero only for $$\Delta = 0$$, it scales with the step ($$\lVert c\,\Delta\rVert = \lvert c\rvert\,\lVert\Delta\rVert$$), and it satisfies the triangle inequality.

</div>

With a norm in hand, split every step into two components, a **size** and a **direction**:

$$
\Delta \;=\;
\underbrace{t}_{\text{size}}\;\cdot\;\underbrace{d}_{\text{direction}}
$$

<div class="side-by-side" markdown="1">

<div class="box-compare" markdown="1">

**Size** $$t$$: how far the step goes, a single number that is never negative.

$$
t = \lVert\Delta\rVert \ge 0
$$

</div>

<div class="box-compare" markdown="1">

**Direction** $$d$$: which way the step points, rescaled to size 1.

$$
d = \frac{\Delta}{\lVert\Delta\rVert}, \qquad \lVert d\rVert = 1
$$

</div>

</div>

Part 1's linear forecast, $$L(w + \Delta) \approx L(w) + g^\top\Delta$$, predicts a change of $$g^\top\Delta = t\, g^\top d$$. For any fixed size $$t$$, the best step uses the direction $$d$$ that makes $$g^\top d$$ most negative. Both components, the size $$t$$ and the direction $$d$$, depend on the norm: it decides which steps count as "size 1", and so which directions are even candidates.

<div class="box-definition" markdown="1">

The **steepest descent direction** under a norm is the direction that decreases the linear forecast the most among all steps of size at most 1:

$$
d^\ast = \arg\min_{\lVert d\rVert \le 1}\; g^\top d .
$$

For $$g \ne 0$$ the minimum lies on the boundary, where $$\lVert d\rVert = 1$$. The step is then $$\Delta = t\, d^\ast$$, where the size $$t$$ is a separate choice, set by the learning rate $$\eta$$ (the "Going deeper" box at the end of the next subsection gives the formula). An optimizer that steps along $$d^\ast$$ is called **steepest descent under that norm**.

</div>

So gradient descent, Newton and sign descent, derived below, can arrive at the same gradient $$g$$ and still step in different directions: "size 1" describes a different set of directions under each norm. Only under the Euclidean norm, or a positive multiple of it, is $$d^\ast$$ along $$-g$$ for every $$g$$.

### Three norms, three optimizers

In Part 1 we derived gradient descent from a linear forecast plus a penalty on the size of the step:

$$
\min_{\Delta}\; g^\top \Delta \;+\; \frac{1}{2\eta}\lVert \Delta
\rVert^2 .
$$

The norm in that penalty was the Euclidean one. That is a choice, and we can change it: put any norm in the penalty, and the derivation goes through the same way.

To compare norms, draw each one's **unit ball**, the set of steps of size at most 1, $$\{\Delta : \lVert\Delta\rVert \le 1\}$$. The Euclidean norm's unit ball is a disk. Whatever the norm, the penalty problem steps along the steepest descent direction $$d^\ast$$, the point of the unit ball where $$g^\top d$$ is smallest, so the geometry of the unit ball decides which point that is.

**Pause and predict:** before reading each row below, guess where $$d^\ast$$ lands on that unit ball. In every figure the grey arrow is $$-g$$, the same in all three, and the thick arrow is $$d^\ast$$, the direction the algorithm picks.

<div class="fig-row" markdown="1">

<div markdown="1">

**1. Euclidean norm → gradient descent**

<dl class="norm-spec">
<dt>Norm</dt><dd>\(\lVert\Delta\rVert_2 = \sqrt{\Delta_1^2 + \Delta_2^2}\)</dd>
<dt>Unit ball</dt><dd>a disk</dd>
<dt>Direction</dt><dd>\(d^\ast = -g/\lVert g\rVert_2\)</dd>
<dt>Step</dt><dd>\(\Delta = -\eta\, g\): gradient descent</dd>
</dl>

*What to look at:* $$d^\ast$$ lies exactly on $$-g$$.

</div>

<div markdown="1">

![Euclidean norm: the steepest descent direction is -g](/assets/posts/shape-of-a-step/p2fig2a_euclidean.svg)

</div>

</div>

<div class="fig-row" markdown="1">

<div markdown="1">

**2. H-norm → Newton**

<dl class="norm-spec">
<dt>Norm</dt><dd>\(\lVert \Delta \rVert_H = \sqrt{\Delta^\top H \Delta}\), with \(H\) the Hessian</dd>
<dt>Unit ball</dt><dd>an ellipse, shaped like the level sets of a quadratic loss</dd>
<dt>Direction</dt><dd>\(d^\ast = -H^{-1}g\,/\sqrt{g^\top H^{-1} g}\)</dd>
<dt>Step</dt><dd>\(\Delta = -\eta\, H^{-1} g\); with \(\eta = 1\), Newton's method</dd>
</dl>

**One step, but only on a quadratic.** Newton takes Part 1's Taylor forecast with the curvature term included, a quadratic, and jumps to its minimizer. When the loss is itself quadratic, like ours, the forecast is exact and one step lands on the minimizer; Question 1 returns to what happens on other losses. And the catch, from Part 1: for 100 million weights, $$H$$ has $$10^{16}$$ entries.

*What to look at:* $$d^\ast$$ leaves $$-g$$ and points along $$-H^{-1}g$$, toward the minimizer of the quadratic forecast. (The figure uses $$H = \mathrm{diag}(1, 9)$$ so the ellipse is visible. For our loss function it is $$\mathrm{diag}(1, 100)$$, and Question 1 meets this norm again as a change of units.)

</div>

<div markdown="1">

![H-norm: the steepest descent direction points at the minimizer](/assets/posts/shape-of-a-step/p2fig2b_hnorm.svg)

</div>

</div>

<div class="fig-row" markdown="1">

<div markdown="1">

**3. Max norm → sign descent**

<dl class="norm-spec">
<dt>Norm</dt><dd>\(\lVert\Delta\rVert_\infty = \max_i \lvert\Delta_i\rvert\), the largest coordinate</dd>
<dt>Unit ball</dt><dd>a square</dd>
<dt>Direction</dt><dd>\(d^\ast = -\mathrm{sign}(g)\), a corner</dd>
<dt>Step</dt><dd>\(w \leftarrow w - \eta\,\mathrm{sign}(g)\): sign descent</dd>
</dl>

*What to look at:* $$d^\ast$$ jumps to a corner (when no entry of $$g$$ is zero), moving both weights by the same amount, whatever the magnitudes of the gradient's entries.

</div>

<div markdown="1">

![Max norm: the steepest descent direction is a corner](/assets/posts/shape-of-a-step/p2fig2c_max.svg)

</div>

</div>

**A step is a size times a direction, and the norm decides the direction. One derivation, three norms, three optimizers: gradient descent, Newton and sign descent are three answers to "which norm measures a step?"**

<details markdown="1">
<summary><b>Going deeper: the general formula, and the small print on sign descent</b></summary>

For any norm, the penalty problem $$\min_\Delta g^\top\Delta + \frac{1}{2\eta}\lVert\Delta\rVert^2$$ splits into a direction and a size. The direction is $$d^\ast$$. The size, measured in that norm, is $$\eta\,\lVert g\rVert_*$$, where $$\lVert g\rVert_* = \max_{\lVert d\rVert\le 1} g^\top d$$ is called the **dual norm**: how much a unit step can change the linear forecast.

- Euclidean norm: the dual of the Euclidean norm is itself, so the step is $$-\eta\, g$$.
- Max norm: the dual of the max norm is the sum of absolute values, $$\lVert g\rVert_1$$, so the penalty problem gives $$-\eta\,\lVert g\rVert_1\,\mathrm{sign}(g)$$. Plain sign descent keeps the direction but fixes the size at $$\eta$$. That's the same as replacing the penalty with a hard rule, "take the best step with $$\lVert\Delta\rVert_\infty \le \eta$$."

</details>

---

## Question 1: why throwing away the gradient's magnitudes helps

Before sign descent, look at a simpler way to make the 100 disappear.

### A change of units

Suppose $$w_2$$ is a physical quantity, and we decide to measure it in different units: define the new coordinate $$u_2 = 10\, w_2$$, so one unit of $$u_2$$ is a tenth of a unit of $$w_2$$, and write the weights as $$u = (w_1,\ u_2)$$. This changes nothing about the problem:

- **The loss function is the same.** Every weight vector has the same loss value as before; we have only rewritten $$L$$ in terms of $$u$$:

  $$
  L = \tfrac{1}{2}\left(w_1^2 + 100\, w_2^2\right) =
  \tfrac{1}{2}\left(w_1^2 + u_2^2\right).
  $$

- **The minimizer is the same point**, $$w^\ast = (0, 0)$$, which in the new coordinates is $$u^\ast = (0, 0)$$.

What changes is how $$L$$ is expressed in the coordinates, and with it two things we can compute:

- **The Hessian.** In $$(w_1, w_2)$$ it is $$\mathrm{diag}(1, 100)$$, so $$\kappa = 100$$. In $$(w_1, u_2)$$ it is the identity, so $$\kappa = 1$$.
- **The level sets** $$\{L = c\}$$. In $$(w_1, w_2)$$ they are ellipses $$w_1^2 + 100\, w_2^2 = 2c$$, with semi-axes $$\sqrt{2c}$$ and $$\sqrt{2c}/10$$. In $$(w_1, u_2)$$ they are circles $$w_1^2 + u_2^2 = 2c$$ of radius $$\sqrt{2c}$$.

Now run gradient descent in each set of coordinates. In the boxes below, <span class="frame-old">blue</span> means the math is written in the original coordinates $$w$$, and <span class="frame-new">green</span> means the new coordinates $$u$$:

<div class="side-by-side" markdown="1">

<div class="box-compare gd" markdown="1">

**Original units** $$w = (w_1,\ w_2)$$

$$
\begin{aligned}
L &= \tfrac{1}{2}\left(w_1^2 + 100\, w_2^2\right) \\
g &= (w_1,\ {\color{#d4561c}{100}}\, w_2) \\
w_1 &\leftarrow (1-\eta)\, w_1 \\
w_2 &\leftarrow (1-{\color{#d4561c}{100}}\,\eta)\, w_2
\end{aligned}
$$

Converges only for $$\eta < 0.02$$. Best: **346 steps**.

</div>

<div class="box-compare new" markdown="1">

**New units** $$u = (w_1,\ 10\, w_2)$$

$$
\begin{aligned}
L &= \tfrac{1}{2}\left(w_1^2 + u_2^2\right) \\
g_u &= (w_1,\ u_2) \\
w_1 &\leftarrow (1-\eta)\, w_1 \\
u_2 &\leftarrow (1-\eta)\, u_2
\end{aligned}
$$

Converges for $$\eta < 2$$. With $$\eta = 1$$: **one step**.

</div>

</div>

Same loss function, same minimizer, same algorithm: only the coordinates in which the gradient is computed differ. To compare the two steps, write both in the original weights $$w$$:

<div class="side-by-side" markdown="1">

<div class="box-compare gd" markdown="1">

**Original units, in $$w$$**

$$
\begin{aligned}
\Delta_1 &= -\eta\, w_1 \\
\Delta_2 &= -\eta \cdot {\color{#d4561c}{100}}\, w_2 \\[4pt]
\Delta &= -\eta\,(g_1,\ g_2)
\end{aligned}
$$

The step follows $$-g$$, with the 100 included.

</div>

<div class="box-compare gd" markdown="1">

**New units, translated back to $$w$$**

$$
\begin{aligned}
\Delta_1 &= -\eta\, w_1 \\
10\,\Delta_2 &= -\eta\, u_2 = -\eta \cdot 10\, w_2
\;\Rightarrow\; \Delta_2 = -\eta\, w_2 \\[4pt]
\Delta &= -\eta\,\left(g_1,\
\tfrac{g_2}{{\color{#d4561c}{100}}}\right)
\end{aligned}
$$

The step divides the 100 out of $$g_2$$.

</div>

</div>

In the language of the previous section: gradient descent uses the Euclidean norm, $$\lVert\Delta\rVert_2 = \sqrt{\Delta_1^2 + \Delta_2^2}$$, which counts a change of 1 in $$w_1$$ and a change of 1 in $$w_2$$ as the same size. Switching to the units $$u_2 = 10\, w_2$$ is the same as keeping the original weights but measuring steps with a different norm:

$$
\lVert \Delta \rVert_D = \sqrt{\Delta_1^2 + (10\,\Delta_2)^2} ,
$$

with $$D$$ for *diagonal*: it is $$\sqrt{\Delta^\top D\,\Delta}$$ with the diagonal matrix $$D = \mathrm{diag}(1, 100)$$, which rescales each weight on its own. Under it, a change of 0.1 in $$w_2$$ counts as much as a change of 1 in $$w_1$$. Steepest descent under $$\lVert\cdot\rVert_D$$ is exactly the new-units step above: the penalty problem from the previous section gives the step $$\Delta = -\eta\,(g_1,\ g_2/100) = -\eta\,(w_1, w_2)$$. So the Euclidean norm, which treats every weight as if it were in the same units, is a choice we made implicitly, and on our loss function it is the whole difference between 346 steps and one.

![Choosing units is choosing a norm](/assets/posts/shape-of-a-step/p2fig1_units.svg)
*Both panels: the same loss function, the same weights $$w = (0.8,\ 0.06)$$ and the same gradient $$g = (0.8,\ 6)$$. Only the norm changes, and with it the unit ball (dashed) and the chosen direction (blue). Left: under $$\lVert\cdot\rVert_2$$ the chosen direction is $$-g$$ itself, 78° from the direction toward $$w^\ast$$ (green). Right: under $$\lVert\cdot\rVert_D$$, whose unit ball has the same shape as the level sets of $$L$$, it points straight at $$w^\ast$$.*

Start with $$-g$$: it is the same vector in both panels, yet the two steps point 78° apart. Every step gets the same **budget**, size 1, and the norm decides what each move spends. Under $$\lVert\cdot\rVert_2$$ every unit of movement costs the same, so the best direction is $$-g$$. Under $$\lVert\cdot\rVert_D$$, a move in $$w_2$$ costs ten times as much as the same move in $$w_1$$, and $$-g = (-0.8,\ -6)$$ is mostly a move in $$w_2$$: it spends the budget almost at once, and the linear forecast falls by only about 0.61. A direction that leans toward $$w_1$$ drops the loss less per unit moved, but it is cheap, so the same budget buys a longer step, and the forecast falls by 1, the most any step of size 1 can achieve.

**The gradient says how fast the loss drops along each direction; the norm says what each direction costs. The best step is the biggest drop a fixed budget can buy, so the same gradient under a different norm gives a different step.**

### The ideal norm

**Why one step is possible.** The norm $$\lVert\cdot\rVert_D$$ wins because its unit ball has the same shape as the level sets of $$L$$. Measured in that norm, the steepest descent direction points straight at the minimizer. That is no coincidence: on our loss function, $$D = \mathrm{diag}(1, 100)$$ is exactly the Hessian, so $$\lVert\cdot\rVert_D$$ is the H-norm from the previous section, and gradient descent in the new units is Newton's method in disguise.

**The condition number measures a mismatch in shape.** Part 1's $$\kappa$$, the largest curvature divided by the smallest, decided how many steps gradient descent needed. But curvature is a change in slope per unit of step, so it depends on how steps are measured, and so does $$\kappa$$. Draw the level sets in coordinates the norm treats as equal: under $$\lVert\cdot\rVert_2$$, in $$(w_1, w_2)$$, they are ellipses 10 times longer than wide, and $$\kappa = 100$$; under $$\lVert\cdot\rVert_D$$, in $$(w_1, u_2)$$, they are circles, and $$\kappa = 1$$. So $$\kappa$$ is not a property of the loss alone. It measures how badly the norm's unit ball fits the level sets, and a perfect fit makes it 1.

**A per-weight norm can stretch, but it cannot turn.** To fit the level sets, a unit ball has to get two things right: which way its axes point (along the Hessian's eigenvectors) and how long each one is (short where the curvature is large). Call a norm **per-weight** if it measures each weight's change on its own scale, so its unit ball is symmetric about every coordinate axis; $$\lVert\cdot\rVert_D$$ and the max norm are both per-weight. Such a norm can set the lengths, but its axes stay fixed along the coordinate axes. So it fits only when the Hessian's eigenvectors already lie along the coordinate axes, as they do here. Keep this limit in mind: Question 2 is what happens when it bites.

**Finding the right norm in general.** On our quadratic loss the H-norm fits everywhere; on any other loss it fits only near the current weights (the box below says why). Either way, as the Newton row showed, $$H$$ is far too big to use directly. So practical optimizers settle for a cheap norm that doesn't need the Hessian: the next post's are per-weight, like $$\lVert\cdot\rVert_D$$, and Muon, in Part 4, chooses a norm for each weight matrix.

**Choosing units is choosing a norm, and κ measures the mismatch between the norm's unit ball and the level sets. The H-norm removes it: exactly on a quadratic loss, and only near the current weights on any other. A per-weight norm can match the lengths of the level sets' axes, but not their directions.**

<details markdown="1">
<summary><b>Going deeper: other losses, saddle points, and κ for any per-weight norm</b></summary>

**Ideal everywhere, or only nearby?** On our loss function the H-norm's unit ball matches the level sets everywhere only because the loss is quadratic: its curvature is the same at every point, so one norm fits the whole loss, and one Newton step lands on the minimizer. Real losses are not quadratic, so the best norm is the H-norm *at the current weights*. It fits the level sets only nearby and has to be measured again after every step, and far from a minimizer Newton can overshoot.

**Saddle points.** Where some curvature is zero or negative, as at a saddle point, $$\Delta^\top H\Delta$$ can be zero or negative for $$\Delta \ne 0$$, and the H-norm stops being a norm. A common fix adds a multiple of the identity, using $$H + \mu I$$ with $$\mu > -\lambda_{\min}(H)$$, which makes every curvature positive.

**κ under a per-weight norm.** Under $$\lVert\Delta\rVert_D = \sqrt{\Delta^\top D\,\Delta}$$, the condition number that sets gradient descent's speed is that of $$D^{-1/2} H D^{-1/2}$$, the Hessian written in the new units.

</details>

### Sign descent does the same, without knowing the 100

The change of units needed us to know the curvature 100. Sign descent does not. It relies on one feature of our loss function: the bowl **lines up with the axes**. Its highest curvature is along $$w_2$$ and its lowest along $$w_1$$, so its level sets are untilted ellipses (left picture below). In matrix terms, the Hessian $$H = \mathrm{diag}(1, 100)$$ is *diagonal*: its eigenvectors point along the coordinate axes. Nothing mixes the two weights, so each gradient entry is its own weight times the curvature along that weight: $$g_1 = 1 \cdot w_1$$ and $$g_2 = 100 \cdot w_2$$.

<div class="side-by-side" markdown="1">

<div markdown="1">

<svg aria-label="Level sets lined up with the axes" role="img" style="display:block" viewBox="0 0 320 200" width="100%">
<defs><marker id="arrAligned" markerHeight="7" markerWidth="7" orient="auto-start-reverse" refX="9" refY="5" viewBox="0 0 10 10"><path d="M0,0 L10,5 L0,10 z" fill="#191919"></path></marker></defs>
<text fill="#191919" font-size="13" font-weight="600" text-anchor="middle" x="160" y="16">Diagonal
H: lined up with the axes</text>
<line stroke="#d0d0d0" x1="20" x2="300" y1="105" y2="105"></line><line stroke="#d0d0d0" x1="160" x2="160" y1="32" y2="190"></line>
<text fill="#666" font-size="12" x="304" y="109">w₁</text><text fill="#666" font-size="12" x="166" y="40">w₂</text>
<g fill="none" stroke="#257de0" stroke-width="1.2"><ellipse cx="160" cy="105" rx="120" ry="36"></ellipse><ellipse cx="160" cy="105" rx="80" ry="24"></ellipse><ellipse cx="160" cy="105" rx="40" ry="12"></ellipse></g>
<line marker-end="url(#arrAligned)" stroke="#191919" stroke-width="1.6" x1="160" x2="270" y1="105" y2="105"></line>
<line marker-end="url(#arrAligned)" stroke="#191919" stroke-width="1.6" x1="160" x2="160" y1="105" y2="62"></line>
<text fill="#191919" font-size="12" text-anchor="end" x="270" y="124">curvature 1</text>
<text fill="#191919" font-size="12" x="166" y="66">curvature 100</text>
</svg>

</div>

<div markdown="1">

<svg aria-label="Level sets tilted by a 30 degree rotation" role="img" style="display:block" viewBox="0 0 320 200" width="100%">
<defs><marker id="arrTilted" markerHeight="7" markerWidth="7" orient="auto-start-reverse" refX="9" refY="5" viewBox="0 0 10 10"><path d="M0,0 L10,5 L0,10 z" fill="#191919"></path></marker></defs>
<text fill="#191919" font-size="13" font-weight="600" text-anchor="middle" x="160" y="16">Rotated
30°: tilted, H not diagonal</text>
<line stroke="#d0d0d0" x1="20" x2="300" y1="105" y2="105"></line><line stroke="#d0d0d0" x1="160" x2="160" y1="32" y2="190"></line>
<text fill="#666" font-size="12" x="304" y="109">w₁</text><text fill="#666" font-size="12" x="166" y="40">w₂</text>
<g transform="rotate(-30 160 105)"><g fill="none" stroke="#257de0" stroke-width="1.2"><ellipse cx="160" cy="105" rx="120" ry="36"></ellipse><ellipse cx="160" cy="105" rx="80" ry="24"></ellipse><ellipse cx="160" cy="105" rx="40" ry="12"></ellipse></g>
<line marker-end="url(#arrTilted)" stroke="#191919" stroke-width="1.6" x1="160" x2="270" y1="105" y2="105"></line>
<line marker-end="url(#arrTilted)" stroke="#191919" stroke-width="1.6" x1="160" x2="160" y1="105" y2="62"></line></g>
<text fill="#191919" font-size="12" x="242" y="70">curvature 1</text>
<text fill="#191919" font-size="12" text-anchor="end" x="140" y="56">curvature 100</text>
</svg>

</div>

</div>

*The same bowl twice, with its level sets in blue and its directions of highest and lowest curvature (the Hessian's eigenvectors) in black; the stretch is drawn smaller than the real 10 to 1 so the shapes stay visible. Left: our loss function, lined up with the axes. Right: after a rotation the bowl is tilted, the Hessian has non-zero entries off the diagonal, and each gradient entry mixes both weights; that is Question 2's case.*

The curvatures 1 and 100 are positive, and multiplying by a positive number changes a number's **magnitude** but never its **sign**. (The positive number here is the curvature, not the learning rate $$\eta$$, which only enters later, in the step.) So the curvature shows up only in the magnitude of each entry, $$\lvert g_2\rvert = 100\,\lvert w_2\rvert$$. The sign of each entry is the sign of its weight, $$\mathrm{sign}(g_2) = \mathrm{sign}(w_2)$$, and it says only which side of the minimizer that weight is on. Sign descent keeps the sign and discards the magnitude, so the curvature never reaches its step:

<div class="box-algorithm" markdown="1">

**Sign descent.** Repeat:

1. Compute the gradient $$g = \nabla L(w)$$.
2. Update $$w \leftarrow w - \eta\,\mathrm{sign}(g)$$, with the sign taken entry by entry.

</div>

On our loss function $$\mathrm{sign}(g) = \mathrm{sign}(w)$$, so the update is $$w \leftarrow w - \eta\,\mathrm{sign}(w)$$: it does not contain the 100 at all. Sign descent moves on this loss function exactly as it would on $$\tfrac{1}{2}(a\, w_1^2 + b\, w_2^2)$$ for any $$a, b > 0$$, for instance on $$\tfrac{1}{2}(w_1^2 + w_2^2)$$, whose level sets are circles. So sign descent gets the benefit of round level sets without having to know the 100.

**Pause and predict:** in Part 1, the high-curvature weight capped the learning rate at 0.02 for both weights. What caps it now?

Nothing about the curvature. **That answers Question 1:** when the Hessian is diagonal, the magnitudes $$\lvert g_i\rvert$$ carry the curvature, and the signs carry only which side of $$w^\ast$$ each weight is on. Throwing away the magnitudes throws away the curvature, so the condition number stops mattering: raise the larger curvature from 100 to 10,000, so that $$\kappa = 10{,}000$$, and sign descent takes exactly the same path, while gradient descent needs about 100 times more steps.

Three differences from the change of units remain.

**It still takes many steps.** The change of units reaches $$w^\ast$$ in one step. Sign descent does not, because its direction is always a corner of the square: $$d^\ast = -\mathrm{sign}(w)$$ points straight at $$w^\ast$$ only when $$\lvert w_1\rvert = \lvert w_2\rvert$$. Every weight moves by the same $$\eta$$, whatever its distance from zero.

**The learning rate now trades speed for accuracy.** Sign descent cannot blow up, since every step has max-norm size exactly $$\eta$$, but it never settles either: a fixed step does not shrink near the minimizer. Started at $$(1, 1)$$ with $$\eta = 0.03$$, both weights end up hopping between $$0.01$$ and $$-0.02$$ forever. So in practice the learning rate shrinks on a schedule; with one tuned for this loss function, sign descent gets the 95 steps from Observation 1.

**It relies on the Hessian being diagonal.** $$\mathrm{sign}(g_i) = \mathrm{sign}(w_i)$$ holds because each gradient entry depends on its own weight only. Rotate the coordinates and that fails, which is Question 2.

**Steepest descent under the max norm drops the gradient's magnitudes, and with them the curvature, as long as each gradient entry depends on one weight only. The price is a step that never shrinks by itself, so the learning rate trades speed against final accuracy.**

---

## Question 2: why a rotation hurts sign descent but not gradient descent

Question 1 ended on a condition: sign descent ignores the curvature only while each gradient entry is its own weight times a positive curvature. A rotation tilts the bowl (the right-hand picture in Question 1), and each gradient entry now mixes both weights. At most points the direction with 100 times the curvature dominates both entries, so it decides both signs. The figure shows what that does at one point.

![Why rotating the coordinates hurts sign descent](/assets/posts/shape-of-a-step/p2fig4_sign_rotation.svg)
*The same weights $$w = (0.754,\ 0.493)$$ on two losses with curvatures 1 and 100: lined up with the axes (left) and rotated by 30° (right). Dashed black lines: the Hessian's eigenvectors. Magenta: sign descent's step, to a corner of the max-norm unit ball (dashed square). Green: the direction toward $$w^\ast$$. Dotted: the current $$w_1$$. Left: the step is 12° from the direction toward $$w^\ast$$. Right: the step ends right of the dotted line, so $$w_1$$ grows, and it points 102° away from the direction toward $$w^\ast$$.*

At these weights, the lined-up loss has $$g = (0.75,\ 49.3)$$. Both entries are positive, like both weights, so the step $$-\mathrm{sign}(g) = (-1,\ -1)$$ moves both weights toward 0. The rotated loss has $$g = (-1.72,\ 4.78)$$: the high-curvature direction has made $$g_1$$ negative although $$w_1$$ is positive, so the step $$(+1,\ -1)$$ moves $$w_1$$ away from 0.

Gradient descent gets the same misleading entry: its step $$-\eta\, g$$ also increases $$w_1$$. But it moves $$w_1$$ by $$1.72\,\eta$$ and $$w_2$$ by $$4.78\,\eta$$, so the wrong-way move is the smaller one, and the step is 77° from the direction toward $$w^\ast$$: it still gets closer. Sign descent rounds every entry to $$\pm 1$$, so its wrong-way move in $$w_1$$ is as large as its move in $$w_2$$, and the step turns away from $$w^\ast$$. Steps like this one are what slow sign descent down: it needs about 460 steps in Observation 2, against gradient descent's 346.[^45]

In terms of norms, the answer to Question 2 is short. Rotating the coordinates rotates the unit ball. The Euclidean norm satisfies $$\lVert R\Delta\rVert_2 = \lVert\Delta\rVert_2$$ for every rotation $$R$$: a rotated disk is the same disk, so gradient descent is unaffected. The max norm does not: a rotated square is a different set, so the corner it picks, and sign descent's step, change.

This is the limit Question 1 found: the square and $$\lVert\cdot\rVert_D$$'s ellipse are both per-weight, so they can stretch along the coordinate axes but cannot turn. (For $$\lVert\cdot\rVert_D$$ it shows in matrix terms: rescaling each weight can turn a diagonal Hessian into the identity, but cannot remove the off-diagonal entries a rotation creates.) Neither a change of units nor sign descent can fix a rotated Hessian.

**Gradient descent's norm is invariant under rotations and the max norm is not. That is why rotating the coordinates changes nothing for gradient descent and slows sign descent down.**

---

## Where this leaves us

One idea explained both observations. An optimizer is steepest descent under a norm, and the norm decides the direction. Sign descent's max norm ignores the curvature while the Hessian is diagonal, and a rotated square is a different square, so a rotation breaks it.

|  | Euclidean norm | H-norm | Per-weight norms (max norm, $$\lVert\cdot\rVert_D$$) |
| --- | --- | --- | --- |
| **Current gradient** | gradient descent | Newton | sign descent |
| **Running average (momentum)** | momentum |  | **?** |

There is a hole in the table, and it is where most of deep learning trains. Nobody uses plain sign descent: people use **RMSProp** and **Adam**, which turn into sign descent when their averaging is switched off. So what does the averaging buy? Not anything about curvature. In real training every gradient is computed on a small random batch of data, so it is a noisy measurement. That is [Part 3](/2026/12/08/shape-of-a-step-3-noise.html).

[^45]: At 45° sign descent needs about 240 steps, still far from 95. The square's corners then point along the Hessian's eigenvectors, so each step moves along a single eigenvector, but the curvature still decides which one.

<!-- MathJax -->
<script type="text/javascript"
  src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.3/MathJax.js?config=TeX-AMS_CHTML">
</script>
