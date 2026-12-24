---
layout: post
title: "The Shape of a Step, Part 2: Measuring a Step with Norms"
date: 2026-12-07
---

{% include shape-of-a-step-style.html %}

Part 1 ended with Newton's method giving each weight its own learning rate on our bowl, at a cost of $$n^2$$ numbers. Can a cheap method measure steps differently and do part of that job?

We stay on [Part 1](/2026/12/06/shape-of-a-step-1-gradient-descent.html)'s bowl, $$L = \tfrac{1}{2}(w_1^2 + 100\, w_2^2)$$, with [its notation](/2026/12/06/shape-of-a-step-1-gradient-descent.html#the-setup); here $$g = (w_1,\ 100\, w_2)$$, $$H = \mathrm{diag}(1, 100)$$ and $$\kappa = 100$$.

---

## In this post, we will go over: {#in-this-post-we-will-go-over}

1. [In what units should w₂ be measured? Choosing units is choosing a norm](#in-what-units-should-w2-be-measured)
2. [Does rescaling survive a tilt? Newton is gradient descent in the coordinates where the bowl is round](#does-rescaling-survive-a-tilt)
3. [Can we rescale each weight without knowing the curvatures? Sign descent and the max norm](#rescaling-without-the-curvatures)
4. [Does the square survive a tilt?](#does-the-square-survive-a-tilt)
5. [Where this leaves us](#where-this-leaves-us)

---

## 1. In what units should w₂ be measured? <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#in-what-units-should-w2-be-measured}

Why should a change of 1 in $$w_2$$ count as much as a change of 1 in $$w_1$$? Part 1's gradient descent assumes it does: it chose its step by solving

$$
\min_{\Delta}\; g^\top \Delta \;+\; \frac{1}{2\eta}\lVert \Delta\rVert_2^2 ,
\qquad \lVert\Delta\rVert_2 = \sqrt{\Delta_1^2 + \Delta_2^2} ,
$$

and the Euclidean norm $$\lVert\cdot\rVert_2$$ gives both changes the same size. Nothing about the loss asks for that: it curves 100 times more strongly along $$w_2$$ than along $$w_1$$. So suppose we measure $$w_2$$ in different units, $$\tilde w_2 = c\, w_2$$. Then $$100\, w_2^2 = (100/c^2)\, \tilde w_2^2$$: scaling $$w_2$$ by $$c$$ scales its curvature by $$1/c^2$$, so $$c = \sqrt{100} = 10$$ makes it 1. Write the weights as $$\tilde w = (w_1,\ \tilde w_2)$$ with $$\tilde w_2 = 10\, w_2$$. Every weight vector keeps its loss,

$$
L = \tfrac{1}{2}\left(w_1^2 + 100\, w_2^2\right) =
\tfrac{1}{2}\left(w_1^2 + \tilde w_2^2\right),
$$

and the minimizer is the same point. What changes is the Hessian, because it is computed in the coordinates: in $$\tilde w$$ it is the identity and $$\kappa = 1$$. The level sets that are ellipses in $$w$$ are circles in $$\tilde w$$.

Now run gradient descent in each set of coordinates. In the boxes below, <span class="frame-old">blue</span> means the math is written in the original coordinates $$w$$, and <span class="frame-new">green</span> means the new coordinates $$\tilde w$$:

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

Converges only for $$\eta < 0.02$$, so the flat weight's factor $$1-\eta$$ stays above 0.98: Part 1's problem.

</div>

<div class="box-compare new" markdown="1">

**New units** $$\tilde w = (w_1,\ 10\, w_2)$$

$$
\begin{aligned}
L &= \tfrac{1}{2}\left(w_1^2 + \tilde w_2^2\right) \\
\tilde g &= (w_1,\ \tilde w_2) \\
w_1 &\leftarrow (1-\eta)\, w_1 \\
\tilde w_2 &\leftarrow (1-\eta)\, \tilde w_2
\end{aligned}
$$

Converges for $$\eta < 2$$. With $$\eta = 1$$: **one step**.

</div>

</div>

Same loss, same minimizer, same algorithm; only the coordinates differ. Translated back to $$w$$ (from $$10\,\Delta_2 = -\eta\, \tilde w_2 = -\eta \cdot 10\, w_2$$), the new-units step is $$\Delta = -\eta\,(g_1,\ g_2/100)$$: it divides the 100 out of $$g_2$$. With $$\eta = 1$$ this is $$-H^{-1}g$$, Part 1's Newton step.

### Choosing units chose a norm

Working in the units $$\tilde w$$ is the same as keeping the weights $$w$$ and measuring steps with

$$
\lVert \Delta \rVert_D = \sqrt{\Delta_1^2 + (10\,\Delta_2)^2} = \sqrt{\Delta^\top D\,\Delta},
\qquad D = \mathrm{diag}(1, 100),
$$

with $$D$$ for *diagonal*: a change of 0.1 in $$w_2$$ counts as much as a change of 1 in $$w_1$$. With this norm in the penalty, setting the gradient of $$g^\top\Delta + \frac{1}{2\eta}\Delta^\top D\,\Delta$$ to zero gives $$\Delta = -\eta\, D^{-1} g$$, exactly the new-units step. So the Euclidean norm, which treats every weight as if it were in the same units, is a choice we made implicitly, and on our loss it is the whole difference between Part 1's zigzag and one step. To compare norms in general we need two definitions.

<div class="box-definition" markdown="1">

A **norm** $$\lVert \cdot \rVert$$ gives every step $$\Delta$$ a **size** $$\lVert\Delta\rVert$$. The size is never negative and is zero only for $$\Delta = 0$$, it scales with the step ($$\lVert c\,\Delta\rVert = \lvert c\rvert\,\lVert\Delta\rVert$$), and it satisfies the triangle inequality $$\lVert\Delta + \Delta'\rVert \le \lVert\Delta\rVert + \lVert\Delta'\rVert$$. The norm's **unit ball** is the set of steps of size at most 1, $$\{\Delta : \lVert\Delta\rVert \le 1\}$$.

</div>

Every step is a size times a direction, $$\Delta = \alpha\, d$$ with $$\alpha = \lVert\Delta\rVert$$ and $$\lVert d\rVert = 1$$, and the forecast changes by $$g^\top\Delta = \alpha\, g^\top d$$. So for a given size, which direction should the step take? The one that makes $$g^\top d$$ most negative.

<div class="box-definition" markdown="1">

For $$g \ne 0$$, the **steepest descent direction** under a norm is

$$
d^\ast = \arg\min_{\lVert d\rVert = 1}\; g^\top d ,
$$

the direction of size 1 that decreases the linear forecast the most. An optimizer that steps along $$d^\ast$$ is **steepest descent under that norm**. The **penalty form** $$\min_\Delta\, g^\top\Delta + \frac{1}{2\eta}\lVert\Delta\rVert^2$$, which gradient descent and Newton's method solve, gives a step along $$d^\ast$$, because the penalty depends only on the size.

</div>

So $$d^\ast$$ is the point of the unit ball that reaches furthest in the direction of $$-g$$, and the shape of the unit ball decides where that point is. Here is our bowl under the two norms:

![Choosing units is choosing a norm](/assets/posts/shape-of-a-step/p2fig1_units.svg)
*The same gradient $$g = (0.8,\ 6)$$, at $$w = (0.8,\ 0.06)$$, under two norms: the Euclidean norm (left) picks $$-g$$, far off the direction toward $$w^\ast$$, while $$\lVert\cdot\rVert_D$$ (right) picks exactly that direction.*

Why do the two choices differ when $$-g$$ is the same vector in both panels? The rule is the same in both: among steps of size 1, take the one that lowers the forecast the most. Only what counts as size 1 differs. Under $$\lVert\cdot\rVert_D$$, a change in $$w_2$$ counts ten times as much as the same change in $$w_1$$, and $$-g$$ is mostly a change in $$w_2$$, so a step of size 1 along $$-g$$ is short. Leaning toward $$w_1$$ allows a longer step of the same size, and the best one points straight at $$w^\ast$$.

On our bowl $$D$$ is the Hessian. With any Hessian, the same two norms give Part 1's two optimizers:

<div class="side-by-side" markdown="1">

<div markdown="1">

**Euclidean norm → gradient descent**

<dl class="norm-spec">
<dt>Unit ball</dt><dd>a disk</dd>
<dt>Direction</dt><dd>\(d^\ast = -g/\lVert g\rVert_2\)</dd>
<dt>Step</dt><dd>\(\Delta = -\eta\, g\)</dd>
</dl>

</div>

<div markdown="1">

**H-norm → Newton**

<dl class="norm-spec">
<dt>Norm</dt><dd>\(\lVert \Delta \rVert_H = \sqrt{\Delta^\top H \Delta}\)</dd>
<dt>Unit ball</dt><dd>an ellipse shaped like the level sets of the second-order Taylor model</dd>
<dt>Direction</dt><dd>\(d^\ast = -H^{-1}g\,/\sqrt{g^\top H^{-1} g}\)</dd>
<dt>Step</dt><dd>\(\Delta = -\eta\, H^{-1} g\); Newton's step at \(\eta = 1\)</dd>
</dl>

</div>

</div>

<details markdown="1">
<summary><b>Going deeper: the size of the step in the penalty form, and the small print</b></summary>

For any norm, the penalty form gives the direction $$d^\ast$$ and the size $$\alpha = \eta\,\lVert g\rVert_*$$, where $$\lVert g\rVert_* = \max_{\lVert d\rVert\le 1} g^\top d$$ is the **dual norm**: the largest decrease of the linear forecast that a step of size 1 can achieve.

- Euclidean norm: its dual is itself, so the step is $$-\eta\, g$$.
- H-norm: its dual is $$\sqrt{g^\top H^{-1}g}$$, so the step is $$-\eta\, H^{-1}g$$. It is a norm only when every curvature is positive. Where some curvature is zero or negative, as at a saddle point, $$\Delta^\top H\Delta$$ can be zero or negative for $$\Delta \ne 0$$. A common fix uses $$H + \mu I$$ with $$\mu > -\lambda_{\min}(H)$$, which makes every curvature positive.

</details>

In short: **choosing units for the weights is choosing a norm, and the norm decides the step: steepest descent is gradient descent under the Euclidean norm and Newton's method under the H-norm.**

---

## 2. Does rescaling survive a tilt? <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#does-rescaling-survive-a-tilt}

Rescaling each weight on its own worked because our bowl's Hessian is diagonal (its eigenvectors are the coordinate axes). What if it is not? Tilt the bowl by 30°: the tilted loss is $$L(R^\top w)$$, with $$R$$ the rotation by 30°, and its Hessian is $$RHR^\top$$. Its curvatures are still 1 and 100, so κ is the same, but they lie along tilted axes, so $$RHR^\top$$ has non-zero entries off the diagonal. In a network, weights whose inputs are correlated give $$H$$ off-diagonal entries; a tilt is the simplest case of that.

<div class="side-by-side" markdown="1">

<div markdown="1">

<svg aria-label="Level sets of a loss whose Hessian is diagonal" role="img" style="display:block" viewBox="0 0 320 200" width="100%">
<defs><marker id="arrAligned" markerHeight="7" markerWidth="7" orient="auto-start-reverse" refX="9" refY="5" viewBox="0 0 10 10"><path d="M0,0 L10,5 L0,10 z" fill="#191919"></path></marker></defs>
<text fill="#191919" font-size="13" font-weight="600" text-anchor="middle" x="160" y="16">H diagonal</text>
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

<svg aria-label="Level sets of the same loss tilted by 30 degrees, whose Hessian is not diagonal" role="img" style="display:block" viewBox="0 0 320 200" width="100%">
<defs><marker id="arrTilted" markerHeight="7" markerWidth="7" orient="auto-start-reverse" refX="9" refY="5" viewBox="0 0 10 10"><path d="M0,0 L10,5 L0,10 z" fill="#191919"></path></marker></defs>
<text fill="#191919" font-size="13" font-weight="600" text-anchor="middle" x="160" y="16">Tilted 30°: H not diagonal</text>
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

*Level sets (blue) and the Hessian's eigenvectors (black), with the 10 to 1 stretch drawn smaller so the shapes stay visible. Left: our bowl, $$H$$ diagonal. Right: the same bowl tilted by 30°.*

Rescaling each weight on its own no longer makes this bowl round: it stretches along the coordinate axes, and the bowl's axes are not the coordinate axes. So first rotate the coordinates back by 30°, onto the bowl's own axes, the eigenvectors of its Hessian; there the Hessian is $$\mathrm{diag}(1, 100)$$ again. Then rescale the second coordinate by 10, as in §1, and the bowl is round. Gradient descent in these coordinates lands in one step, and translated back to $$w$$ its step is Newton's step, $$-(RHR^\top)^{-1} g$$.

![Rotate, then rescale: the coordinates that make a tilted bowl round](/assets/posts/shape-of-a-step/p2fig5_round_coordinates.svg)
*Rotate onto the bowl's eigenvectors, rescale each axis by √λ, and the bowl is round: gradient descent there points straight at w\*, which is Newton's method. (Drawn with curvatures 1 and 9 so the shape is visible.)*

In general, write the Hessian as $$H = Q\Lambda Q^\top$$, with its eigenvectors in the columns of $$Q$$ and its curvatures on the diagonal of $$\Lambda$$. In the coordinates $$z = \Lambda^{1/2} Q^\top w$$ (rotate by $$Q^\top$$, then rescale) the bowl is round, and gradient descent's step there, translated back to $$w$$, is $$-\eta\, H^{-1} g$$. Newton's method is gradient descent in the coordinates where the bowl is round.

### Rescaling without the rotation

What does the rescaling buy on its own, without the rotation? Keep only the diagonal of the Hessian, $$D = \mathrm{diag}(H)$$, and take steepest descent under $$\lVert\cdot\rVert_D$$: the step $$-\eta\, D^{-1} g$$ gives each weight $$w_i$$ its own learning rate $$\eta/H_{ii}$$. We'll call this the **diagonal method**. It needs $$n$$ numbers instead of $$n^2$$, and on our bowl, where $$\mathrm{diag}(H) = H$$, it is Newton's method. Tilted by 30°, the bowl stays nearly as far from round: the ratio of the largest to the smallest curvature in the rescaled coordinates (called $$\kappa_D$$ below) falls only from 100 to about 75, and no other positive diagonal $$D$$ does better. At 45° it does not fall at all.[^diag45]

<details markdown="1">
<summary><b>Going deeper: κ in the chosen coordinates</b></summary>

For any positive definite $$D$$, steepest descent under $$\lVert\Delta\rVert_D = \sqrt{\Delta^\top D\,\Delta}$$ is gradient descent in the coordinates $$D^{1/2} w$$, where the Hessian is $$D^{-1/2} H D^{-1/2}$$. Its eigenvalues are the curvatures that set the speed, so the condition number that counts is $$\kappa_D = \lambda_{\max}/\lambda_{\min}$$ of $$D^{-1/2} H D^{-1/2}$$: how far from round the bowl is in the chosen coordinates. Part 1's κ is $$\kappa_I$$, the Euclidean norm's, and $$D = H$$ gives $$\kappa_D = 1$$, which is Newton.

For a diagonal $$D$$, $$\kappa_D = 1$$ is out of reach when the tilt is not a multiple of 90°: then $$RHR^\top$$ has non-zero off-diagonal entries, $$D^{-1/2}(RHR^\top)D^{-1/2}$$ multiplies each by a positive number, so they stay non-zero, while $$\kappa_D = 1$$ needs a multiple of the identity. At 30°, $$D = \mathrm{diag}(RHR^\top)$$ gives $$\kappa_D \approx 75.5$$, and a search over all positive diagonal $$D$$ finds the same minimum.

</details>

Put together: **changing coordinates is changing the norm. Rotating onto the eigenvectors and then rescaling makes any bowl round, and gradient descent there is Newton's method; rescaling alone, the diagonal method, makes the bowl round only when $$H$$ is diagonal.**

---

## 3. Can we rescale each weight without knowing the curvatures? <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#rescaling-without-the-curvatures}

Even when $$H$$ is diagonal, the diagonal method needs each weight's curvature $$H_{ii}$$, and computing the gradient does not give it to us. Is there a rescaling we can read off the gradient itself?

On our bowl nothing mixes the two weights: each gradient entry is its weight times its curvature, $$g_1 = 1 \cdot w_1$$ and $$g_2 = 100 \cdot w_2$$. Dividing each entry by its curvature gives $$w$$, and $$-w$$ is Newton's step. We don't have the curvature, but we do have each entry's magnitude, $$\lvert g_i\rvert = \lambda_i \lvert w_i\rvert$$. Dividing each entry by its own magnitude,

$$
\frac{g_i}{\lvert g_i\rvert} = (g_i^2)^{-1/2}\, g_i = \mathrm{sign}(g_i),
$$

removes the curvature, and the weight's distance from the minimizer with it, and leaves a sign. The optimizer that steps along these signs is **sign descent**.

<div class="box-algorithm" markdown="1">

**Sign descent.** Repeat:

1. Compute the gradient $$g = \nabla L(w)$$.
2. Update $$w \leftarrow w - \eta\,\mathrm{sign}(g)$$, with the sign taken entry by entry.

</div>

This is Adam with $$\beta_1 = \beta_2 = 0$$ and $$\epsilon = 0$$. Adam's step is $$-\eta\, m/\sqrt{v}$$ entry by entry, with $$m$$ a running average of gradients and $$v$$ a running average of their squares; with both averages switched off, $$m = g$$ and $$v = g^2$$, and the step becomes $$-\eta\, g/\sqrt{g^2} = -\eta\,\mathrm{sign}(g)$$. [Part 3](/2026/12/08/shape-of-a-step-3-noise.html) puts the averages back.

Is sign descent steepest descent under some norm? It is, once we cap the step's size instead of penalizing it. The **limit form** of steepest descent is $$\min_\Delta\, g^\top\Delta$$ subject to $$\lVert\Delta\rVert \le \eta$$; its step is $$\eta\, d^\ast$$, size exactly $$\eta$$. Under the max norm it is sign descent.

<div class="fig-row" markdown="1">

<div markdown="1">

**Max norm → sign descent**

<dl class="norm-spec">
<dt>Norm</dt><dd>\(\lVert\Delta\rVert_\infty = \max_i \lvert\Delta_i\rvert\), the largest entry in absolute value</dd>
<dt>Unit ball</dt><dd>a square</dd>
<dt>Direction</dt><dd>\(d^\ast = -\mathrm{sign}(g)\), a corner</dd>
<dt>Step</dt><dd>limit form, \(\lVert\Delta\rVert_\infty \le \eta\): \(\Delta = -\eta\,\mathrm{sign}(g)\), sign descent</dd>
</dl>

*What to look at:* the dashed grey arrow is $$-g$$, and $$d^\ast$$ (black) jumps to a corner. Maximizing $$-g^\top d = -\sum_i g_i d_i$$ over $$\lvert d_i\rvert \le 1$$ gives $$d_i = -\mathrm{sign}(g_i)$$ (when no entry of $$g$$ is zero), so every weight moves by the same amount, whatever the magnitudes of the gradient's entries.

</div>

<div markdown="1">

![Max norm: the unit ball is a square, and the steepest descent direction is a corner](/assets/posts/shape-of-a-step/p2fig2c_max.svg)

</div>

</div>

(The penalty form gives the same direction with size $$\eta\,\lVert g\rVert_1$$, where $$\lVert g\rVert_1 = \sum_i \lvert g_i\rvert$$ is the max norm's dual norm.) The square is the first norm in this post that does not come from a linear change of coordinates: such a change turns the disk into an ellipse, never into a square, so sign descent is not gradient descent in any linear coordinates.

What does it do on our bowl? The curvatures are positive, and multiplying by a positive number never changes a sign, so $$\mathrm{sign}(g_i) = \mathrm{sign}(w_i)$$: the sign says only which side of the minimizer $$w_i$$ is on. Each step therefore moves every weight a distance $$\eta$$ in the direction of its minimizer value (past it when $$\lvert w_i\rvert < \eta$$), whatever its curvature. Sign descent takes the same steps on $$\tfrac{1}{2}(a\, w_1^2 + b\, w_2^2)$$ for any $$a, b > 0$$, the round bowl included, and the steep weight caps no learning rate.

The curvature has dropped out, and what is left to choose is the distance. To isolate κ, give sign descent a schedule that knows only the starting distance: halve the learning rate every step, $$\eta = 1/2, 1/4, 1/8, \dots$$ (a fairly tuned schedule is in the footnote[^sign]). A fixed $$\eta$$ would not settle, because the step does not shrink near the minimizer: once a weight is within $$\eta$$ of 0, it crosses 0 at every step. With the halving schedule, from any start with every $$\lvert w_i\rvert \le 1$$, each weight is bisected: $$\lvert w_i^{(t)}\rvert \le 2^{-t}$$, at any κ.

So: **when $$H$$ is diagonal, the curvatures only rescale the gradient's entries, and sign descent's step ignores every positive rescaling: each weight moves the same distance toward the minimizer, and κ stops mattering.**

---

## 4. Does the square survive a tilt? <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#does-the-square-survive-a-tilt}

§3 used one fact: with $$H$$ diagonal, $$\mathrm{sign}(g_i)$$ says which side of the minimizer $$w_i$$ is on. On a tilted bowl each gradient entry mixes several weights. Can a per-weight method still give the step a tilted bowl needs? Two definitions make the question precise. Call a norm **per-weight** if flipping the sign of any one entry of $$\Delta$$ does not change $$\lVert\Delta\rVert$$; the max norm, every $$\lVert\cdot\rVert_D$$ with diagonal $$D$$ (the diagonal method's), and the Euclidean norm are per-weight. And say a step **moves $$w_i$$ uphill along its own coordinate** if $$\Delta_i\, g_i > 0$$: by the forecast, that change of $$w_i$$ alone would raise the loss.

<div class="box-derivation" markdown="1">

**Claim.** A per-weight norm's steepest descent step never moves a weight uphill along its own coordinate. Newton's step on a tilted bowl sometimes must.

**Proof.** Suppose $$d^\ast$$ had $$d^\ast_i\, g_i > 0$$. Flip the sign of $$d^\ast_i$$: the norm keeps the same size, and $$g^\top d$$ drops by $$2\, d^\ast_i g_i > 0$$, so $$d^\ast$$ was not the minimizer. For Newton, the figure below gives a point where its step moves $$w_1$$ uphill along its own coordinate.

</div>

So no per-weight norm, the Euclidean one included, gives Newton's step at every point of a tilted bowl. Here is that point.

![Why tilting the bowl hurts sign descent](/assets/posts/shape-of-a-step/p2fig4_sign_rotation.svg)
*Same weights $$w = (0.754,\ 0.493)$$. With $$H$$ diagonal (left), sign descent's step points close to the direction toward $$w^\ast$$. Tilt the bowl 30° (right) and it points more than 90° away and moves away from $$w^\ast$$, while gradient descent's step stays within 90° and still gets closer.*

With $$H$$ diagonal, these weights have $$g = (0.75,\ 49.3)$$. Both entries are positive, like both weights, so the step $$-\mathrm{sign}(g) = (-1,\ -1)$$ moves both weights toward 0. Tilted, $$g = (-1.72,\ 4.78)$$: the steep direction has made $$g_1$$ negative although $$w_1$$ is positive. Newton's step, $$-w = (-0.754,\ -0.493)$$, moves $$w_1$$ uphill along its own coordinate, as it must to reach $$w^\ast$$. Sign descent cannot, so its step $$(+1,\ -1)$$ moves $$w_1$$ away from 0.

Gradient descent cannot either: its step $$-\eta\, g$$ also increases $$w_1$$. But it moves $$w_1$$ by $$1.72\,\eta$$ and $$w_2$$ by $$4.78\,\eta$$, so the wrong-way move is the smaller one. A short enough step gets closer to $$w^\ast$$ exactly when it is less than 90° from the direction toward $$w^\ast$$, and on any bowl gradient descent's step is: $$(w^\ast - w)^\top(-g) = (w - w^\ast)^\top H\,(w - w^\ast) > 0$$. Here it is 77° from that direction. Sign descent rounds every entry to $$\pm 1$$, so its wrong-way move in $$w_1$$ is as large as its move in $$w_2$$, and its step is 102° from it: it moves away. Over a whole run, steps like this one cost sign descent its advantage:

![Sign descent and gradient descent on the diagonal and the tilted bowl](/assets/posts/shape-of-a-step/fig7_sign_tilt.svg)
*With H diagonal, sign descent (magenta, halving learning rate) gets 1000 times closer in a handful of steps while gradient descent (blue) zigzags. Tilted 30°, sign descent with the best shrinking schedule we found falls behind gradient descent, whose progress is the same on both bowls. Right: the largest distance to w\* from each step on (log scale).*

Why is gradient descent's progress the same on both bowls? On the tilted bowl the gradient at $$Rw$$ is $$Rg$$, so gradient descent's step from $$Rw$$ is $$R$$ times its step from $$w$$, and its whole run is the run with $$H$$ diagonal, rotated. That holds because $$\lVert R\Delta\rVert_2 = \lVert\Delta\rVert_2$$ for every rotation $$R$$: a rotated disk is the same disk, and up to a constant multiple the Euclidean norm is the only norm that every rotation leaves unchanged. The only orthogonal maps that leave the max norm unchanged are sign flips and permutations of entries (in 2D, the rotations among them are those by multiples of 90°). Sign descent's step turns with those maps and no others.

**A per-weight norm's step never moves a weight uphill along its own coordinate, so it can be stretched to fit each weight's scale but cannot follow a tilt; sign descent's step can then point away from the minimizer, while gradient descent's step turns with every rotation.**

---

## 5. Where this leaves us <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#where-this-leaves-us}

So which way of measuring a step should an optimizer use? Part 1's map now has a third column. The rows say what the step is computed from; the columns say which norm measures it, and the last row how that norm picks the step's direction.

|  | Plain length (Euclidean norm) | The curvature (H-norm) | Per weight (max norm) |
| --- | --- | --- | --- |
| **Current gradient** | gradient descent | Newton's method | sign descent |
| **Running sum or average of past gradients** | momentum | — | **?** |
| *Direction* | *keeps the direction of $$-g$$* | *turns $$-g$$ by the curvature* | *normalizes each entry* |

Two questions are still open. First, the **?**. Real gradients are noisy, and sign descent normalizes one noisy reading at a time: what does averaging past gradients do there? That cell is where most networks train, with Adam, and it is [Part 3](/2026/12/08/shape-of-a-step-3-noise.html). Second, a layer's weights form a matrix, and rotating the layer's input and output bases changes the coordinates of its entries, a tilt of a special kind. Gradient descent's step turns with such a rotation; sign descent's does not. Is there a normalization that such a rotation cannot spoil? That is [Part 4](/2026/12/09/shape-of-a-step-4-muon.html).

**A norm says what a step of size 1 is, and that choice decides the step. The H-norm turns the step with the curvature, at a cost of $$n^2$$ numbers; the Euclidean norm keeps the gradient's direction at any tilt; the max norm normalizes each entry for free, which removes κ when $$H$$ is diagonal and loses to gradient descent under a generic tilt such as 30°.**

[^diag45]: Rotated by 45°, our bowl has $$RHR^\top = \begin{pmatrix} 50.5 & -49.5 \\ -49.5 & 50.5 \end{pmatrix}$$. Its two diagonal entries are equal, so $$D = \mathrm{diag}(RHR^\top)$$ is a multiple of the identity and rescales nothing: the diagonal method becomes gradient descent with $$\eta = 1/50.5 = 2/101$$, exactly gradient descent at its best learning rate.
[^sign]: Counts: with the halving schedule, sign descent gets 1000 times closer in a median of 10 steps at both $$\kappa = 100$$ and $$\kappa = 10{,}000$$ (gradient descent: 346 and 34,539). Tilted 30°, the best schedule found needs about 380 (gradient descent: 346). At 45° it needs about 77 and beats gradient descent again, because the square's corners then point along the Hessian's eigenvectors; that is a special alignment, while 30° is a generic tilt. Protocol: the median over 200 random starting points of length 1 (seed 1). Step $$t$$ ($$t = 0, 1, \dots$$) uses the learning rate $$\eta_0\gamma^t$$; a run counts the steps until $$\lVert w^{(t)}\rVert$$ drops below $$1/1000$$ and stays there, and is capped at 3000 steps. The counts with $$H$$ diagonal use the halving schedule, $$\eta_0 = \gamma = 1/2$$. For the tilted bowls, one $$(\eta_0, \gamma)$$ per bowl comes from a coarse grid (36 log-spaced $$\eta_0$$ in $$[0.005, 2]$$; 48 values of $$\gamma$$ in $$[0.3, 0.9995]$$, with $$1-\gamma$$ log-spaced), refined at 30° ($$\eta_0 \in [0.03, 5]$$, $$\gamma \in [0.970, 0.990]$$; best $$\eta_0 \approx 0.62$$, $$\gamma \approx 0.98$$), excluding schedules that fail on any start. Fairness: gradient descent gets its best fixed learning rate, $$2/101$$. A schedule tuned to the curvatures would help it too ($$\eta = 1/100$$ and then $$\eta = 1$$ lands in 2 steps), but that needs the curvatures, while sign descent's halving schedule is the same for every κ. Tilted, sign descent loses even with its best schedule.

<!-- MathJax -->
<script type="text/javascript"
  src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.3/MathJax.js?config=TeX-AMS_CHTML">
</script>
