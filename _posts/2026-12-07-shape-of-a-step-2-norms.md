---
layout: post
title: "The Shape of a Step, Part 2: Measuring a Step with Norms"
date: 2026-12-07
---

{% include shape-of-a-step-style.html %}

Part 1 ended with two ways to measure a step: Newton's method measures it with the curvature, gradient descent with plain length. On our bowl, Newton's measure gives each weight its own learning rate, at a cost of $$n^2$$ numbers. Can a cheap method measure steps differently and do part of that job?

We stay on [Part 1](/2026/12/06/shape-of-a-step-1-gradient-descent.html)'s bowl, $$L = \tfrac{1}{2}(w_1^2 + 100\, w_2^2)$$, with [its notation](/2026/12/06/shape-of-a-step-1-gradient-descent.html#the-setup); here $$g = (w_1,\ 100\, w_2)$$, $$H = \mathrm{diag}(1, 100)$$ and $$\kappa = 100$$.

---

## In this post, we will go over: {#in-this-post-we-will-go-over}

1. [A step has a direction and a size, and the norm decides both](#direction-and-size)
2. [In what units should w₂ be measured? The norm whose unit ball matches the level sets](#in-what-units-should-w2-be-measured)
3. [Can we rescale each weight without knowing the curvature? Sign descent and the max norm](#rescaling-without-the-curvature)
4. [Does it survive a tilt? Rescaling is cheap, rotating is what costs](#does-it-survive-a-tilt)
5. [Where this leaves us](#where-this-leaves-us)

---

## 1. A step has a direction and a size, and the norm decides both <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#direction-and-size}

If we measure the step's size some other way, what changes about the step? Part 1's gradient descent chose its step by solving

$$
\min_{\Delta}\; g^\top \Delta \;+\; \frac{1}{2\eta}\lVert \Delta\rVert_2^2 ,
\qquad \lVert\Delta\rVert_2 = \sqrt{\Delta_1^2 + \Delta_2^2} ,
$$

and its penalty measures the step by its Euclidean length $$\lVert\cdot\rVert_2$$. First, what counts as a way of measuring size:

<div class="box-definition" markdown="1">

A **norm** $$\lVert \cdot \rVert$$ gives every step $$\Delta$$ a **size** $$\lVert\Delta\rVert$$. The size is never negative and is zero only for $$\Delta = 0$$, it scales with the step ($$\lVert c\,\Delta\rVert = \lvert c\rvert\,\lVert\Delta\rVert$$), and it satisfies the triangle inequality $$\lVert\Delta + \Delta'\rVert \le \lVert\Delta\rVert + \lVert\Delta'\rVert$$. The norm's **unit ball** is the set of steps of size at most 1, $$\{\Delta : \lVert\Delta\rVert \le 1\}$$.

</div>

Besides the Euclidean norm, we use the norms $$\lVert\Delta\rVert_D = \sqrt{\Delta^\top D\,\Delta}$$, one for each positive definite matrix $$D$$; their unit balls are ellipses.

Every step is a size times a direction, $$\Delta = \alpha\, d$$ with $$\alpha = \lVert\Delta\rVert$$ and $$\lVert d\rVert = 1$$, and the forecast changes by $$g^\top\Delta = \alpha\, g^\top d$$. So the question splits in two: which direction, and how far?

For a given size, the best direction is the one that makes $$g^\top d$$ most negative.

<div class="box-definition" markdown="1">

For $$g \ne 0$$, the **steepest descent direction** under a norm is

$$
d^\ast = \arg\min_{\lVert d\rVert = 1}\; g^\top d ,
$$

the direction of size 1 that decreases the linear forecast the most. An optimizer that steps along $$d^\ast$$ is **steepest descent under that norm**.

</div>

So $$d^\ast$$ is the point of the unit ball that reaches furthest in the direction of $$-g$$, and the shape of the unit ball decides where that point is:

<div class="side-by-side" markdown="1">

<div markdown="1">

![Euclidean norm: the unit ball is a disk, and the steepest descent direction is along minus g](/assets/posts/shape-of-a-step/p2fig2a_euclidean.svg)

</div>

<div markdown="1">

![An ellipse-shaped norm: the steepest descent direction turns away from minus g](/assets/posts/shape-of-a-step/p2fig2b_hnorm.svg)

</div>

</div>

*The same $$-g$$ (dashed grey) under two norms. Left: Euclidean, a disk; $$d^\ast$$ (black) points along $$-g$$. Right: $$\lVert\cdot\rVert_D$$ with $$D = \mathrm{diag}(1, 9)$$, an ellipse; $$d^\ast$$ turns away from $$-g$$. (This $$D$$ is the Hessian of a bowl with curvatures 1 and 9, which is why the panel marks that bowl's minimizer; §2 explains the connection.)*

How far the step goes depends on how its size enters the problem. There are two ways:

- **Penalty form**, $$\min_\Delta\, g^\top\Delta + \frac{1}{2\eta}\lVert\Delta\rVert^2$$. The penalty depends only on the size, so for every size the best direction is $$d^\ast$$, and minimizing $$\alpha\, g^\top d^\ast + \alpha^2/(2\eta)$$ over $$\alpha$$ gives $$\alpha = \eta\,\lVert g\rVert_*$$, where $$\lVert g\rVert_* = -g^\top d^\ast$$ is called the **dual norm** of $$g$$.
- **Limit form**, $$\min_\Delta\, g^\top\Delta$$ subject to $$\lVert\Delta\rVert \le \eta$$. Its step is $$\eta\, d^\ast$$, of size exactly $$\eta$$; only the direction depends on the norm. Part 4 uses this form.

In the penalty form, the two norms of the figure give:

<div class="side-by-side" markdown="1">

<div markdown="1">

**Euclidean norm → gradient descent**

<dl class="norm-spec">
<dt>Unit ball</dt><dd>a disk</dd>
<dt>Direction</dt><dd>\(d^\ast = -g/\lVert g\rVert_2\)</dd>
<dt>Size</dt><dd>\(\eta\,\lVert g\rVert_2\)</dd>
<dt>Step</dt><dd>\(\Delta = -\eta\, g\)</dd>
</dl>

</div>

<div markdown="1">

**Ellipse-shaped norm \(\lVert\cdot\rVert_D\)**

<dl class="norm-spec">
<dt>Unit ball</dt><dd>an ellipse</dd>
<dt>Direction</dt><dd>\(d^\ast = -D^{-1}g\,/\sqrt{g^\top D^{-1} g}\)</dd>
<dt>Size</dt><dd>\(\eta\sqrt{g^\top D^{-1} g}\)</dd>
<dt>Step</dt><dd>\(\Delta = -\eta\, D^{-1} g\)</dd>
</dl>

</div>

</div>

Part 1's Newton step is one of these, as §2 shows.

<details markdown="1">
<summary><b>Going deeper: the dual norm, and the small print</b></summary>

The dual norm can be written without $$d^\ast$$: $$\lVert g\rVert_* = \max_{\lVert d\rVert\le 1} g^\top d$$, the largest decrease of the forecast that a step of size 1 can achieve.

- Euclidean norm: its dual is itself, so the step is $$-\eta\, g$$.
- $$\lVert\cdot\rVert_D$$: its dual is $$\sqrt{g^\top D^{-1}g}$$, so the step is $$-\eta\, D^{-1}g$$. With $$D = H$$ (§2) this is a norm only when every curvature is positive. Where some curvature is zero or negative, as at a saddle point, $$\Delta^\top H\Delta$$ can be zero or negative for $$\Delta \ne 0$$. A common fix uses $$H + \mu I$$ with $$\mu > -\lambda_{\min}(H)$$, which makes every curvature positive.

</details>

**The norm decides both parts of the step: its unit ball sets the direction, and in the penalty form its dual norm sets the size.**

---

## 2. In what units should w₂ be measured? <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#in-what-units-should-w2-be-measured}

So which norm should we want on our bowl? The Euclidean norm counts a change of 1 in $$w_2$$ as much as a change of 1 in $$w_1$$, although the loss curves 100 times more strongly along $$w_2$$. Suppose we measure $$w_2$$ in tenths instead, $$\tilde w_2 = 10\, w_2$$, and run gradient descent in the coordinates $$\tilde w = (w_1,\ \tilde w_2)$$:

![Left: in the original units the bowl's level sets are ellipses, the Euclidean unit ball is a circle, and the steepest descent direction misses the minimizer. Right: in rescaled units the level sets are circles, the unit ball matches them, and the steepest descent direction points at the minimizer](/assets/posts/shape-of-a-step/p2fig0_units_round.svg)
*Measured in rescaled units, the bowl is round, the unit ball matches its level sets, and the steepest descent direction points at the minimizer. (Drawn with curvatures 1 and 9, so the rescaling is $$\tilde w_2 = 3\, w_2$$.)*

Why does the rescaling make the bowl round? Every weight vector keeps its loss,

$$
L = \tfrac{1}{2}\left(w_1^2 + 100\, w_2^2\right) =
\tfrac{1}{2}\left(w_1^2 + \tilde w_2^2\right),
$$

and the minimizer is the same point. What changes is the Hessian, because it is computed in the coordinates: scaling $$w_2$$ by $$c$$ scales its curvature by $$1/c^2$$, so $$c = 10$$ makes it 1. In $$\tilde w$$ the Hessian is the identity and $$\kappa = 1$$. The Euclidean direction $$-g/\lVert g\rVert_2$$ is perpendicular to the level set through the current point. On an ellipse that direction misses the centre, except at points on its axes (left panel); on a circle it points at the centre (right panel). So gradient descent in $$\tilde w$$ points at $$w^\ast$$ from every point, and with $$\eta = 1$$ it lands there in one step.

### Choosing units chose a norm

Working in the units $$\tilde w$$ is the same as keeping the weights $$w$$ and measuring steps with

$$
\lVert \Delta \rVert_D = \sqrt{\Delta_1^2 + (10\,\Delta_2)^2} = \sqrt{\Delta^\top D\,\Delta},
\qquad D = \mathrm{diag}(1, 100),
$$

§1's ellipse-shaped norm with this $$D$$: a change of 0.1 in $$w_2$$ counts as much as a change of 1 in $$w_1$$. By §1, steepest descent under any $$\lVert\cdot\rVert_D$$ takes the step $$\Delta = -\eta\, D^{-1} g$$. On a bowl $$g = H(w - w^\ast)$$, so the step is $$-\eta\, D^{-1}H\,(w - w^\ast)$$. It points straight at $$w^\ast$$ from every $$w$$ exactly when $$D^{-1}H\,(w - w^\ast)$$ is a multiple of $$w - w^\ast$$ for every $$w$$, that is, when $$D^{-1}H$$ is a multiple of the identity:

**Under $$\lVert\cdot\rVert_D$$, steepest descent on a bowl points at the minimizer from every point exactly when $$D$$ is a multiple of $$H$$, that is, when the norm's unit ball has the same shape as the bowl's level sets.**

There is a catch. The rescaling is a "cheat": the 10 is $$\sqrt{100}$$, and the 100 is the curvature. Translated back to $$w$$, the new-units step is $$\Delta = -\eta\,(g_1,\ g_2/100)$$: it divides the 100 out of $$g_2$$. With $$\eta = 1$$ this is $$-H^{-1}g$$, Part 1's Newton step, and $$\lVert\cdot\rVert_D$$ with $$D = H$$ is the H-norm. The Euclidean norm was a choice we made implicitly, and on our loss it is the whole difference between Part 1's zigzag and one step.

**Choosing units for the weights is choosing a norm; the right units make the unit ball the shape of the level sets, finding them takes the curvature, and the step they give is Newton's.**

---

## 3. Can we rescale each weight without knowing the curvature? <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#rescaling-without-the-curvature}

§2's rescaling needed each weight's curvature, and computing the gradient does not give it to us. Is there a rescaling we can read off the gradient itself?

On our bowl nothing mixes the two weights: each gradient entry is its weight times its curvature $$\lambda_i$$, $$g_1 = 1 \cdot w_1$$ and $$g_2 = 100 \cdot w_2$$. Dividing each entry by its curvature gives $$w$$, and $$-w$$ is Newton's step. We don't have the curvature, but we do have each entry's magnitude, $$\lvert g_i\rvert = \lambda_i \lvert w_i\rvert$$. Dividing each entry by its own magnitude,

$$
\frac{g_i}{\lvert g_i\rvert} = (g_i^2)^{-1/2}\, g_i = \mathrm{sign}(g_i),
$$

removes the curvature, and the weight's distance from the minimizer with it, and leaves a sign. The optimizer that steps along these signs is **sign descent**.

<div class="box-algorithm" markdown="1">

**Sign descent.** Repeat:

1. Compute the gradient $$g = \nabla L(w)$$.
2. Update $$w \leftarrow w - \eta\,\mathrm{sign}(g)$$, with the sign taken entry by entry.

</div>

This is Adam with $$\beta_1 = \beta_2 = 0$$ and $$\epsilon = 0$$: Adam divides a running average of gradients, $$m$$, by the square root of a running average of their squares, $$v$$, and with both averages switched off its step is $$-\eta\, g/\sqrt{g^2} = -\eta\,\mathrm{sign}(g)$$. Sign descent relies on each gradient entry's sign being right, which exact gradients guarantee; [Part 3](/2026/12/08/shape-of-a-step-3-noise.html) drops that assumption and puts the averages back.

Is sign descent steepest descent under some norm? It is, in §1's limit form, under the max norm:

<div class="fig-row" markdown="1">

<div markdown="1">

**Max norm → sign descent**

<dl class="norm-spec">
<dt>Norm</dt><dd>\(\lVert\Delta\rVert_\infty = \max_i \lvert\Delta_i\rvert\), the largest entry in absolute value</dd>
<dt>Unit ball</dt><dd>a square</dd>
<dt>Direction</dt><dd>\(d^\ast = -\mathrm{sign}(g)\), a corner</dd>
<dt>Step</dt><dd>limit form, \(\lVert\Delta\rVert_\infty \le \eta\): \(\Delta = -\eta\,\mathrm{sign}(g)\), sign descent</dd>
</dl>

The dashed grey arrow is $$-g$$, and $$d^\ast$$ (black) jumps to a corner: minimizing $$\sum_i g_i d_i$$ over $$\lvert d_i\rvert \le 1$$ gives $$d_i = -\mathrm{sign}(g_i)$$ (when no entry of $$g$$ is zero). Every weight moves by the same amount, whatever the magnitudes of the gradient's entries.

</div>

<div markdown="1">

![Max norm: the unit ball is a square, and the steepest descent direction is a corner](/assets/posts/shape-of-a-step/p2fig2c_max.svg)

</div>

</div>

In penalty form the max norm gives $$-\eta\,\lVert g\rVert_1\,\mathrm{sign}(g)$$, since $$\lVert g\rVert_1 = \sum_i \lvert g_i\rvert$$ is its dual norm: the same direction, with a length that grows with the gradient; the limit form drops that factor, as Adam does. The square is the first norm in this post that does not come from a linear change of coordinates: such a change turns the disk into an ellipse, never into a square, so sign descent is not gradient descent in any linear coordinates.

What does it do on our bowl? The curvatures are positive, and multiplying by a positive number never changes a sign, so $$\mathrm{sign}(g_i) = \mathrm{sign}(w_i)$$: the sign says only which side of the minimizer $$w_i$$ is on. Each step therefore moves every weight a distance $$\eta$$ in the direction of its minimizer value (past it when $$\lvert w_i\rvert < \eta$$), whatever its curvature. Sign descent takes the same steps on $$\tfrac{1}{2}(a\, w_1^2 + b\, w_2^2)$$ for any $$a, b > 0$$, the round bowl included, and no weight's curvature limits the learning rate.

The curvature has dropped out, and what is left to choose is the distance. A fixed $$\eta$$ would not settle, because the step does not shrink near the minimizer: once a weight is within $$\eta$$ of 0, it crosses 0 at every step. So halve $$\eta$$ every step, $$\eta = 1/2, 1/4, 1/8, \dots$$ This schedule uses only a bound on the starting distance (every $$\lvert w_i^{(0)}\rvert \le 1$$), not the curvatures, and it bisects each weight: $$\lvert w_i^{(t)}\rvert \le 2^{-t}$$ for every κ (the counts, and the schedule tuned for the tilted bowl, are in the footnote[^sign]).

![Sign descent and gradient descent with H diagonal](/assets/posts/shape-of-a-step/fig7a_sign_diag.svg)
*With $$H$$ diagonal, sign descent with the halving learning rate (magenta) gets 1000 times closer in a handful of steps, while gradient descent (blue) zigzags.*

**Sign descent does the rescaling for free: when $$H$$ is diagonal, the curvatures only rescale the gradient's entries, sign descent's step ignores every positive rescaling, and κ stops mattering.**

---

## 4. Does it survive a tilt? <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#does-it-survive-a-tilt}

Both rescalings used one fact: our bowl's Hessian is diagonal (its eigenvectors are the coordinate axes). What if it is not? Tilt the bowl by 30°: the tilted loss is $$L(R^\top w)$$, with $$R$$ the rotation by 30°, and its Hessian is $$RHR^\top$$. Its curvatures are still 1 and 100, so κ is the same, but they lie along tilted axes, so $$RHR^\top$$ has non-zero entries off the diagonal. In a network, weights whose inputs are correlated give $$H$$ off-diagonal entries; a tilt is the simplest case of that.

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

*Level sets (blue) and the Hessian's eigenvectors (black), with the stretch drawn smaller than 10 to 1. Left: our bowl, $$H$$ diagonal. Right: the same bowl tilted by 30°.*

Rescaling each weight on its own no longer makes this bowl round: it stretches along the coordinate axes, and the bowl's axes are not the coordinate axes.

### The rescaling that knows the curvature adds a rotation

§2's rescaling survives if we rotate first. Write $$H = Q\Lambda Q^\top$$, with its eigenvectors in the columns of $$Q$$ and its curvatures on the diagonal of $$\Lambda$$. In the coordinates $$z = \Lambda^{1/2} Q^\top w$$ (rotate onto the bowl's eigenvectors, then rescale each axis as in §2) the bowl is round, and by §2's argument gradient descent there is Newton's method; finding the rotation takes the Hessian's eigenvectors, and with them all $$n^2$$ numbers.

![Rotate, then rescale: the coordinates that make a tilted bowl round](/assets/posts/shape-of-a-step/p2fig5_round_coordinates.svg)
*Rotate onto the bowl's eigenvectors, rescale each axis by √λ, and the bowl is round: gradient descent there points straight at w\*, which is Newton's method. (Drawn with curvatures 1 and 9 so the shape is visible.)*

### A per-weight rescaling cannot rotate

What do the cheap methods lose? Call a norm **sign-symmetric** if flipping the sign of any one entry of $$\Delta$$ leaves $$\lVert\Delta\rVert$$ unchanged; the Euclidean norm, every $$\lVert\cdot\rVert_D$$ with diagonal $$D$$, and the max norm are sign-symmetric. To measure how far from round a bowl is under $$\lVert\cdot\rVert_D$$: steepest descent under $$\lVert\cdot\rVert_D$$ is gradient descent in the coordinates $$D^{1/2}w$$; call the bowl's κ there $$\kappa_D$$. So $$\kappa_I = 100$$ and $$\kappa_H = 1$$.

Start with the per-weight rescaling that still uses the Hessian: keep only its diagonal, $$D = \mathrm{diag}(H)$$, and take steepest descent under $$\lVert\cdot\rVert_D$$. The step $$-\eta\, D^{-1} g$$ gives each weight $$w_i$$ its own learning rate $$\eta/H_{ii}$$. We'll call this the **diagonal method**. It needs $$n$$ numbers instead of $$n^2$$, and on our bowl, where $$\mathrm{diag}(H) = H$$, it is Newton's method. Tilted by 30°, $$\kappa_D$$ falls only from 100 to about 75, and in two dimensions no other positive diagonal $$D$$ does better (see the note). At 45° it does not fall at all.[^diag45]

<details markdown="1">
<summary><b>Going deeper: κ in the chosen coordinates, and why equalizing the diagonal is optimal</b></summary>

In the coordinates $$D^{1/2} w$$ the Hessian is $$D^{-1/2} H D^{-1/2}$$, so $$\kappa_D = \lambda_{\max}/\lambda_{\min}$$ of $$D^{-1/2} H D^{-1/2}$$. For a diagonal $$D$$, $$\kappa_D = 1$$ is out of reach when the tilt is not a multiple of 90°: then $$RHR^\top$$ has non-zero off-diagonal entries, $$D^{-1/2}(RHR^\top)D^{-1/2}$$ multiplies each by a positive number, so they stay non-zero, while $$\kappa_D = 1$$ needs a multiple of the identity.

In two dimensions, write the rescaled Hessian as $$\begin{pmatrix} p & r \\ r & q \end{pmatrix}$$, scaled so that $$pq = 1$$ (an overall scale does not change κ). A diagonal rescaling leaves $$\rho^2 = r^2/(pq)$$ unchanged, so the determinant is $$1 - \rho^2$$ for every $$D$$, and the eigenvalues are $$\big(s \pm \sqrt{s^2 - 4(1-\rho^2)}\big)/2$$ with $$s = p + q$$. Their ratio grows with $$s$$, and by AM–GM $$s \ge 2\sqrt{pq} = 2$$, with equality when $$p = q$$. So the best diagonal $$D$$ makes the two diagonal entries equal, which $$D = \mathrm{diag}(RHR^\top)$$ does. At 30° it gives $$\kappa_D \approx 75.5$$.

</details>

For sign descent the cost is larger. §3 used one fact: with $$H$$ diagonal, $$\mathrm{sign}(g_i)$$ says which side of the minimizer $$w_i$$ is on. On a tilted bowl each gradient entry mixes several weights, and the fact fails. To say what goes wrong, say a step **moves $$w_i$$ uphill along its own coordinate** if $$\Delta_i\, g_i > 0$$: by the forecast, that change of $$w_i$$ alone would raise the loss.

![Why tilting the bowl hurts sign descent](/assets/posts/shape-of-a-step/p2fig4_sign_rotation.svg)
*Same weights $$w = (0.754,\ 0.493)$$. With $$H$$ diagonal (left), sign descent's step points close to the direction toward $$w^\ast$$. Tilt the bowl 30° (right) and it points more than 90° away and moves away from $$w^\ast$$, while gradient descent's step stays within 90° and still gets closer.*

With $$H$$ diagonal, these weights have $$g = (0.754,\ 49.3)$$. Both entries are positive, like both weights, so the step $$-\mathrm{sign}(g) = (-1,\ -1)$$ moves both weights toward 0. Tilted, $$g = (-1.72,\ 4.78)$$: tilting the bowl has made $$g_1$$ negative although $$w_1$$ is positive. Newton's step, $$-w = (-0.754,\ -0.493)$$, moves $$w_1$$ uphill along its own coordinate, as it must to reach $$w^\ast$$. Sign descent cannot, so its step $$(+1,\ -1)$$ moves $$w_1$$ away from 0.

Gradient descent's step $$-\eta\, g$$ also increases $$w_1$$, but by $$1.72\,\eta$$ against $$4.78\,\eta$$ for $$w_2$$: the wrong-way move is the smaller one. A short enough step gets closer to $$w^\ast$$ exactly when it is less than 90° from the direction toward $$w^\ast$$, and on any bowl gradient descent's step is: $$(w^\ast - w)^\top(-g) = (w - w^\ast)^\top H\,(w - w^\ast) > 0$$. Sign descent rounds every entry to $$\pm 1$$, so its wrong-way move is as large as its right-way move, and here its step points more than 90° away. Over a whole run, steps like this one cost sign descent its advantage:

![Sign descent and gradient descent on the bowl tilted by 30 degrees](/assets/posts/shape-of-a-step/fig7b_sign_tilt.svg)
*Tilted 30°, sign descent with the best shrinking schedule we found (magenta) falls behind gradient descent (blue), whose progress is the same as with $$H$$ diagonal.*

Both failures have one cause, and it covers every sign-symmetric norm:

<div class="box-derivation" markdown="1">

**Claim.** A sign-symmetric norm's steepest descent step never moves a weight uphill along its own coordinate. Newton's step on a tilted bowl sometimes must.

**Proof.** Suppose $$d^\ast$$ had $$d^\ast_i\, g_i > 0$$. Flip the sign of $$d^\ast_i$$: the norm keeps the same size, and $$g^\top d$$ drops by $$2\, d^\ast_i g_i > 0$$, so $$d^\ast$$ was not the minimizer. For Newton, the point in the figure above is one where its step moves $$w_1$$ uphill along its own coordinate.

</div>

So no sign-symmetric norm, the Euclidean one included, gives Newton's step at every point of a tilted bowl.

Why, then, is gradient descent's progress unaffected by the tilt? A rotated disk is the same disk: $$\lVert R\Delta\rVert_2 = \lVert\Delta\rVert_2$$ for every rotation $$R$$. On the tilted bowl the gradient at $$Rw$$ is $$Rg$$. So gradient descent's step from $$Rw$$ is $$R$$ times its step from $$w$$, and its whole run is the run with $$H$$ diagonal, rotated. Up to a multiple, the Euclidean norm is the only norm that every rotation leaves unchanged. The max norm is left unchanged only by sign flips and permutations of entries (in 2D, the rotations among them are those by multiples of 90°), so sign descent's step turns with those maps and no others.

**The Euclidean norm turns with every rotation but fits no scale; the max norm fits every scale but turns with no rotation except sign flips and permutations.** Rescaling is cheap, and rotating is what costs: **a per-weight rescaling cannot reproduce Newton's step on a tilted bowl, and the rotation that can needs the full Hessian.**

---

## 5. Where this leaves us <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#where-this-leaves-us}

Where do this post's norms sit on Part 1's map? They add a third column:

|  | Plain length (Euclidean norm) | The curvature (H-norm) | Per weight (diagonal $$\lVert\cdot\rVert_D$$, max norm) |
| --- | --- | --- | --- |
| **Current gradient** | gradient descent | Newton's method | diagonal method, sign descent |
| **Running sum or average of past gradients** | momentum | — | **?** |
| *Direction of the step* | *keeps the direction of $$-g$$* | *turns $$-g$$ by the curvature* | *rescales each entry on its own* |

**A norm says what a step of size 1 is, and that choice decides the step: the H-norm matches the level sets at a cost of $$n^2$$ numbers; the max norm rescales each weight for free but loses its advantage on a tilted bowl.**

For a weight matrix, [Part 4](/2026/12/09/shape-of-a-step-4-muon.html)'s Muon normalizes along the gradient's own singular directions, so rotating a layer's inputs or outputs rotates its step with them; it does not find the loss's curvature axes, so it addresses the rotation problem only partly.

Before that comes the **?**, the cell where most networks train, with Adam. Real gradients are noisy, and the sign of one noisy reading is unreliable. What does averaging past gradients do when every gradient is a noisy reading? That is [Part 3](/2026/12/08/shape-of-a-step-3-noise.html).

[^diag45]: Rotated by 45°, our bowl has $$RHR^\top = \begin{pmatrix} 50.5 & -49.5 \\ -49.5 & 50.5 \end{pmatrix}$$. Its two diagonal entries are equal, so $$D = \mathrm{diag}(RHR^\top)$$ is a multiple of the identity and rescales nothing: the diagonal method becomes gradient descent with $$\eta = 1/50.5 = 2/101$$, exactly gradient descent at its best learning rate.
[^sign]: Counts: with the halving schedule, sign descent gets 1000 times closer in a median of 10 steps at both $$\kappa = 100$$ and $$\kappa = 10{,}000$$ (gradient descent: 346 and 34,539). Tilted 30°, the best schedule found needs about 380 (gradient descent: 346). At 45° it needs about 77 and beats gradient descent again, because the square's corners then point along the Hessian's eigenvectors; that is a special alignment, while 30° is a generic tilt. Protocol: the median over 200 random starting points of length 1 (seed 1). Step $$t$$ ($$t = 0, 1, \dots$$) uses the learning rate $$\eta_0\gamma^t$$; a run counts the steps until $$\lVert w^{(t)}\rVert$$ drops below $$1/1000$$ and stays there, and is capped at 3000 steps. The counts with $$H$$ diagonal use the halving schedule, $$\eta_0 = \gamma = 1/2$$. For the tilted bowls, one $$(\eta_0, \gamma)$$ per bowl comes from a coarse grid (36 log-spaced $$\eta_0$$ in $$[0.005, 2]$$; 48 values of $$\gamma$$ in $$[0.3, 0.9995]$$, with $$1-\gamma$$ log-spaced), refined at 30° ($$\eta_0 \in [0.03, 5]$$, $$\gamma \in [0.970, 0.990]$$; best $$\eta_0 \approx 0.62$$, $$\gamma \approx 0.98$$), excluding schedules that fail on any start. Fairness: gradient descent gets its best fixed learning rate, $$2/101$$. A schedule tuned to the curvatures would help it too ($$\eta = 1/100$$ and then $$\eta = 1$$ lands in 2 steps), but that needs the curvatures, while sign descent's halving schedule is the same for every κ. Tilted, sign descent loses even with its best schedule.

<!-- MathJax -->
<script type="text/javascript"
  src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.3/MathJax.js?config=TeX-AMS_CHTML">
</script>
