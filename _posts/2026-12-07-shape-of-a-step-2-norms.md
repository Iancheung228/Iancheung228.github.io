---
layout: post
title: "The Shape of a Step, Part 2: Every Optimizer Is a Choice of Norm"
date: 2026-12-07
---

{% include shape-of-a-step-style.html %}

*The point of this post: an optimizer's step depends on how it measures the size of a step. Change that measure, a norm, and the same gradient gives a different step. This one idea explains why throwing information away can beat gradient descent, and why rotating the coordinates takes that advantage away again.*

[Part 1](/2026/12/06/shape-of-a-step-1-gradient-descent.html) ended on two observations about **sign descent**, $$w \leftarrow w - \eta\,\mathrm{sign}(g)$$, on our bowl $$L = \tfrac{1}{2}(w_1^2 + 100\, w_2^2)$$ (notation as in [Part 1](/2026/12/06/shape-of-a-step-1-gradient-descent.html#the-setup); here $$g = (w_1,\ 100\, w_2)$$, $$H = \mathrm{diag}(1, 100)$$, $$\kappa = 100$$): its cost does not depend on κ at all, while gradient descent's grows like κ; yet tilt the bowl by 30°, which gradient descent does not notice, and sign descent becomes slower than gradient descent, as Part 1's last figure showed. Part 1 also found that gradient descent and Newton's method differ only in how the penalty measures the step's size. Sign descent matters beyond this bowl: Adam with its averages and $$\epsilon$$ switched off is sign descent, so this post is about the optimizer most readers use (Part 3 shows it). So what if we measure the step differently?

---

## In this post, we will go over: {#in-this-post-we-will-go-over}

1. [Steepest descent under a norm: one derivation that gives gradient descent, Newton and sign descent](#steepest-descent-under-a-norm)
2. [Changing coordinates is changing the norm: Newton is gradient descent in the coordinates that make the bowl round](#changing-coordinates-is-changing-the-norm)
3. [Question 1: why can throwing away the gradient's magnitudes help?](#question-1-why-throwing-away-the-magnitudes-helps)
4. [Question 2: why does a tilt hurt sign descent but not gradient descent?](#question-2-why-a-tilt-hurts-sign-descent)
5. [Where this leaves us](#where-this-leaves-us)

---

## 1. Steepest descent under a norm <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#steepest-descent-under-a-norm}

Where exactly does the norm enter? In Part 1's problem for gradient descent's step,

$$
\min_{\Delta}\; g^\top \Delta \;+\; \frac{1}{2\eta}\lVert \Delta
\rVert^2 ,
$$

the penalty measures $$\Delta$$ with the Euclidean norm, $$\lVert\Delta\rVert_2 = \sqrt{\Delta_1^2 + \Delta_2^2}$$. That is a choice, and any other norm can take its place.

<div class="box-definition" markdown="1">

A **norm** $$\lVert \cdot \rVert$$ gives every step $$\Delta$$ a **size** $$\lVert\Delta\rVert$$. The size is never negative and is zero only for $$\Delta = 0$$, it scales with the step ($$\lVert c\,\Delta\rVert = \lvert c\rvert\,\lVert\Delta\rVert$$), and it satisfies the triangle inequality $$\lVert\Delta + \Delta'\rVert \le \lVert\Delta\rVert + \lVert\Delta'\rVert$$. The norm's **unit ball** is the set of steps of size at most 1, $$\{\Delta : \lVert\Delta\rVert \le 1\}$$.

</div>

Every step is a size times a direction, $$\Delta = \alpha\, d$$ with $$\alpha = \lVert\Delta\rVert$$ and $$\lVert d\rVert = 1$$. The penalty depends only on the size $$\alpha$$, and the forecast changes by $$g^\top\Delta = \alpha\, g^\top d$$. So for a fixed size $$\alpha$$, which direction should the step take? The one that makes $$g^\top d$$ most negative.

<div class="box-definition" markdown="1">

For $$g \ne 0$$, the **steepest descent direction** under a norm is

$$
d^\ast = \arg\min_{\lVert d\rVert = 1}\; g^\top d ,
$$

the direction of size 1 that decreases the linear forecast the most. Whatever the norm, the penalty problem's minimizer is $$\Delta = \alpha\, d^\ast$$, with the size $$\alpha$$ set by $$\eta$$ (the collapsed section below gives it). An optimizer that steps along $$d^\ast$$ is **steepest descent under that norm**.

</div>

So $$d^\ast$$ is the point of the unit ball that reaches furthest in the direction of $$-g$$, and the shape of the unit ball decides where that point is.

In each figure below, the dashed grey arrow is $$-g$$, the same in all three, and the black arrow is $$d^\ast$$.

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

![Euclidean norm: the unit ball is a disk, and the steepest descent direction lies on -g](/assets/posts/shape-of-a-step/p2fig2a_euclidean.svg)

</div>

</div>

<div class="fig-row" markdown="1">

<div markdown="1">

**2. H-norm → Newton**

<dl class="norm-spec">
<dt>Norm</dt><dd>\(\lVert \Delta \rVert_H = \sqrt{\Delta^\top H \Delta}\), with \(H\) the Hessian</dd>
<dt>Unit ball</dt><dd>an ellipse with the shape of the level sets of the second-order Taylor model</dd>
<dt>Direction</dt><dd>\(d^\ast = -H^{-1}g\,/\sqrt{g^\top H^{-1} g}\)</dd>
<dt>Step</dt><dd>\(\Delta = -\eta\, H^{-1} g\). With \(\eta = 1\) this is Part 1's Newton step.</dd>
</dl>

*What to look at:* $$d^\ast$$ points along $$-H^{-1}g$$, straight at the minimizer of the second-order Taylor model (the +). The figure uses $$H = \mathrm{diag}(1, 9)$$ so the ellipse is visible; for our loss it is $$\mathrm{diag}(1, 100)$$.

</div>

<div markdown="1">

![H-norm: the unit ball is an ellipse; the steepest descent direction turns away from -g and points exactly at the minimizer of the second-order Taylor model, marked + outside the ellipse](/assets/posts/shape-of-a-step/p2fig2b_hnorm.svg)

</div>

</div>

<div class="fig-row" markdown="1">

<div markdown="1">

**3. Max norm → sign descent**

<dl class="norm-spec">
<dt>Norm</dt><dd>\(\lVert\Delta\rVert_\infty = \max_i \lvert\Delta_i\rvert\), the largest entry in absolute value</dd>
<dt>Unit ball</dt><dd>a square</dd>
<dt>Direction</dt><dd>\(d^\ast = -\mathrm{sign}(g)\), a corner</dd>
<dt>Step</dt><dd>\(w \leftarrow w - \eta\,\mathrm{sign}(g)\): sign descent (with its size fixed at \(\eta\) rather than \(\eta\lVert g\rVert_1\); the collapsed section below explains)</dd>
</dl>

*What to look at:* $$d^\ast$$ jumps to a corner. Maximizing $$-g^\top d = -\sum_i g_i d_i$$ over $$\lvert d_i\rvert \le 1$$ gives $$d_i = -\mathrm{sign}(g_i)$$ (when no entry of $$g$$ is zero), so both weights move by the same amount, whatever the magnitudes of the gradient's entries.

</div>

<div markdown="1">

![Max norm: the unit ball is a square, and the steepest descent direction is a corner](/assets/posts/shape-of-a-step/p2fig2c_max.svg)

</div>

</div>

*The same $$-g$$ on three unit balls, drawn in step space: the grey axes are the step's components $$\Delta_1$$ and $$\Delta_2$$, crossing at the current point. $$d^\ast$$ follows $$-g$$ on the disk, turns toward the minimizer of the second-order Taylor model on the H-norm's unit ball, and jumps to a corner on the square.*

<details markdown="1">
<summary><b>Going deeper: the step's size, and the small print</b></summary>

For any norm, the penalty problem $$\min_\Delta g^\top\Delta + \frac{1}{2\eta}\lVert\Delta\rVert^2$$ gives the direction $$d^\ast$$ and the size $$\alpha = \eta\,\lVert g\rVert_*$$, where $$\lVert g\rVert_* = \max_{\lVert d\rVert\le 1} g^\top d$$ is the **dual norm**: the largest decrease of the linear forecast that a step of size 1 can achieve.

- Euclidean norm: its dual is itself, so the step is $$-\eta\, g$$.
- Max norm: its dual is the sum of absolute values, $$\lVert g\rVert_1$$, so the penalty problem gives $$-\eta\,\lVert g\rVert_1\,\mathrm{sign}(g)$$. Plain sign descent keeps the direction but fixes the size at $$\eta$$, which is the same as replacing the penalty with a hard limit: take the best step with $$\lVert\Delta\rVert_\infty \le \eta$$.
- H-norm: it is a norm only when every curvature is positive. Where some curvature is zero or negative, as at a saddle point, $$\Delta^\top H\Delta$$ can be zero or negative for $$\Delta \ne 0$$. A common fix uses $$H + \mu I$$ with $$\mu > -\lambda_{\min}(H)$$, which makes every curvature positive.

</details>

In short: **gradient descent, Newton and sign descent are steepest descent under the Euclidean norm, the H-norm and the max norm. One derivation, three norms, three optimizers.**

---

## 2. Changing coordinates is changing the norm <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#changing-coordinates-is-changing-the-norm}

Newton's method reaches our bowl's minimizer in one step. Can we see it as plain gradient descent, only in better coordinates?

### Rescaling: a round bowl

Suppose we measure $$w_2$$ in different units: define $$\tilde w_2 = 10\, w_2$$, and write the weights as $$\tilde w = (w_1,\ \tilde w_2)$$. This changes nothing about the problem. Every weight vector has the same loss as before,

$$
L = \tfrac{1}{2}\left(w_1^2 + 100\, w_2^2\right) =
\tfrac{1}{2}\left(w_1^2 + \tilde w_2^2\right),
$$

and the minimizer is the same point, $$\tilde w^\ast = (0, 0)$$. What changes is the Hessian, because it is computed in the coordinates: in $$w$$ it is $$\mathrm{diag}(1, 100)$$ and $$\kappa = 100$$; in $$\tilde w$$ it is the identity and $$\kappa = 1$$. The level sets that are ellipses in $$w$$ are circles in $$\tilde w$$.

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

Converges only for $$\eta < 0.02$$. Best: **346 steps**.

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

Same loss, same minimizer, same algorithm; only the coordinates differ. Translated back to $$w$$ (from $$10\,\Delta_2 = -\eta\, \tilde w_2 = -\eta \cdot 10\, w_2$$), the new-units step is $$\Delta = -\eta\,(g_1,\ g_2/100)$$: it divides the 100 out of $$g_2$$.

In the language of §1, this is a change of norm. The Euclidean norm counts a change of 1 in $$w_1$$ and a change of 1 in $$w_2$$ as the same size. Working in the units $$\tilde w$$ is the same as keeping the weights $$w$$ and measuring steps with

$$
\lVert \Delta \rVert_D = \sqrt{\Delta_1^2 + (10\,\Delta_2)^2} = \sqrt{\Delta^\top D\,\Delta},
\qquad D = \mathrm{diag}(1, 100),
$$

with $$D$$ for *diagonal*: it rescales each weight on its own, so a change of 0.1 in $$w_2$$ counts as much as a change of 1 in $$w_1$$. With this norm in the penalty, setting the gradient of $$g^\top\Delta + \frac{1}{2\eta}\Delta^\top D\,\Delta$$ to zero gives $$\Delta = -\eta\, D^{-1} g = -\eta\,(g_1,\ g_2/100)$$, exactly the new-units step. And $$D = \mathrm{diag}(1, 100)$$ is our Hessian, so $$\lVert\cdot\rVert_D$$ is §1's H-norm: gradient descent in $$\tilde w$$ is Newton's method. So the Euclidean norm, which treats every weight as if it were in the same units, is a choice we made implicitly, and on our loss it is the whole difference between 346 steps and one.

![Choosing units is choosing a norm](/assets/posts/shape-of-a-step/p2fig1_units.svg)
*The same gradient $$g = (0.8,\ 6)$$, at $$w = (0.8,\ 0.06)$$, under two norms: the Euclidean norm (left) picks $$-g$$, far off the direction toward $$w^\ast$$, while $$\lVert\cdot\rVert_D$$ (right) picks exactly that direction.*

Why do the two choices differ when $$-g$$ is the same vector in both panels? The rule is the same in both: among steps of size 1, take the one that lowers the forecast the most. Only what counts as size 1 differs. Under $$\lVert\cdot\rVert_D$$, a change in $$w_2$$ counts ten times as much as the same change in $$w_1$$, and $$-g$$ is mostly a change in $$w_2$$, so a step of size 1 along $$-g$$ is short. Leaning toward $$w_1$$ allows a longer step of the same size, and the best one points straight at $$w^\ast$$.

### A tilted bowl: rotate, then rescale

Now tilt the bowl by 30°: the tilted loss is $$L(R^\top w)$$, with Hessian $$RHR^\top$$. Its curvatures are still 1 and 100, but along tilted axes, so $$RHR^\top$$ has non-zero entries off the diagonal (right-hand drawing below).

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

*Level sets (blue) and the Hessian's eigenvectors (black), with the 10 to 1 stretch drawn smaller so the shapes stay visible. Left: our bowl, $$H$$ diagonal (its eigenvectors are the coordinate axes). Right: the same bowl tilted by 30°.*

Rescaling each weight on its own no longer makes this bowl round: it stretches along the coordinate axes, and the bowl's axes are not the coordinate axes. So first rotate the coordinates back by 30°, onto the bowl's own axes, the eigenvectors of its Hessian; there the Hessian is $$\mathrm{diag}(1, 100)$$ again. Then rescale the second coordinate by 10, as before, and the bowl is round. Gradient descent in these coordinates lands in one step, and translated back to $$w$$ its step is Newton's step, $$-(RHR^\top)^{-1} g$$.

![Rotate, then rescale: the coordinates that make a tilted bowl round](/assets/posts/shape-of-a-step/p2fig5_round_coordinates.svg)
*Rotate onto the bowl's eigenvectors, rescale each axis by √λ, and the bowl is round: gradient descent there points straight at w\*, which is Newton's method. (Drawn with curvatures 1 and 9 so the shape is visible.)*

In general, write the Hessian as $$H = Q\Lambda Q^\top$$, with its eigenvectors in the columns of $$Q$$ and its curvatures on the diagonal of $$\Lambda$$. In the coordinates $$z = \Lambda^{1/2} Q^\top w$$ (rotate by $$Q^\top$$, then rescale) the bowl is round, and gradient descent's step there, translated back to $$w$$, is $$-\eta\, H^{-1} g$$. **Newton's method is gradient descent in the coordinates that make the bowl round.**

### κ in the chosen coordinates

This also says what κ measures. For any positive definite $$D$$, steepest descent under $$\lVert\Delta\rVert_D = \sqrt{\Delta^\top D\,\Delta}$$ is gradient descent in the coordinates $$D^{1/2} w$$, where the Hessian is $$D^{-1/2} H D^{-1/2}$$. Its eigenvalues are the curvatures that set the speed, so the condition number that counts is $$\kappa_D = \lambda_{\max}/\lambda_{\min}$$ of $$D^{-1/2} H D^{-1/2}$$: how far from round the bowl is in the chosen coordinates. Part 1's κ is $$\kappa_I$$, the Euclidean norm's, and $$D = H$$ gives $$\kappa_D = 1$$, which is Newton.

A diagonal $$D$$, one scale per weight, is the rescale step without the rotation. That is Part 1's diagonal method: steepest descent under $$\lVert\cdot\rVert_D$$ with $$D = \mathrm{diag}(H)$$. On our bowl $$\mathrm{diag}(H) = H$$, so it is Newton. Under Part 1's 45° tilt, $$\mathrm{diag}(H) = (50.5,\ 50.5)$$, a multiple of the identity: it rescales nothing, and the method is gradient descent again.

Put together: **changing coordinates is changing the norm, and $$\kappa_D$$ measures how far from round the bowl is in the chosen coordinates. Rescaling each weight makes the bowl round only when $$H$$ is diagonal; a tilted bowl also needs the rotation.**

---

## 3. Question 1: why throwing away the magnitudes helps <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#question-1-why-throwing-away-the-magnitudes-helps}

How can sign descent, which keeps only the signs of the gradient's entries, have a cost that does not depend on κ at all, when gradient descent's grows like κ? §2's rescaling needed us to know the curvature 100. Sign descent gets the rescaling for free.

On our bowl $$H$$ is diagonal, so nothing mixes the two weights: each gradient entry is its own weight times the curvature along that weight, $$g_1 = 1 \cdot w_1$$ and $$g_2 = 100 \cdot w_2$$.

The curvatures are positive, and multiplying by a positive number changes a number's magnitude but never its sign. So the curvature shows up only in the magnitudes, $$\lvert g_2\rvert = 100\,\lvert w_2\rvert$$, while each sign is the sign of its weight, $$\mathrm{sign}(g_i) = \mathrm{sign}(w_i)$$, which says only which side of the minimizer that weight is on. Sign descent keeps the signs and discards the magnitudes, so on our loss its update is $$w \leftarrow w - \eta\,\mathrm{sign}(w)$$, and the 100 never reaches it. It moves exactly as it would on $$\tfrac{1}{2}(a\, w_1^2 + b\, w_2^2)$$ for any $$a, b > 0$$, for instance on $$\tfrac{1}{2}(w_1^2 + w_2^2)$$, whose level sets are circles.

Behind this is an invariance: $$\mathrm{sign}(Dg) = \mathrm{sign}(g)$$ for every positive diagonal $$D$$, and with $$H$$ diagonal, $$g = Hw$$ is such a rescaling of $$w$$. Starting from $$\lvert w_i\rvert \le 1$$, the halving learning rate therefore bisects each weight, $$\lvert w_i^{(t)}\rvert \le 2^{-t}$$, whatever κ. And the steep weight caps no learning rate, since every step has max-norm size exactly $$\eta$$.

Sign descent cannot land in one step, though: the max norm's square never fits an ellipse, and $$-\mathrm{sign}(w)$$ points straight at $$w^\ast$$ only when $$\lvert w_1\rvert = \lvert w_2\rvert$$. And it cannot settle at a fixed learning rate, because its step does not shrink near the minimizer: each weight ends up hopping across 0, a distance $$\eta$$ each time, forever. Hence the shrinking schedule.

That answers Question 1. **When $$H$$ is diagonal, the curvatures only rescale the gradient's entries, and sign descent's step ignores every positive rescaling: it gets §2's rescale step for free, so its step count does not depend on κ.**

---

## 4. Question 2: why a tilt hurts sign descent but not gradient descent <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#question-2-why-a-tilt-hurts-sign-descent}

Question 1's answer came with a condition: $$H$$ is diagonal. On the tilted bowl $$L(R^\top w)$$ of §2, with the optimizer's coordinates still called $$w$$, it fails: each gradient entry mixes both weights. In §2's terms, a tilted bowl needs the rotation before the rescaling, and a per-weight method can only rescale. What does that do to sign descent's step?

![Why tilting the bowl hurts sign descent](/assets/posts/shape-of-a-step/p2fig4_sign_rotation.svg)
*Same weights $$w = (0.754,\ 0.493)$$. With $$H$$ diagonal (left), sign descent's step points close to the direction toward $$w^\ast$$. Tilt the bowl 30° (right) and it points more than 90° away and moves away from $$w^\ast$$, while gradient descent's step stays within 90° and still gets closer.*

With $$H$$ diagonal, these weights have $$g = (0.75,\ 49.3)$$. Both entries are positive, like both weights, so the step $$-\mathrm{sign}(g) = (-1,\ -1)$$ moves both weights toward 0. Tilted, $$g = (-1.72,\ 4.78)$$: the steep direction has made $$g_1$$ negative although $$w_1$$ is positive, so the step $$(+1,\ -1)$$ moves $$w_1$$ away from 0.

Gradient descent gets the same misleading entry: its step $$-\eta\, g$$ also increases $$w_1$$. But it moves $$w_1$$ by $$1.72\,\eta$$ and $$w_2$$ by $$4.78\,\eta$$, so the wrong-way move is the smaller one. A short enough step gets closer to $$w^\ast$$ exactly when it is less than 90° from the direction toward $$w^\ast$$, and gradient descent's step is 77° from it. Sign descent rounds every entry to $$\pm 1$$, so its wrong-way move in $$w_1$$ is as large as its move in $$w_2$$, and its step is 102° from it: it moves away. Steps like this one are what make sign descent slower than gradient descent on the tilted bowl.[^45]

In terms of norms: sign descent's invariance needs $$g$$ to be a positive diagonal rescaling of $$w$$, and that holds exactly when $$H$$ is diagonal. A tilt breaks it, and no diagonal $$D$$ can repair it: $$D^{-1/2}(RHR^\top)D^{-1/2}$$ stays off-diagonal for every positive diagonal $$D$$, so $$\kappa_D > 1$$. Gradient descent needs no such invariance. Because $$\lVert R\Delta\rVert_2 = \lVert\Delta\rVert_2$$ for every rotation $$R$$, a rotated disk is the same disk, and its step on the tilted loss is just $$R$$ times its step on the untilted one. A rotated square is a different set, so sign descent's corner changes.

Sign descent is not alone in this. Call a norm **per-weight** if flipping the sign of any one entry of $$\Delta$$ does not change $$\lVert\Delta\rVert$$; its unit ball is then symmetric about every coordinate axis. The max norm and every $$\lVert\cdot\rVert_D$$ with diagonal $$D$$ are per-weight. The Euclidean norm is per-weight too, and up to scale it is the only norm a rotation leaves unchanged. A per-weight unit ball can be stretched along each coordinate axis but not turned. Part 1's diagonal method failed under the tilt for the same reason, and the limit applies to every optimizer whose norm is per-weight, Adam included (Part 3).

That answers Question 2. **A per-weight norm can stretch to fit each weight's scale but cannot turn, so it can ignore the curvature only when $$H$$ is diagonal; the Euclidean norm never notices a tilt.**

---

## 5. Where this leaves us <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#where-this-leaves-us}

If the norm is the whole story, which norm should an optimizer use? The ideal one is the H-norm. On our quadratic loss it makes the bowl round everywhere; on any other loss the second-order Taylor model is accurate only near the current weights, so the H-norm has to be recomputed after every step. And for $$n$$ weights, $$H$$ has $$n^2$$ entries. So practical optimizers settle for a norm that does not need the Hessian.

In this table of the optimizers so far, the columns are norms and the rows say what the step is computed from (momentum's step is gradient descent's step with $$g$$ replaced by its running sum $$v$$):

|  | Euclidean norm | H-norm | Other per-weight norms (e.g. the max norm) |
| --- | --- | --- | --- |
| **Current gradient only** | gradient descent | Newton | sign descent (max norm) |
| **Past gradients too** | momentum (running sum) | — | **?** |

The hole in the table is where most of deep learning trains: plain sign descent is rare in practice, and most networks train with RMSProp and Adam, which use per-weight norms. Adam fills the hole. Write sign descent's step entry by entry as $$-\eta\, g_i/\lvert g_i\rvert$$: Adam replaces $$g_i$$ in the numerator with a running average of gradients, and $$\lvert g_i\rvert$$ in the denominator with the square root of a running average of squared gradients. With the averages switched off ($$\beta_1 = \beta_2 = 0$$) and $$\epsilon = 0$$, Adam's denominator is just $$\lvert g_i\rvert$$, and Adam becomes sign descent; its averages matter once gradients are noisy, which is [Part 3](/2026/12/08/shape-of-a-step-3-noise.html). Muon, in Part 4, leaves per-weight norms behind and chooses a norm for each weight matrix.

So the thread from Part 1 ends here. **Every optimizer in the table is steepest descent under a norm, and a norm removes κ in one of two ways: by making the bowl round (the H-norm, which rotates and rescales, at the cost of $$n^2$$ numbers) or by ignoring each weight's scale (sign descent, for free). The second needs $$H$$ diagonal, so a tilt breaks it, and no per-weight norm can do the rotation.**

[^45]: At 45° sign descent does much better than at 30°, and beats gradient descent again, because the square's corners then point along the Hessian's eigenvectors. That is a special alignment; 30° is a generic tilt.

<!-- MathJax -->
<script type="text/javascript"
  src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.3/MathJax.js?config=TeX-AMS_CHTML">
</script>
