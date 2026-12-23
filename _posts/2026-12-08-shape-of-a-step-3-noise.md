---
layout: post
title: "The Shape of a Step, Part 3: Gradients Are Measurements"
date: 2026-12-08
---

{% include shape-of-a-step-style.html %}

*The point of this post: RMSProp and Adam are sign descent made to survive noise. A mini-batch gradient is a noisy measurement, and once you look at it the way a statistician would, every piece of the two optimizers has a reason.*

[Part 2](/2026/12/07/shape-of-a-step-2-norms.html) found that an optimizer's step depends on the norm it measures steps with. On our loss function, $$L = \tfrac12(w_1^2 + 100\,w_2^2)$$, two choices removed the troublesome 100: a **change of units**, which steps under the diagonal norm $$\lVert\Delta\rVert_D = \sqrt{\Delta^\top D\,\Delta}$$ with $$D = \mathrm{diag}(1, 100)$$ but has to know the 100, and **sign descent**, which knows nothing and keeps only each gradient entry's sign. Both are **per-weight** norms: they measure each weight's change on its own scale, and so, Part 2 showed, they cannot turn with a tilted loss.

Yet nobody trains networks with plain sign descent. They use RMSProp and Adam, which turn into sign descent when their averaging is switched off. So what does the averaging in the denominator buy? Nothing new about curvature. It is about noise: in real training, every gradient is computed on a small random batch of data, so it is a noisy measurement of the true gradient. In this post, we will go over:

1. [**RMSProp:**](#rmsprop-a-per-weight-norm-measured-from-the-gradients) the change of units, with the units measured from the gradients.
2. [**A gradient is a measurement:**](#a-gradient-is-a-measurement) how often one noisy reading even has the right sign.
3. [**What sign descent does with a noisy reading:**](#what-sign-descent-does-with-a-noisy-reading) why a step that is right on average can still raise the loss.
4. [**The best step, and how close RMSProp gets:**](#the-best-step-for-a-noisy-reading) where averaging comes in, and why RMSProp's step is close to an effect size.
5. [**Adam:**](#adam-rmsprop-plus-momentum) what memory adds, and what it doesn't.

---

## RMSProp: a per-weight norm measured from the gradients

**RMSProp**[^1] keeps, for each weight, a running average of its squared gradients, and divides by its square root, the gradient's typical magnitude (its root-mean-square):

<div class="box-algorithm" markdown="1">

**RMSProp.** Start with $$v = 0$$. Repeat, with every operation entry by entry:

1. Compute the gradient $$g = \nabla L(w)$$.
2. Update the average of squared gradients: $$v \leftarrow \beta_2\, v + (1-\beta_2)\, g^2$$.
3. Update the weights: $$w \leftarrow w - \eta\, \dfrac{g}{\sqrt{v} + \epsilon}$$.

</div>

This update is steepest descent under a diagonal norm, the same kind of norm as the change of units:

<div class="box-derivation" markdown="1">

Take the diagonal norm $$\lVert\Delta\rVert_D = \sqrt{\Delta^\top D\,\Delta}$$, now with general scales, $$D = \mathrm{diag}(a_1, a_2, \dots)$$ and every $$a_i > 0$$, and put it in Part 2's penalty problem:

$$
\min_{\Delta}\; g^\top \Delta \;+\; \frac{1}{2\eta}\sum_i
a_i\,\Delta_i^2 .
$$

The weights separate. Setting the derivative of $$g_i\,\Delta_i + \tfrac{1}{2\eta}\,a_i\,\Delta_i^2$$ to zero gives

$$
\Delta_i = -\eta\,\frac{g_i}{a_i} .
$$

With every $$a_i = 1$$ this is gradient descent. With $$D = \mathrm{diag}(1, 100)$$ it is the change of units. With $$a_i = \sqrt{v_i} + \epsilon$$ it is RMSProp.

</div>

So the change of units and RMSProp take the same kind of step, and differ only in where $$D$$ comes from. The change of units needed the curvature 100 in advance, and divided $$g_2$$ by it. RMSProp has no curvature to divide by, so it divides by the closest thing it can see: how large that weight's gradients have recently been. That is a sensible stand-in, because high curvature makes big gradients. On our loss function $$g_2 = 100\, w_2$$, so $$w_2$$'s gradients are large exactly because its curvature is large, and dividing by their magnitude removes the 100 from $$w_2$$'s step, as dividing by 100 did. But it is only a stand-in for the curvature. A gradient's magnitude also depends on how far the weight is from the minimizer, and on noise, which the rest of this post takes up. And because that magnitude changes as training moves, RMSProp measures it again at every step.

**Pause and predict:** set $$\beta_2 = 0$$ (no averaging) and $$\epsilon = 0$$. What is RMSProp?

Then $$\sqrt{v_i} = \lvert g_i\rvert$$, and the step is $$\eta\, g_i/\lvert g_i\rvert = \eta\,\mathrm{sign}(g_i)$$. **RMSProp without averaging is exactly sign descent.** So sign descent has two descriptions: steepest descent under the fixed max norm, as in Part 2, and under $$\lVert\cdot\rVert_D$$ with $$D = \mathrm{diag}(\lvert g_1\rvert, \lvert g_2\rvert)$$, whose scales are the current gradient magnitudes, so that $$D^{-1} g$$ has every entry equal to $$\pm 1$$. Both norms are per-weight, which is all Part 2's rotation argument used.

**RMSProp is steepest descent under a per-weight norm whose scales are measured from the gradients. Measured from the current gradient alone, the scale is that gradient's magnitude, and RMSProp becomes sign descent.**

That leaves one design choice to explain: why average over time ($$\beta_2 > 0$$) instead of using the current gradient's magnitude? The answer comes from looking at the gradient the way a statistician would.

---

## A gradient is a measurement

Each gradient in real training is computed on a mini-batch, a small random sample of the training data. So it is a noisy measurement of the true gradient, the way a poll of 1,000 voters is a noisy measurement of an election. To see what that does to a step, we look at one weight. We need one standard definition and a model.

<div class="box-definition" markdown="1">

The **variance** of a random quantity $$X$$ is the average squared distance of $$X$$ from its average. It can be computed as

$$
\mathrm{Var}(X) = (\text{average of } X^2) - (\text{average of } X)^2 .
$$

Its square root is the **standard deviation**: the typical distance of $$X$$ from its average.

</div>

<div class="box-definition" markdown="1">

**The model.** Fix one weight. Let $$\bar g$$ be the gradient of the loss on the full training data with respect to this weight, at the current weights: the **signal**, a fixed number we never see. Each mini-batch gives one **reading** $$g$$ of it:

$$
g = \bar g + \xi, \qquad \xi \sim \mathcal N(0, \sigma^2).
$$

The error $$\xi$$ is random, and its standard deviation $$\sigma$$, the **noise**, is fixed. So only $$g$$ changes from mini-batch to mini-batch. The **signal-to-noise ratio** is

$$
s = \bar g/\sigma .
$$

We take $$\bar g > 0$$, so a step that decreases the weight lowers the loss. The case $$\bar g < 0$$ is the mirror image.

</div>

Take $$\bar g = 2$$ and $$\sigma = 2$$, so $$s = 1$$. The readings land around 2: say 3.1, 0.4, −0.8, 2.6. Sign descent keeps only each reading's sign. Since $$\bar g > 0$$, a positive reading has the right sign and a negative one, like −0.8, has the wrong sign. So the question is: how often does a reading land above 0?

<div class="box-derivation" markdown="1">

Divide by $$\sigma$$, which never changes a sign. The standardized error $$Z = \xi/\sigma$$ follows the standard normal distribution, so

$$
P(g > 0) = P(\xi > -\bar g) = P(Z > -s) = P(Z < s) = \Phi(s),
$$

where $$\Phi$$ is the standard normal cumulative distribution function (cdf). The third equality uses the symmetry of $$Z$$ around 0.

</div>

![How often one reading has the right sign](/assets/posts/shape-of-a-step/p2bfig1_sign_prob.svg)
*Left: the probability density (pdf) of one reading divided by $$\sigma$$, for $$\bar g = 2$$ and $$\sigma = 2$$: a bell curve centred at $$s = 1$$, with the four example readings as ticks. Everything right of 0 has the right sign (84.1% of the area); everything left of 0 has the wrong sign (15.9%). Right: that probability, $$\Phi(s)$$, as the signal-to-noise ratio varies; the green point is the left panel's 84.1%. The left x-axis is a random reading divided by $$\sigma$$; the right x-axis is the fixed number $$s$$.*

At $$s = 0.1$$ a reading has the right sign 54% of the time, barely better than a coin flip. At $$s = 3$$ it is right 99.9% of the time.

**The chance that one reading has the right sign is $$\Phi(s)$$. It depends on the signal and the noise only through their ratio $$s$$.**

---

## What sign descent does with a noisy reading

Sign descent ignores the magnitude of $$g$$. Every step moves the weight exactly $$\eta$$: downhill when the sign is right, with probability $$p = \Phi(s)$$, and uphill otherwise. So the average progress per step is

$$
\eta\,p - \eta\,(1-p) = \eta\,(2p - 1) = \eta\,\bigl(2\Phi(s) - 1\bigr).
$$

At $$s = 3$$ that is $$0.997\,\eta$$, nearly a **full step** (a step of size $$\eta$$, which sign descent takes every time). At $$s = 0.1$$ it is only $$0.08\,\eta$$. Let's look at that case closely.

**How far single steps fall from the average.** A sign step is always $$\pm\eta$$, so the average of its square is $$\eta^2$$. By the variance definition, at $$s = 0.1$$:

$$
\mathrm{Var} = \eta^2 - (0.08\,\eta)^2 = 0.9937\,\eta^2, \qquad \text{standard deviation} = 0.997\,\eta .
$$

The average step is tiny, $$0.08\,\eta$$, but each actual step lands almost a full $$\eta$$ away from it, above or below.

**Adding up 100 steps.** Suppose $$\bar g$$ and $$\sigma$$ stay the same over these steps, as they do when the minimizer is far away compared with the distance travelled. The readings are independent from step to step, so the steps are too. Averages always add, and for independent steps variances add as well. After $$k$$ steps the total progress therefore has

$$
\text{average } 0.08\,k\,\eta, \qquad \text{standard deviation } 0.997\sqrt{k}\;\eta .
$$

After 100 steps the weight has moved $$8\eta$$ downhill on average, give or take $$10\eta$$: the standard deviation is larger than the average progress. Counting exactly, the weight ends up further downhill 76% of the time, back where it started 6% of the time, and further uphill 18% of the time.

![Average progress and standard deviation of sign descent](/assets/posts/shape-of-a-step/p2bfig2_drift_wobble.svg)
*Thirty runs of sign descent on one weight with $$s = 0.1$$, each step $$\pm\eta$$. The black line is the average progress, $$0.08\,\eta$$ per step, and the grey band is one standard deviation either side of it. At 625 steps the average is twice the standard deviation.*

The average progress grows in proportion to $$k$$, but the standard deviation only in proportion to $$\sqrt k$$, so with enough steps the progress wins. At $$s = 0.1$$ the two are equal after about 157 steps (for small $$s$$, about $$\pi/(2s^2)$$).

**Moving costs something, right or wrong.** So far we measured how far the weight moves. What matters is the loss. Take the loss to be quadratic along this weight, with curvature $$\lambda > 0$$. Then Part 1's second-order Taylor model is exact: a change $$\Delta$$ of the weight changes the loss by

$$
\Delta L = \underbrace{\bar g\,\Delta}_{\text{slope term}} + \underbrace{\tfrac{1}{2}\lambda\,\Delta^2}_{\text{curvature term}} .
$$

The slope term rewards moving the right way. The curvature term is never negative: it is a cost paid on every step, right or wrong, and it grows with the curvature and with the step.

Average both terms over the noise. The slope term needs the average of $$\Delta$$; the curvature term needs the average of $$\Delta^2$$, which by the variance definition is

$$
(\text{average of } \Delta)^2 + \mathrm{Var}(\Delta) .
$$

So the variance computed above costs loss on its own, even though it contributes nothing to the average of $$\Delta$$.

For sign descent, $$\Delta = -\eta\,\mathrm{sign}(g)$$: the average of $$\Delta$$ is $$-\eta\,(2\Phi(s) - 1)$$, and $$\Delta^2 = \eta^2$$ always. Therefore

$$
\mathbb E[\Delta L] = -\eta\,\bar g\,\bigl(2\Phi(s) - 1\bigr) + \tfrac{1}{2}\lambda\,\eta^2 .
$$

With $$\eta = 0.1$$, $$\lambda = 1$$ and $$\sigma = 1$$, so that $$\bar g = s$$:

| $$s$$ | average gain from the slope | cost from the curvature | expected change in loss |
| --- | --- | --- | --- |
| 2 | 0.1909 | 0.005 | −0.1859 |
| 1 | 0.0683 | 0.005 | −0.0633 |
| 0.5 | 0.0191 | 0.005 | −0.0141 |
| 0.25 | 0.0049 | 0.005 | ≈ 0 |
| 0.1 | 0.0008 | 0.005 | +0.0042 |

The gain shrinks as the signal weakens, while the cost stays fixed, because sign descent always takes the same step size. With these numbers, below $$s \approx 0.25$$ the cost wins, and a sign step *raises* the loss on average. (In general, for small $$s$$, that happens once $$s^2$$ falls below about $$0.63\,\lambda\eta/\sigma$$.)

**On average, a sign step makes progress $$\eta\,(2\Phi(s)-1)$$, and every step pays the full curvature cost $$\tfrac12\lambda\eta^2$$, right or wrong. On weights whose readings are mostly noise, each step lands about $$\eta$$ from its average, and the steps raise the loss. The fix is a step size that depends on the reading.**

---

## The best step for a noisy reading

Suppose we step in proportion to the reading, $$\Delta = -c\,g$$, and choose the multiplier $$c$$ that makes the expected change in loss as negative as possible.

<div class="box-derivation" markdown="1">

The average of $$\Delta$$ is $$-c\,\bar g$$. For the curvature term we need the average of $$g^2$$, which the variance definition gives directly: $$\sigma^2 = \mathrm{Var}(g) = (\text{average of } g^2) - \bar g^2$$, so

$$
\text{average of } g^2 = \bar g^2 + \sigma^2 .
$$

The expected change in loss is then

$$
\mathbb E[\Delta L] = -c\,\bar g^2 + \tfrac{1}{2}\lambda\,c^2\,(\bar g^2 + \sigma^2),
$$

a parabola in $$c$$. Setting its derivative to zero gives

$$
c^\ast = \frac{1}{\lambda}\cdot\frac{\bar g^2}{\bar g^2 + \sigma^2} = \frac{1}{\lambda}\cdot\frac{s^2}{1 + s^2} .
$$

</div>

With no noise, $$c^\ast = 1/\lambda$$: Part 1's perfect step. Noise shrinks it by the factor $$s^2/(1+s^2)$$, the same factor as the Wiener filter in signal processing, which scales a noisy observation by signal power over signal-plus-noise power. We take small steps when $$s \approx 0$$ and nearly Part 1's perfect step when $$s$$ is large. No optimizer can use $$c^\ast$$ directly, since it needs $$\bar g$$, $$\sigma$$ and $$\lambda$$; it is the reference to compare against.

**What RMSProp's average estimates.** RMSProp cannot compute $$c^\ast$$, but its averaged denominator gets part of the way. $$v$$ averages the squared readings, so it estimates the average of $$g^2$$, which splits into the two parts we care about:

$$
\underbrace{\text{average of } g^2}_{\text{what } v \text{ tracks}} \;=\; \underbrace{\bar g^2}_{\text{signal}^2} \;+\; \underbrace{\sigma^2}_{\text{noise}^2} .
$$

So $$\sqrt{v}$$ is the readings' typical magnitude, signal and noise together, and on average RMSProp's step is

$$
\frac{\bar g}{\sqrt{\bar g^2 + \sigma^2}} \;=\; \frac{s}{\sqrt{1 + s^2}}
$$

of a full step. Clear readings ($$s$$ large) get close to a full step, as in sign descent. Noisy readings get about $$s$$ of a full step, almost exactly what sign descent already takes on average ($$0.80\,s$$; the two curves in the figure below nearly coincide). So averaging hardly changes how far RMSProp moves on average. It changes which steps are long.

**From how many readings.** With $$\beta_2 = 0$$, the estimate comes from one reading, and it cancels that reading's magnitude exactly. With $$\beta_2 = 0.999$$, $$v$$ averages roughly $$1/(1-\beta_2) = 1{,}000$$ readings, so it barely changes from step to step, and the reading's magnitude passes through to the step:

<div class="side-by-side" markdown="1">

<div class="box-compare" markdown="1">

**Scale from one reading** ($$\beta_2 = 0$$: sign descent)

$$
\begin{aligned}
\sqrt{v} &= \lvert g\rvert \\
\Delta &= -\eta\,\mathrm{sign}(g)
\end{aligned}
$$

Every step is a full step. The reading's magnitude is thrown away.

</div>

<div class="box-compare" markdown="1">

**Scale from many readings** ($$\beta_2$$ near 1: RMSProp)

$$
\begin{aligned}
\sqrt{v} &\approx \sqrt{\bar g^2 + \sigma^2} \\
\Delta &= -\eta\,\frac{g}{\sqrt{\bar g^2 + \sigma^2}}
\end{aligned}
$$

Big readings get big steps. On average a step is $$s/\sqrt{1+s^2}$$ of a full one.

</div>

</div>

So RMSProp is a step proportional to the reading, with multiplier $$c_{\text{RMSProp}} = \eta/\sqrt{\bar g^2 + \sigma^2}$$ (treating $$v$$ as its settled average and ignoring $$\epsilon$$). How does that compare with $$c^\ast$$? Hold the signal $$\bar g$$ fixed and let the noise grow. The best average step falls like $$1/\sigma^2$$, but RMSProp's only like $$1/\sigma$$, and so does sign descent's, $$\eta\,(2\Phi(s) - 1) \approx 0.80\,\eta\,s$$. So on weights whose readings are mostly noise, sign descent and RMSProp step too far. With $$\eta = 0.1$$ and $$\lambda = \sigma = 1$$, RMSProp's multiplier is larger than the best one for every $$s$$ below about 0.32, and 10 times larger at $$s = 0.1$$. (The figure divides each curve by a different constant, so it shows this only through the shapes: the dashed curve falls off faster.)

![Average step of sign descent, RMSProp and the best step](/assets/posts/shape-of-a-step/p2bfig3_avg_step.svg)
*The average step for a fixed signal $$\bar g$$, as the noise grows and $$s$$ falls. Each curve is divided by a constant: $$\eta$$ for sign descent and RMSProp, and Part 1's perfect step $$\bar g/\lambda$$ for the best step. So compare the shapes, not the heights. When the readings are mostly noise, sign descent and RMSProp shrink like $$s$$ (at $$s = 0.1$$: 0.08 and 0.10), while the best step shrinks like $$s^2$$ (0.01).*

Balles and Hennig[^6] read this figure the other way round. Write RMSProp's step as a sign times a length; on average that length is $$s/\sqrt{1+s^2}$$ of a full step. For a step of the form $$c\,\mathrm{sign}(g)$$, the best factor turns out to be $$2\Phi(s) - 1$$, the pink curve, and the purple curve tracks it closely. So on average RMSProp's step length is close to the best length for a sign step, found without ever estimating $$\sigma$$. For a step along the reading itself, the best factor is the Wiener factor $$s^2/(1+s^2)$$, the dashed curve.

The average lengths nearly agree, but where the long steps go does not. A reading far from zero is more likely to have the right sign than one close to zero, so its magnitude says how far to trust it. RMSProp keeps that evidence; sign descent throws it away. The curvature cost stays the same: treating $$v$$ as settled, RMSProp's average $$\Delta^2$$ is $$\eta^2(\bar g^2 + \sigma^2)/(\bar g^2 + \sigma^2) = \eta^2$$, exactly sign descent's. But the gain is larger: on a noisy weight, RMSProp's average gain from the slope is about $$\eta\sigma s^2$$, against sign descent's $$0.80\,\eta\sigma s^2$$. Same cost, more gain. On the one-weight loss $$\tfrac12 w^2$$ with $$\sigma = 1$$ and $$\beta_2 = 0.999$$, starting from $$w = 1$$, the average loss after the weights have settled is:

| $$\eta$$ | sign descent | RMSProp |
| --- | --- | --- |
| 0.1 | 0.0324 | 0.0254 |
| 0.03 | 0.0095 | 0.0075 |
| 0.01 | 0.0032 | 0.0025 |

RMSProp settles about 21% lower than sign descent, at every $$\eta$$.

**An effect size, not a z-score.** On a noisy weight, RMSProp's average step is about $$s$$ of a full step: the signal per single reading, which statisticians call an **effect size**. It is not a z-score, which grows like $$\sqrt n$$ with the number of readings $$n$$; $$s$$ does not. This matters in practice. If a mini-batch of $$B$$ examples averages $$B$$ independent per-example gradients with the same average, its noise $$\sigma$$ shrinks like $$1/\sqrt B$$, so $$s$$ grows like $$\sqrt B$$. Going from a batch of 64 to a batch of 1024 multiplies $$s$$ by 4: at $$s = 0.1$$, RMSProp's average step goes from $$0.10\,\eta$$ to $$0.37\,\eta$$. That is one reason Adam's behaviour, and the learning rate it needs, change with the batch size.

<details markdown="1">
<summary><b>Going deeper: z-scores, t-statistics, and why the step levels off</b></summary>

The z-score of an average of $$n$$ readings divides the signal by the standard deviation *of that average*, $$\sigma/\sqrt n$$:

$$
z = \frac{\bar g}{\sigma/\sqrt n} = \sqrt n\, s .
$$

A t-statistic is the same ratio with $$\bar g$$ and $$\sigma$$ replaced by their estimates from the data. RMSProp's ratio has no $$\sqrt n$$.

RMSProp also never measures $$\sigma$$ on its own. Its $$v$$ tracks the average of $$g^2$$, which is $$\bar g^2 + \sigma^2$$, and it cannot separate the two terms. So it divides by the root-mean-square $$\sqrt{\bar g^2 + \sigma^2}$$ rather than by $$\sigma$$, and its average step, $$s/\sqrt{1+s^2}$$ of a full step, levels off at a full step instead of growing without limit as the signal gets stronger.

</details>

**The best step shrinks a noisy reading by the Wiener factor $$s^2/(1+s^2)$$. RMSProp's averaged denominator estimates the readings' typical magnitude, signal and noise together. Its average step barely differs from sign descent's, close to the effect size $$s$$ on noisy weights, but it gives the long steps to the readings most likely to be right, and that lowers the loss.**

---

## Adam: RMSProp plus momentum

**What is still missing: memory.** RMSProp's denominator averages over many readings, which is why it is steady. Its numerator is still the single newest reading $$g$$, so every step carries that reading's noise in full: a single step is the average step, $$s/\sqrt{1+s^2}$$ of a full one, plus a random part of about $$1/\sqrt{1+s^2}$$ of a full one. At $$s = 0.1$$ that is about 0.1 of a full step of signal against 1 of noise. Part 1 already has a tool that averages the gradient over time: momentum, which builds up along directions where the gradients agree and cancels along directions where they keep reversing. Adam puts it in the numerator.

**Adam**[^2], the most widely used optimizer in deep learning, averages the gradient itself before dividing:

<div class="box-algorithm" markdown="1">

**Adam.** Start with $$m = 0$$ and $$v = 0$$. Repeat, with every operation entry by entry:

1. Compute the gradient $$g = \nabla L(w)$$.
2. Update the average of gradients: $$m \leftarrow \beta_1 m + (1-\beta_1)\, g$$.
3. Update the average of squared gradients: $$v \leftarrow \beta_2 v + (1-\beta_2)\, g^2$$.
4. Update the weights: $$w \leftarrow w - \eta\, \dfrac{m}{\sqrt{v} + \epsilon}$$.

</div>

Here $$m$$ is momentum in normalized form, a running average of the gradient instead of a running sum. (The full algorithm also corrects both averages for starting at zero; see the box below.) Set $$\beta_1 = 0$$ and Adam is RMSProp; set $$\beta_2 = 0$$ and $$\epsilon = 0$$ too and it's sign descent.

On the noisy weight, $$m$$ settles near $$\bar g$$, so Adam's average step is the same as RMSProp's. What changes is the single steps: $$m$$ averages many readings, so it barely moves from one step to the next. With $$\beta_1 = 0.9$$ and independent readings, its standard deviation is $$\sqrt{(1-\beta_1)/(1+\beta_1)}\,\sigma \approx 0.23\,\sigma$$, the same as a plain average of 19 readings (derived in the box below), while its signal stays $$\bar g$$. The figure shows thirty steps of each at $$s = 0.5$$, where the difference is easier to see.

<div class="side-by-side" markdown="1">

<div markdown="1">

<svg aria-label="Thirty RMSProp steps on a noisy weight" role="img" style="display:block" viewBox="0 0 320 236" width="100%">
<text fill="#191919" font-size="13" font-weight="600" text-anchor="middle" x="172" y="16">RMSProp: each step is one reading</text>
<text fill="#e24d8b" font-size="12" text-anchor="middle" x="172" y="32">8 of 30 steps go the wrong way</text>
<line stroke="#ececec" x1="38" x2="307" y1="182" y2="182"></line><line stroke="#ececec" x1="38" x2="307" y1="152" y2="152"></line><line stroke="#ececec" x1="38" x2="307" y1="92" y2="92"></line><line stroke="#ececec" x1="38" x2="307" y1="62" y2="62"></line>
<text fill="#666" font-size="11" text-anchor="end" x="34" y="66">+2</text><text fill="#666" font-size="11" text-anchor="end" x="34" y="96">+1</text><text fill="#666" font-size="11" text-anchor="end" x="34" y="126">0</text><text fill="#666" font-size="11" text-anchor="end" x="34" y="156">−1</text><text fill="#666" font-size="11" text-anchor="end" x="34" y="186">−2</text>
<g fill="#257de0">
<rect height="15.0" width="6" x="41.0" y="107.0"></rect><rect height="10.3" width="6" x="49.9" y="111.7"></rect><rect height="26.3" width="6" x="58.8" y="95.7"></rect><rect height="10.9" width="6" x="85.5" y="111.1"></rect><rect height="9.6" width="6" x="94.4" y="112.4"></rect><rect height="38.0" width="6" x="103.3" y="84.0"></rect><rect height="68.1" width="6" x="112.2" y="53.9"></rect><rect height="25.6" width="6" x="121.1" y="96.4"></rect><rect height="36.0" width="6" x="130.0" y="86.0"></rect><rect height="58.5" width="6" x="138.9" y="63.5"></rect><rect height="34.7" width="6" x="147.8" y="87.3"></rect><rect height="31.4" width="6" x="156.7" y="90.6"></rect><rect height="2.3" width="6" x="174.5" y="119.7"></rect><rect height="3.1" width="6" x="192.3" y="118.9"></rect><rect height="40.9" width="6" x="201.2" y="81.1"></rect><rect height="31.2" width="6" x="210.1" y="90.8"></rect><rect height="13.5" width="6" x="219.0" y="108.5"></rect><rect height="28.5" width="6" x="236.8" y="93.5"></rect><rect height="27.5" width="6" x="245.7" y="94.5"></rect><rect height="14.9" width="6" x="263.5" y="107.1"></rect><rect height="4.8" width="6" x="272.4" y="117.2"></rect><rect height="29.8" width="6" x="281.3" y="92.2"></rect>
</g>
<g fill="#e24d8b">
<rect height="9.2" width="6" x="67.7" y="122"></rect><rect height="28.4" width="6" x="76.6" y="122"></rect><rect height="11.9" width="6" x="165.6" y="122"></rect><rect height="7.8" width="6" x="183.4" y="122"></rect><rect height="45.5" width="6" x="227.9" y="122"></rect><rect height="18.7" width="6" x="254.6" y="122"></rect><rect height="43.4" width="6" x="290.2" y="122"></rect><rect height="22.5" width="6" x="299.1" y="122"></rect>
</g>
<line stroke="#999" x1="38" x2="307" y1="122" y2="122"></line>
<line stroke="#191919" stroke-dasharray="4 3" stroke-width="1.3" x1="38" x2="307" y1="108.6" y2="108.6"></line>
<text fill="#666" font-size="11" text-anchor="end" x="307" y="198">steps →</text>
<line stroke="#191919" stroke-dasharray="4 3" stroke-width="1.3" x1="40" x2="60" y1="228" y2="228"></line><text fill="#666" font-size="11" x="65" y="232">average step, 0.45 of a full step</text>
</svg>

</div>

<div markdown="1">

<svg aria-label="Thirty Adam steps on the same noisy weight" role="img" style="display:block" viewBox="0 0 320 236" width="100%">
<text fill="#191919" font-size="13" font-weight="600" text-anchor="middle" x="172" y="16">Adam: each step is an average</text>
<text fill="#257de0" font-size="12" text-anchor="middle" x="172" y="32">every step goes the right way</text>
<line stroke="#ececec" x1="38" x2="307" y1="182" y2="182"></line><line stroke="#ececec" x1="38" x2="307" y1="152" y2="152"></line><line stroke="#ececec" x1="38" x2="307" y1="92" y2="92"></line><line stroke="#ececec" x1="38" x2="307" y1="62" y2="62"></line>
<text fill="#666" font-size="11" text-anchor="end" x="34" y="66">+2</text><text fill="#666" font-size="11" text-anchor="end" x="34" y="96">+1</text><text fill="#666" font-size="11" text-anchor="end" x="34" y="126">0</text><text fill="#666" font-size="11" text-anchor="end" x="34" y="156">−1</text><text fill="#666" font-size="11" text-anchor="end" x="34" y="186">−2</text>
<g fill="#257de0">
<rect height="9.2" width="6" x="41.0" y="112.8"></rect><rect height="9.3" width="6" x="49.9" y="112.7"></rect><rect height="11.0" width="6" x="58.8" y="111.0"></rect><rect height="9.0" width="6" x="67.7" y="113.0"></rect><rect height="5.2" width="6" x="76.6" y="116.8"></rect><rect height="5.8" width="6" x="85.5" y="116.2"></rect><rect height="6.2" width="6" x="94.4" y="115.8"></rect><rect height="9.4" width="6" x="103.3" y="112.6"></rect><rect height="15.2" width="6" x="112.2" y="106.8"></rect><rect height="16.3" width="6" x="121.1" y="105.7"></rect><rect height="18.3" width="6" x="130.0" y="103.7"></rect><rect height="22.3" width="6" x="138.9" y="99.7"></rect><rect height="23.5" width="6" x="147.8" y="98.5"></rect><rect height="24.3" width="6" x="156.7" y="97.7"></rect><rect height="20.7" width="6" x="165.6" y="101.3"></rect><rect height="18.8" width="6" x="174.5" y="103.2"></rect><rect height="16.2" width="6" x="183.4" y="105.8"></rect><rect height="14.9" width="6" x="192.3" y="107.1"></rect><rect height="17.5" width="6" x="201.2" y="104.5"></rect><rect height="18.8" width="6" x="210.1" y="103.2"></rect><rect height="18.3" width="6" x="219.0" y="103.7"></rect><rect height="11.9" width="6" x="227.9" y="110.1"></rect><rect height="13.6" width="6" x="236.8" y="108.4"></rect><rect height="15.0" width="6" x="245.7" y="107.0"></rect><rect height="11.6" width="6" x="254.6" y="110.4"></rect><rect height="11.9" width="6" x="263.5" y="110.1"></rect><rect height="11.2" width="6" x="272.4" y="110.8"></rect><rect height="13.1" width="6" x="281.3" y="108.9"></rect><rect height="7.4" width="6" x="290.2" y="114.6"></rect><rect height="4.4" width="6" x="299.1" y="117.6"></rect>
</g>
<g fill="#e24d8b">
</g>
<line stroke="#999" x1="38" x2="307" y1="122" y2="122"></line>
<line stroke="#191919" stroke-dasharray="4 3" stroke-width="1.3" x1="38" x2="307" y1="108.6" y2="108.6"></line>
<text fill="#666" font-size="11" text-anchor="end" x="307" y="198">steps →</text>
<line stroke="#191919" stroke-dasharray="4 3" stroke-width="1.3" x1="40" x2="60" y1="228" y2="228"></line><text fill="#666" font-size="11" x="65" y="232">average step, the same as RMSProp's</text>
</svg>

</div>

</div>

*Thirty steps in a row on one noisy weight with $$s = 0.5$$, from one simulated run after both averages have settled. Each bar is one step, measured in full steps $$\eta$$: above zero moves the weight toward the minimizer, below zero (magenta) moves it away. The dashed line is the average step, $$s/\sqrt{1+s^2} \approx 0.45$$ of a full step, the same for both. RMSProp's steps range from about −1.5 to +2.3, because each one is a single reading. Adam's stay close to the same average, with most of the noise averaged away by momentum.*

Smoother steps are not the same as a lower loss, though. Each single Adam step is far less noisy: taken from a fixed point at $$s = 0.1$$, its average $$\Delta^2$$ is about $$0.06\,\eta^2$$, a sixteenth of RMSProp's. But consecutive steps share most of their readings, and the weights of the running average sum to 1, so over a run each reading still moves the weight by the same total amount as without momentum. Adding Adam ($$\beta_1 = 0.9$$) to the earlier table:

| $$\eta$$ | sign descent | RMSProp | Adam |
| --- | --- | --- | --- |
| 0.1 | 0.0324 | 0.0254 | 0.0243 |
| 0.03 | 0.0095 | 0.0075 | 0.0074 |
| 0.01 | 0.0032 | 0.0025 | 0.0025 |

Adam settles at most about 4% lower than RMSProp. In this model, momentum makes each step smoother without lowering the loss the weight settles at; for that, $$\eta$$ has to shrink.

Momentum's larger payoff is the one from Part 1: by cancelling the parts of the step that keep reversing direction, it lets a larger learning rate stay stable.

<details markdown="1">
<summary><b>Going deeper: where 1/19 comes from, bias correction, ε, AdamW, and sign descent in practice</b></summary>

**Where 1/19 comes from.** Adam's $$m$$ after $$k$$ steps is $$m = (1-\beta_1)\sum_{j\ge 0}\beta_1^{\,j}\,g_{k-j}$$, a weighted sum of independent readings with weights $$(1-\beta_1)\beta_1^{\,j}$$ that sum to 1. Multiplying a reading by $$a$$ multiplies its variance by $$a^2$$, and for independent readings variances add, so

$$
\mathrm{Var}(m) = (1-\beta_1)^2\sum_{j \ge 0}\beta_1^{2j}\,\sigma^2 = \frac{(1-\beta_1)^2}{1-\beta_1^2}\,\sigma^2 = \frac{1-\beta_1}{1+\beta_1}\,\sigma^2 .
$$

With $$\beta_1 = 0.9$$ this is $$\sigma^2/19$$. This assumes the sum has settled (many steps, bias correction no longer active).

**Bias correction.** Both averages start at zero, so early on they're too small. Adam divides them by $$1-\beta_1^k$$ and $$1-\beta_2^k$$ after $$k$$ steps, which exactly undoes that shrinkage for a steady gradient.

**ε.** The small constant (often $$10^{-8}$$) stops the division from blowing up when a weight's gradients are nearly zero. Where gradients are tiny compared with $$\epsilon$$, Adam stops being sign-like and acts like gradient descent with momentum. In the form of Part 1's momentum, which keeps a running sum of gradients instead of an average, its learning rate is $$\eta(1-\beta_1)/\epsilon$$.

**AdamW.** Weight decay pulls every weight a little toward zero each step. Adding it to the gradient, as was common, sends it through Adam's per-weight scaling, so weights with large gradients get decayed less. AdamW[^5] applies it directly to the weights instead, outside the per-weight scaling. It's a small change that made a big practical difference.

**Sign descent in practice.** **Lion**[^3], an optimizer found by an automated search over update rules, combines the same two ingredients differently: it takes the sign of a momentum-like average, so it is sign descent with memory. **signSGD**[^4] uses plain sign descent to make distributed training cheap: machines send each other only signs, one bit per weight instead of 32.

</details>

**What none of them change.** Sign descent, RMSProp and Adam all use per-weight norms, so all three inherit the limitation from Part 2: their steps change when the coordinates are rotated, while gradient descent's does not. Averaging and momentum change how the scales are measured and how much the steps jitter, not which directions the norm can line up with.

Each piece now has one job. **The denominator (RMSProp) sets a per-weight norm, with scales $$\sqrt{v_i}$$ measured from the gradients and averaged over many readings, so that a step's length follows its reading's magnitude and the long steps go to the readings most likely to be right. The numerator (momentum) makes each step smooth. Adam is both, and like every per-weight norm, it cannot turn with the level sets.**

---

## The map so far

Every optimizer in this series answers two questions. **Memory:** is the gradient in its step the current reading, or a running average of readings? **Geometry:** which norm measures a step?

|  | Euclidean norm | H-norm | Per-weight norms (max norm, $$\lVert\cdot\rVert_D$$) |
| --- | --- | --- | --- |
| **Current gradient only** | gradient descent | Newton | sign descent, RMSProp |
| **Past gradients too** | momentum (running sum) | — | Adam (and Lion) |

Adam sits in the corner: memory from momentum, and a per-weight norm from RMSProp. And every per-weight norm measures each weight on its own, as if it had nothing to do with the others.

For a network layer, that's a strange assumption. A $$1000 \times 1000$$ weight matrix isn't a million unrelated knobs. It's a single object that takes an input vector and turns it into an output vector: a **map**. What would a norm for maps look like? That's Part 4, and its answer is Muon.

[^1]: Tijmen Tieleman, Geoffrey Hinton, “Lecture 6.5: RMSProp”, *COURSERA: Neural Networks for Machine Learning*, 2012.
[^2]: [Diederik Kingma, Jimmy Ba, “Adam: A Method for Stochastic Optimization”, ICLR 2015.](https://arxiv.org/abs/1412.6980)
[^3]: [Xiangning Chen et al., “Symbolic Discovery of Optimization Algorithms”, NeurIPS 2023.](https://arxiv.org/abs/2302.06675)
[^4]: [Jeremy Bernstein, Yu-Xiang Wang, Kamyar Azizzadenesheli, Anima Anandkumar, “signSGD: Compressed Optimisation for Non-Convex Problems”, ICML 2018.](https://arxiv.org/abs/1802.04434)
[^5]: [Ilya Loshchilov, Frank Hutter, “Decoupled Weight Decay Regularization”, ICLR 2019.](https://arxiv.org/abs/1711.05101)
[^6]: [Lukas Balles, Philipp Hennig, "Dissecting Adam: The Sign, Magnitude and Variance of Stochastic Gradients", ICML 2018.](https://arxiv.org/abs/1705.07774)

<!-- MathJax -->
<script type="text/javascript"
  src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.3/MathJax.js?config=TeX-AMS_CHTML">
</script>
