---
layout: post
title: "The Shape of a Step, Part 1: Why Gradient Descent Zigzags"
date: 2026-12-06
---


{% include shape-of-a-step-style.html %}
*This series starts with the most basic optimizer there is, plain gradient descent (SGD), and asks what goes wrong with it. Then it follows, one step at a time, the tools people developed to fix those problems: momentum, Newton's method, sign descent, RMSprop, Adam, and finally Muon. Each one answers a weakness of the one before, and the goal is to see why each idea makes sense, not just what the update rule is.*

Part 1 starts at the beginning. We look at gradient descent, find its biggest weakness (one learning rate has to fit every direction, so in a narrow valley it zigzags), and see how far momentum and Newton's method go toward fixing it. Parts 2 to 4 carry on through RMSprop and Adam to Muon.

---

## In this post, we will go over: {#in-this-post-we-will-go-over}

1. [The setup used throughout the series](#the-setup)
2. [Gradient descent, and where its update comes from](#what-a-learning-rate-really-is)
3. [Why one learning rate can't fit two directions, why the fastest setting zigzags, and what a learning rate really assumes](#one-learning-rate-two-curvatures)
4. [How momentum turns 346 into 56](#momentum-giving-the-ball-a-memory)
5. [Newton: using the real curvature](#newton-using-the-real-curvature)
6. [What's left of the gap](#whats-left-of-the-gap)

---

## 1. The setup <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#the-setup}

Every part of this series works in the same setting, with the same notation, so here it is once.

We have weights $$w \in \mathbb{R}^n$$ and a loss $$L(w)$$. The goal is to find the weights that make $$L$$ as small as possible. We get there one step at a time: from the current weights $$w$$, take a step $$\Delta$$ and move to $$w + \Delta$$. So each step asks:

<blockquote>
<p>Which step <span class="math inline">\(\Delta\)</span> makes <span class="math inline">\(L(w + \Delta)\)</span> as small as possible?</p>
</blockquote>

Every optimizer in the series is a different answer to that question.

<div class="box-definition" markdown="1">

**Notation.**

- $$w$$: the weights, and $$w^{(t)}$$ the weights after $$t$$ steps. Later in the series, a layer's weights will be a matrix $$W$$.
- $$L(w)$$: the loss.
- $$g = \nabla L(w)$$: the gradient, one slope per weight.
- $$\Delta$$: the step, so each update is $$w \leftarrow w + \Delta$$.
- $$\eta$$: the learning rate.
- $$H = \nabla^2 L(w)$$: the Hessian, the matrix of second derivatives. Its eigenvalues $$\lambda_i$$ are the bowl's curvatures.
- $$\kappa = \lambda_{\max}/\lambda_{\min}$$: the condition number, defined properly below.

</div>

### The running example we will use

Here is a bowl with two weights:

$$
L(w_1, w_2) = \tfrac{1}{2}\left(w_1^2 + 100\, w_2^2\right)
$$

Its minimum is obviously at $$(0, 0)$$. Give each weight its own learning rate and gradient descent lands there in **one step**. Give them one shared learning rate, the best one there is, and it takes **346 steps** to get 1000 times closer.

![Gradient descent zigzagging down a narrow valley](/assets/posts/shape-of-a-step/fig0_zigzag.svg)
*Gradient descent on this bowl at its best learning rate. It bounces from wall to wall of the narrow valley and is still far from the minimum after 60 steps.*

## 2. Gradient descent <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#what-a-learning-rate-really-is}

Back to the question from the setup: which step $$\Delta$$ makes $$L(w + \Delta)$$ as small as possible? Answering it exactly would mean knowing $$L$$ everywhere, and that is the whole problem again. What we can compute is local: standing at $$w$$, we know the loss there and its gradient $$g$$, one slope per weight.

So every optimizer in this series follows the same recipe: **build a simple model of the loss that is accurate near $$w$$, and take the step that minimizes the model.** Different models give different optimizers. Gradient descent comes from the simplest one, and seeing which model it uses tells us exactly what it gets wrong.

### A model of the loss

Standing at $$w$$, everything we can measure is local: the loss there, its slope $$g$$, and, if we are willing to pay for it, how that slope itself changes. Taylor's theorem is the tool that turns exactly this information into a model of the loss nearby: a polynomial in the step $$\Delta$$, built only from derivatives at $$w$$, that gets more accurate the closer we stay to $$w$$. Each extra term uses one more derivative, so how many terms we keep is a choice about how much we know about the loss, and how much we pay to compute it. Expanding the loss around $$w$$ gives

$$
L(w + \Delta) \;=\; L(w) \;+\; \underbrace{g^\top \Delta}_{\text{slope}}
\;+\; \underbrace{\tfrac{1}{2}\,\Delta^\top H \Delta}_{\text{curvature}}
\;+\; \cdots
$$

where $$H = \nabla^2 L(w)$$ is the Hessian from the setup. The gradient says how fast the loss changes; the Hessian says how fast the *gradient* changes, which is how much the loss curves.

**For a quadratic loss, this expansion is not an approximation at all.** A quadratic's Hessian is the same everywhere, and every derivative beyond the second is zero, so the "$$\cdots$$" is empty: the slope and curvature terms give $$L(w+\Delta)$$ exactly, for any step, however large. Our running example is such a bowl, with $$H = \mathrm{diag}(1, 100)$$ at every point. A real network's loss is not, and its model can only be trusted near $$w$$. Keep this in mind: every optimizer in this series is a choice of which Taylor terms to keep and which to replace, and on a quadratic, keeping both of them loses nothing.

Keep only the slope term and we get the linear forecast $$L(w) + g^\top \Delta$$. It is only an approximation of $$L$$ near $$w$$: step too far and the curvature term we dropped takes over, and the forecast drifts away from the real loss. Worse, the forecast alone has no minimum. It keeps going down as long as we keep walking against $$g$$, however far that takes us from where it can be trusted.

So we add a **penalty** on the size of the step, and minimize

$$
\min_{\Delta}\; \underbrace{g^\top \Delta}_{\text{forecast: go
downhill}} \;+\; \underbrace{\frac{1}{2\eta}\lVert \Delta
\rVert^2}_{\text{penalty: don't go far}} .
$$

The penalty is never negative and grows with the square of the step, so it rewards small steps: it keeps us where the forecast can be trusted. (It is quadratic, like the curvature term we dropped.) $$\eta > 0$$ sets how strong it is: a small $$\eta$$ means a heavy penalty and short steps.

<div class="box-derivation" markdown="1">

To minimize the objective above, take its derivative with respect to $$\Delta$$, set it to zero, and rearrange for the step:

$$
\nabla_{\Delta}\Big(g^\top \Delta + \frac{1}{2\eta}\lVert \Delta \rVert^2\Big)
\;=\; g + \frac{1}{\eta}\,\Delta \;=\; 0
\qquad\Longrightarrow\qquad
\Delta = -\eta\, g .
$$

Why is this the best step and not the worst? A zero derivative only marks a flat point, and in general that could be a peak or a saddle. Here it can't be: the forecast is a straight line and the penalty curves up in every direction, so the objective is a bowl in $$\Delta$$, and a bowl's only flat point is its bottom. Taking that step gives

$$
w + \Delta \;=\; w - \eta\, g ,
$$

which is exactly the gradient descent update.

</div>

<div class="box-algorithm" markdown="1">

**Gradient descent.** Repeat:

1. Compute the gradient $$g = \nabla L(w)$$.
2. Take the step from the derivation, $$\Delta = -\eta\, g$$:

$$
w \leftarrow w + \Delta \;=\; w - \eta\, g .
$$

</div>

![Forecast plus penalty](/assets/posts/shape-of-a-step/fig1_forecast_penalty.svg)
*One weight. Left: the linear forecast alone has no bottom. Right: adding the penalty turns it into a bowl (blue), and the best step lands exactly at that bowl's bottom.*

So gradient descent is not an arbitrary rule: every update is the minimizer of forecast plus penalty, and the learning rate $$\eta$$ is the penalty's strength.

## 3. One learning rate, two curvatures <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#one-learning-rate-two-curvatures}

Now let's apply the gradient descent algorithm on our running example, $$L = \tfrac{1}{2}(w_1^2 + 100\, w_2^2)$$.

<div class="box-derivation box-example" markdown="1">

The gradient has one slope per weight. Plug each into $$w \leftarrow w - \eta\, g$$ on its own:

<div class="side-by-side" markdown="1">

<div class="box-compare" markdown="1">

**Flat weight $$w_1$$**, curvature 1

Slope: $$\frac{\partial L}{\partial w_1} = w_1$$

$$
\begin{aligned}
w_1 &\leftarrow w_1 - \eta\, w_1 \\
&= (1-\eta)\, w_1
\end{aligned}
$$

Factor per step: $$1-\eta$$

</div>

<div class="box-compare" markdown="1">

**Steep weight $$w_2$$**, curvature 100

Slope: $$\frac{\partial L}{\partial w_2} = 100\, w_2$$

$$
\begin{aligned}
w_2 &\leftarrow w_2 - \eta \cdot 100\, w_2 \\
&= (1-100\,\eta)\, w_2
\end{aligned}
$$

Factor per step: $$1-100\,\eta$$

</div>

</div>

</div>

We see two things. First, the two weights don't depend on each other: each follows its own course. Second, every step simply multiplies each weight by its own fixed **factor**. After $$t$$ steps, a weight is its starting value times $$(\text{factor})^t$$, so the factor decides everything. For a weight with curvature $$\lambda$$, the factor, and the condition for the weight to shrink, are:

$$
\text{factor} = 1-\eta\lambda ,
\qquad\qquad
\text{shrinks} \;\iff\; \lvert 1-\eta\lambda\rvert < 1 \;\iff\; 0 < \eta < \frac{2}{\lambda} .
$$

Here is what each range of factors does to a weight that starts at 1:

| Factor | Example | Weight after 0, 1, 2, 3 steps | What happens |
| --- | --- | --- | --- |
| between 0 and 1 | 0.5 | $$1 \to 0.5 \to 0.25 \to 0.125$$ | shrinks smoothly toward the minimum |
| exactly 0 | 0 | $$1 \to 0 \to 0 \to 0$$ | lands on the minimum in one step |
| between −1 and 0 | −0.5 | $$1 \to -0.5 \to 0.25 \to -0.125$$ | overshoots and flips sign every step, but still shrinks: a zigzag |
| exactly −1 | −1 | $$1 \to -1 \to 1 \to -1$$ | bounces between 1 and −1 forever |
| bigger than 1 in size | −2 | $$1 \to -2 \to 4 \to -8$$ | grows every step and blows up |

**The factor's size decides whether that weight converges and, if it does, how fast: below 1 it shrinks, and the closer to 0, the faster. Its sign decides the path: a negative factor overshoots every step, which is the zigzag.**

We have to choose one $$\eta$$ to serve both weights.

- **Prioritize the steep weight**, $$\eta = 1/100$$. Then $$w_2$$'s factor is 0, and it lands at zero in one step. But $$w_1$$'s factor is 0.99: it only shrinks by 1% per step, so it alone needs about 690 steps to get 1000 times smaller.
- **Prioritize the flat weight**, $$\eta = 1$$. Then $$w_1$$ lands in one step. But $$w_2$$'s factor is $$-99$$, and it explodes.

So the best $$\eta$$ is somewhere in between. Closer to 1/100, or to 1? Before reading on, try it on a gentler bowl where the picture is easy to draw.

<div class="box-exercise" markdown="1">

**A gentler bowl.** Take curvatures 1 and 4 instead: $$L = \tfrac{1}{2}(w_1^2 + 4\,w_2^2)$$. One step multiplies $$w_1$$ by $$1-\eta$$ and $$w_2$$ by $$1-4\eta$$. Sketch the size of each multiplier against $$\eta$$, from 0 to 2.2. Each one is a V.

1. For which $$\eta$$ does each weight shrink toward zero?
2. Progress is limited by whichever weight shrinks least, so the best learning rate solves a min-max problem: $$\min_{\eta}\, \max\left(\lvert 1-\eta\rvert,\, \lvert 1-4\eta\rvert\right)$$. Which $$\eta$$ solves it, and what is the resulting factor?
3. How many steps does it then take to get 1000 times closer?

<details markdown="1">
<summary><b>Answers</b></summary>

1. A weight with curvature $$\lambda$$ shrinks when $$\lvert 1-\eta\lambda\rvert < 1$$, that is $$0 < \eta < 2/\lambda$$. The flat weight allows $$\eta < 2$$, the steep one only $$\eta < 0.5$$. Both must shrink, so $$0 < \eta < 0.5$$.

2. We want $$\min_{\eta}\, \max\left(\lvert 1-\eta\rvert,\, \lvert 1-4\eta\rvert\right)$$. The steep V hits zero at $$\eta = 0.25$$ and climbs back while the flat V is still slowly falling. Left of the crossing the flat V is the max and it is falling; right of it the steep V is the max and it is rising. So the max is smallest exactly where they cross:

   $$
   1 - \eta = 4\eta - 1 \quad\Longrightarrow\quad \eta^\ast = 0.4, \qquad
   \max\left(\lvert 1-\eta^\ast\rvert,\, \lvert 1-4\eta^\ast\rvert\right) =
   0.6 .
   $$

3. Solve $$0.6^t = 1/1000$$: $$t = \ln 1000/\ln(1/0.6) \approx 13.5$$, so **14 steps**.

</details>

</div>

![How fast can gradient descent go](/assets/posts/shape-of-a-step/fig2_v_curves.svg)
*The gentle bowl: the size of each weight's factor against η. The best compromise is η = 0.4, where both factors are 0.6.*

That is the exercise's answer, drawn out. Its lesson holds for any bowl: the two directions split the job between them.

- **The steep direction caps the learning rate.** Its V is narrow, so its factor climbs back past 1 early, at $$\eta = 2/\lambda_{\max}$$. Any larger $$\eta$$ blows up.
- **The flat direction sets how long we wait.** Its V is wide, so under that cap its factor stays above $$1 - 2\lambda_{\min}/\lambda_{\max}$$, close to 1 when the curvatures are far apart, and it shrinks slowly.

The best $$\eta$$ sits where the two V's cross. How bad that is depends only on how different the two curvatures are.

<div class="box-definition" markdown="1">

A bowl's curvatures are the eigenvalues of its Hessian $$H$$, and its flattest and steepest directions are the matching eigenvectors. The **condition number** is the ratio of the largest eigenvalue to the smallest:

$$
\kappa = \frac{\lambda_{\max}(H)}{\lambda_{\min}(H)} .
$$

For our bowl, $$H = \mathrm{diag}(1, 100)$$, so $$\kappa = 100$$.

</div>

<div class="box-derivation" markdown="1">

The best $$\eta$$ solves the min-max problem

$$
\min_{\eta}\; \max_i\, \lvert 1 - \eta\lambda_i\rvert ,
$$

and only the two extremes matter: the flat V, $$1 - \eta\lambda_{\min}$$, is the max while it is still falling, and the steep V, $$\eta\lambda_{\max} - 1$$, takes over once it is rising. The max is smallest where they cross:

$$
1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1
\qquad\Longrightarrow\qquad
\eta^\ast = \frac{2}{\lambda_{\min}+\lambda_{\max}} .
$$

Plug it back in. Both weights shrink by the same factor per step:

$$
1 - \eta^\ast\lambda_{\min} \;=\;
\frac{\lambda_{\max}-\lambda_{\min}}{\lambda_{\max}+\lambda_{\min}}
\;=\; \frac{\kappa-1}{\kappa+1} .
$$

</div>

The gentle bowl has $$\kappa = 4$$: a factor of 0.6, and 14 steps. Our bowl has $$\kappa = 100$$: the best $$\eta$$ is $$2/101$$, the factor is $$99/101 \approx 0.980$$, and it takes **346 steps**. That's the number from the opening. Since each step removes only about $$2/\kappa$$ of what's left, the step count grows **in proportion to $$\kappa$$**, about $$3.5\,\kappa$$ steps to get 1000 times closer. Only the ratio matters: multiply the whole loss by 1000 and the best $$\eta$$ simply shrinks by 1000.

Now look at that best learning rate. $$2/101$$ is almost **double** the "natural" $$1/100$$ for the steep weight, and just 1% below $$0.02$$, where the steep weight would explode. At that rate its factor is $$1 - 200/101 \approx -0.98$$: it overshoots the bottom and flips sign every step, barely shrinking. The best gradient descent can do is to deliberately overshoot the steep direction, so the flat one moves a little faster.

**The steep direction caps the learning rate, the flat direction sets the wait, and their ratio $$\kappa$$ is the cost. That's also why gradient descent zigzags: its fastest setting holds the steep direction right at the edge of blowing up, while the flat direction crawls.**

### What the learning rate assumes

Why does one shared learning rate fail like this? Go back to the model gradient descent minimizes and put it next to the Taylor expansion, term by term:

$$
\text{Taylor:}\;\; L(w) + g^\top\Delta + \tfrac{1}{2}\,\Delta^\top
H\,\Delta
\qquad\qquad
\text{gradient descent:}\;\; L(w) + g^\top\Delta +
\tfrac{1}{2}\,\Delta^\top \big(\tfrac{1}{\eta} I\big)\Delta
$$

- The **gradient** (first derivative) is the same: gradient descent uses the true slope $$g$$.
- The **curvature** (second derivative) is replaced: instead of the true $$H$$, the model curves at $$1/\eta$$, **the same in every direction**.

When the true curvature equals $$1/\eta$$, the model is exact, and one step lands on the bottom. Try it on the steep direction of our bowl alone, $$L = \tfrac{1}{2}\cdot 100\, w_2^2$$, which curves at 100. Start at $$w_2 = 1$$, where the gradient is 100, so one step moves to $$w_2 - 100\,\eta$$:

| $$\eta$$ | curvature the model assumes, $$1/\eta$$ | $$w_2$$ after one step |
| --- | --- | --- |
| $$1/200$$ | 200, too curved | $$0.5$$: stops halfway |
| $$1/100$$ | 100, exactly right | $$0$$: lands on the bottom |
| $$1/50$$ | 50, too flat | $$-1$$: overshoots to the other side |

**A learning rate sets one curvature, $$1/\eta$$, for every direction.** The steep direction wants $$1/\eta = 100$$, the flat one $$1/\eta = 1$$, so no single choice can be right for both.

**Remark: tilting the bowl changes nothing here.** A bowl has its own axes, the directions along which it curves at a single rate: the eigenvectors of $$H$$, with its eigenvalues as the curvatures. For our bowl they happen to be the $$w_1$$ and $$w_2$$ axes. Tilting means describing *all* the weights at once in turned coordinates, $$u = Rw$$, with $$R$$ a rotation. (In a network, this is what happens when a layer's inputs are rotated and its weights turn with them to compute the same thing; Part 3 comes back to this, where a weight matrix has special directions of its own.) The Hessian becomes $$R H R^\top$$: same eigenvalues, so the same $$\kappa$$, and only the axes turn. Turn our bowl by 45° and $$H$$ becomes $$\begin{pmatrix} 50.5 & -49.5 \\ -49.5 & 50.5 \end{pmatrix}$$: no longer diagonal, so the weights interact, but the curvatures are still 1 and 100.

Gradient descent doesn't notice, because its model curves at $$1/\eta$$ along *every* direction, tilted or not. In the bowl's own axes the loss splits into independent one-dimensional bowls, one per eigenvalue $$\lambda_i > 0$$, and each shrinks by $$1-\eta\lambda_i$$ per step, exactly as before. So nothing in the analysis of gradient descent, or of momentum below, depends on the tilt. That won't be true of every method. And while a real network's loss isn't one fixed bowl, near a minimum it looks like one, often with a very large $$\kappa$$.

---

## 4. Momentum: giving the ball a memory <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#momentum-giving-the-ball-a-memory}

Look again at the two multipliers at the best learning rate: $$+0.980$$ for the flat weight and $$-0.980$$ for the steep one.

- The steep weight $$w_2$$ flips sign every step, and so does its gradient. Its push goes up, down, up, down. That's the zigzag.
- The flat weight $$w_1$$ has a gradient that points the **same way** every step. That's the slow progress along the valley.

**Pause and predict:** what if each step added up the last several gradients, instead of using only the newest one?

That is **momentum**, Polyak's "heavy ball" method from 1964[^1]. It keeps a running sum $$v$$ of past gradients, with the older ones multiplied by $$\beta$$ (between 0 and 1) every step, and steps along that sum:

<div class="box-algorithm" markdown="1">

**Momentum (heavy ball).** Start with $$v = 0$$. Repeat: compute $$g = \nabla L(w)$$, then update

$$
v \leftarrow \beta\, v + g, \qquad w \leftarrow w - \eta\, v .
$$

</div>

Unrolled, it reads even more simply.

<div class="box-derivation" markdown="1">

Write the algorithm with step numbers:

$$
v^{(t+1)} = \beta\, v^{(t)} + g^{(t)}, \qquad w^{(t+1)} = w^{(t)} -
\eta\, v^{(t+1)} .
$$

The second rule, one step earlier, says $$w^{(t)} - w^{(t-1)} = -\eta\, v^{(t)}$$, so $$-\eta\, v^{(t)}$$ is the previous step. Now expand the update:

$$
\begin{aligned}
w^{(t+1)} &= w^{(t)} - \eta\, v^{(t+1)} \\
&= w^{(t)} - \eta\left(\beta\, v^{(t)} + g^{(t)}\right) \\
&= w^{(t)} - \eta\, g^{(t)} + \beta\left(-\eta\, v^{(t)}\right) \\
&= w^{(t)} \;\underbrace{-\;\eta\, g^{(t)}}_{\text{plain gradient
step}} \;+\; \underbrace{\beta\,\left(w^{(t)} -
w^{(t-1)}\right)}_{\text{inertia: a fraction of the last step}} .
\end{aligned}
$$

</div>

Each step is an ordinary gradient step plus a fraction $$\beta$$ of the step before it, like a ball that keeps rolling the way it was going instead of stopping dead after each push.

The running sum also works as a **confidence** filter. When the gradients keep agreeing, $$v$$ builds up to $$g/(1-\beta)$$, so the effective step grows. When they keep flipping, $$v$$ settles at only $$g/(1+\beta)$$ in size, so the effective step shrinks.

![Momentum as a filter](/assets/posts/shape-of-a-step/fig5_momentum_filter.svg)
*The same rule, v ← βv + g with the β we'll use below, fed two gradient streams of the same size. Gradients that agree build v up to about 3 times one gradient. Gradients that flip keep it near ±0.6. Momentum trusts a direction more the more consistently its gradients point that way.*

So the prediction seems to be: the zigzag cancels, the path smooths out, and we get there faster. Let's run it, with the settings we'll derive below ($$\beta = 81/121 \approx 0.67$$, $$\eta = 4/121 \approx 0.033$$).

![Gradient descent vs momentum paths](/assets/posts/shape-of-a-step/fig4_paths.svg)
*The first 56 steps of each, from the same start on the same bowl, each at its best settings. Gradient descent is still crawling down the valley. Momentum has arrived, after swinging much harder across it.*

Momentum gets 1000 times closer in **56 steps** instead of 346. But look at the path. It isn't smoother at all. It swings **harder** across the valley, out to $$\lvert w_2 \rvert \approx 3.7$$, before it settles. What happened to "the zigzag cancels"?

The filter wasn't spent on smoothing the path. It was spent on **buying a bigger learning rate**. Momentum's $$\eta = 0.033$$ would make plain gradient descent explode, since its limit was 0.02. With memory, the steep direction only blows up past $$\eta\lambda = 2(1+\beta)$$ instead of $$2$$, and the tuned $$\eta$$ sits about 1% inside that new edge, just like gradient descent did. Meanwhile the flat direction, whose gradients agree, gets the full boost. In the filter picture, its effective step is about $$\eta/(1-\beta) = 0.1$$, five times what gradient descent could afford. The steep direction's effective step works out to $$2/101$$, exactly gradient descent's best.

**Momentum still runs the steep direction at the edge. What it buys is a much bigger step for the flat one.** The filter picture is approximate, though. The exact story of why the cost becomes 56 is folded up below.

<details class="extra-section" id="why-the-cost-falls-from-κ-to-κ" markdown="1">
<summary><b>Extra: why the cost falls from κ to √κ</b></summary>

**Position and velocity.** Without momentum, where a weight goes next depends only on where it is now. Its state is one number, its **position**, so each step multiplies it by one number. With momentum it also matters how the weight was moving, its last step, which is its **velocity**. It's like predicting a rolling ball from a photo: you need where it is *and* how fast it's going. Two numbers of state means **two** multipliers.

Take one direction, with coordinate $$x$$ (think $$w_1$$ or $$w_2$$) and curvature $$\lambda$$, so its gradient is $$\lambda x$$. Without momentum, each step multiplied $$x$$ by a fixed number $$r$$. With momentum, we look for the same kind of solution, $$x^{(t)} = r^t$$, and ask which $$r$$ work.

<div class="box-derivation" markdown="1">

The gradient-plus-inertia form, in this one direction:

$$
x^{(t+1)} = \underbrace{x^{(t)} - \eta\lambda\, x^{(t)}}_{\text{gradient
step}} + \underbrace{\beta\,\left(x^{(t)} -
x^{(t-1)}\right)}_{\text{inertia}}
\;=\; (1 + \beta - \eta\lambda)\, x^{(t)} \;-\; \beta\, x^{(t-1)} .
$$

Plug in $$x^{(t)} = r^t$$ and divide by $$r^{t-1}$$:

$$
r^2 - (1 + \beta - \eta\lambda)\, r + \beta = 0 .
$$

</div>

Its two roots are the two multipliers. In general $$x^{(t)}$$ is a mix of $$r_1^t$$ and $$r_2^t$$, so the root with the larger size sets how fast it shrinks.

**Here is the key fact.** The two roots of $$r^2 - Sr + P = 0$$ always multiply to $$P$$, and here $$P = \beta$$.

- If the roots are **real** and different, their product is $$\beta$$, so the larger one is bigger than $$\sqrt\beta$$. One root is always holding things back.
- If the roots are **complex**, they are a conjugate pair of equal size. Both have size exactly $$\sqrt{\beta}$$, **whatever the curvature $$\lambda$$**.

![Multipliers vs momentum roots](/assets/posts/shape-of-a-step/fig3_roots.svg)
*Each multiplier as a point in the complex plane; inside the unit circle means shrinking, and only the outermost point matters. Left: gradient descent's multipliers for every curvature from 1 to 100 spread along the line, and the worst sit at ±0.980. Right: with momentum, every curvature's roots sit on one circle of radius √β ≈ 0.818.*

For a real $$x^{(t)}$$, a complex pair means the weight rocks from side to side while shrinking by a factor of $$\sqrt\beta$$ each step, like a ball in a bowl with friction. The friction sets how fast the rocking dies out (a bigger $$\beta$$ means less friction). The curvature only sets how fast it rocks.

So we want every direction's roots to be complex, with $$\beta$$ as small as possible, since every direction then shrinks at $$\sqrt\beta$$.

<div class="box-derivation" markdown="1">

The roots are complex when the discriminant is negative, $$(1+\beta-\eta\lambda)^2 < 4\beta$$. That is a window of curvatures:

$$
(1-\sqrt\beta)^2 \;<\; \eta\lambda \;<\; (1+\sqrt\beta)^2 ,
$$

which is $$\left(\tfrac{1+\sqrt\beta}{1-\sqrt\beta}\right)^2$$ wide as a ratio. A bigger $$\beta$$ widens it but slows every direction, so pick the $$\beta$$ whose window is exactly $$\kappa$$ wide, with the flattest and steepest directions on its two edges:

$$
\underbrace{\sqrt{\beta} =
\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}}_{\text{momentum's factor
per step}}
\qquad\text{vs.}\qquad
\underbrace{\frac{\kappa-1}{\kappa+1}}_{\text{gradient descent's}}
$$

</div>

It's the same formula with $$\kappa$$ replaced by $$\sqrt\kappa$$. **Momentum behaves like gradient descent on a bowl whose condition number is $$\sqrt\kappa$$.** For our bowl $$\sqrt\kappa = 10$$, so the factor is $$9/11 \approx 0.818$$ instead of $$0.980$$. In terms of what each step removes, that's about 18% instead of 2%, and the step count grows like $$\sqrt\kappa$$ instead of $$\kappa$$. (The tuning above also gives $$\beta = 81/121$$ and $$\eta = 4/(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}})^2 = 4/121$$.)

**Momentum puts every direction on the same circle, so the cost grows like $$\sqrt\kappa$$ instead of $$\kappa$$.** No method that only uses gradients can do fundamentally better on large problems like this[^2].

<details markdown="1">
<summary><b>Exercise and caveats: check the circle, why 56 and not 35, noise, and optimality</b></summary>

**Check the circle.** With $$\beta = 81/121$$ and $$\eta = 4/121$$, find the roots for $$\lambda = 1$$, $$\lambda = 100$$ and $$\lambda = 10$$. - $$\lambda = 1$$: $$1 + \beta - \eta = 198/121$$, and the discriminant $$(198/121)^2 - 4\cdot 81/121$$ is exactly zero. That gives a repeated root at $$9/11 \approx 0.818$$. - $$\lambda = 100$$: $$1+\beta-100\eta = -198/121$$, a repeated root at $$-0.818$$. - $$\lambda = 10$$: $$1+\beta-10\eta = 162/121$$, and $$(162/121)^2 < 4\beta$$, so the roots are complex, each of size $$\sqrt\beta \approx 0.818$$.

**Why 56 and not 35.** A factor of 0.818 per step alone predicts about 35 steps. But at the best tuning, the two extreme directions sit exactly on the window's edges, where the two roots meet. That's *critical damping*, the shock-absorber setting with just enough friction. A repeated root adds a factor that grows with $$t$$. Starting from rest, the steep direction follows exactly $$(1 + 20t/11)(-9/11)^t$$, and that growing factor costs about 20 extra steps.

**Too little, too much.** With $$\beta$$ too small, the extreme roots stay real and the flat direction still crawls. With $$\beta$$ too large, $$\sqrt\beta$$ creeps toward 1 and the ball rocks for a long time.

**The tuning isn't free.** Both gradient descent's best $$\eta = 2/101$$ and momentum's settings use the flattest and steepest curvatures. Momentum's *update* knows nothing about curvature, but the best tuning does.

**Noise.** Everything here uses exact gradients. With SGD, each gradient is a noisy mini-batch estimate, and the $$\sqrt\kappa$$ speed-up does not carry over in general[^3]. For small learning rates, momentum behaves much like plain SGD with a learning rate of $$\eta/(1-\beta)$$[^4].

**Optimality.** The $$\sqrt\kappa$$ lower bound holds for standard gradient-based methods on high-dimensional problems[^5]. (On a tiny 2-weight bowl, conjugate gradient finishes in 2 steps.) Heavy-ball momentum reaches that rate on quadratic bowls like ours, but can fail on other smooth, strongly convex losses[^6]. Nesterov's accelerated method is the one that reaches it in general.

</details>

</details>

---

## 5. Newton: using the real curvature <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#newton-using-the-real-curvature}

Gradient descent kept the true gradient but replaced the curvature $$H$$ with $$\tfrac{1}{\eta} I$$, the same in every direction. What if we keep the real curvature instead?

<div class="box-derivation" markdown="1">

Minimize the second-order Taylor model, curvature term included:

$$
\min_{\Delta}\; g^\top \Delta + \tfrac{1}{2}\,\Delta^\top H \Delta .
$$

Set its gradient with respect to $$\Delta$$ to zero:

$$
g + H\Delta = 0 \qquad\Longrightarrow\qquad \Delta = -H^{-1} g .
$$

</div>

<div class="box-algorithm" markdown="1">

**Newton's method.** Repeat:

1. Compute the gradient $$g = \nabla L(w)$$ and the Hessian $$H = \nabla^2 L(w)$$.
2. Take the step from the derivation, $$\Delta = -H^{-1} g$$:

$$
w \leftarrow w - H^{-1} g .
$$

</div>

On our bowl, $$H = \mathrm{diag}(1, 100)$$ and $$g = (w_1, 100\, w_2)$$, so

$$
H^{-1} g = \left(\tfrac{1}{1}\, w_1,\; \tfrac{1}{100} \cdot 100\,
w_2\right) = (w_1, w_2), \qquad w - H^{-1}g = (0, 0) .
$$

**One step**, from anywhere. That is no accident: on a quadratic, the second-order Taylor model *is* the loss, so the model's minimum is the loss's minimum. Every direction gets its own learning rate, $$1/\lambda_i$$, which is exactly what one shared $$\eta$$ couldn't do. Since the step only depends on the bowl's shape, it works the same for a rotated bowl, at any $$\kappa$$.

The catch is cost. The Hessian of $$N$$ weights has $$N \times N$$ entries: for a network with 100 million weights, that's $$10^{16}$$ numbers, before we even try to invert it. The cheap version keeps only the diagonal, one curvature per weight. That's exact on our bowl, because its directions line up with the weight axes. But turn the bowl by 45° and, as in the remark above, the diagonal becomes 50.5 and 50.5: two equal numbers that can no longer tell steep from flat, and we are back to 346 steps.

**Newton fixes the curvature exactly, but costs $$N^2$$ numbers; its cheap diagonal version breaks as soon as the bowl is rotated.**

---

## 6. What's left of the gap <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#whats-left-of-the-gap}

346, 56, 1. Memory took us from $$\kappa$$ to $$\sqrt\kappa$$ without learning anything about the curvature, and the gap grows fast with lopsidedness: at $$\kappa = 10{,}000$$ it's about 34,500 steps against 690. Here's how the methods compare, and how their cost grows as the bowl gets more lopsided.

![Cost against condition number](/assets/posts/shape-of-a-step/fig6_cost_vs_kappa.svg)
*Steps to get 1000 times closer, against the condition number, on log scales. Gradient descent's cost grows like κ and momentum's like √κ. Knowing the curvature exactly makes it one step at any κ.*

|  | What it knows about curvature | Extra memory | Steps on our bowl |
| --- | --- | --- | --- |
| Gradient descent | one curvature, $$1/\eta$$, for every direction | none | 346 |
| Momentum | the same, plus the last step | 1 number per weight | 56 |
| Per-weight step sizes (the Hessian's diagonal) | each weight's own curvature | 1 number per weight | 1, but 346 if the bowl is tilted 45° |
| Newton (the full Hessian) | everything | $$N \times N$$ numbers | 1 |

Newton closes the whole gap but is too expensive, and its cheap diagonal breaks under rotation. Momentum is cheap but only gets to $$\sqrt\kappa$$.

Look back at how each method measured its step. Gradient descent's penalty, $$\tfrac{1}{2\eta}\lVert\Delta\rVert^2$$, uses the ordinary length, which is **round**: the same in every direction. Newton's, $$\tfrac{1}{2}\Delta^\top H\Delta$$, is shaped like the bowl. So the real question is how to measure the size of a step, its **norm**, and Part 2 comes back to exactly this idea. Here's a strange hint of what a different norm does.

<div class="box-algorithm" markdown="1">

**Sign descent.** Repeat:

1. Compute the gradient $$g = \nabla L(w)$$.
2. Update $$w \leftarrow w - \eta\,\mathrm{sign}(g)$$, with the sign taken entry by entry.

</div>

Sign descent throws away the gradient's size and moves every weight by the same amount. On our bowl, the sign of $$100\,w_2$$ is just the sign of $$w_2$$, so the curvatures drop out completely: sign descent moves on this bowl exactly as it would on a perfectly round one, and $$\kappa$$ stops mattering. It needs a step size that shrinks over time, or it hops around the bottom forever. But tilt the bowl 30°, a change that gradient descent and momentum don't even notice, and in our runs it became slower than plain gradient descent: about 460 steps against 346, even with the best shrinking schedule we found.

Why would throwing information away help, and why does a tilt ruin it? That's where Part 2 begins.

For a beautiful interactive treatment of momentum, see Gabriel Goh's *Why Momentum Really Works*[^7].

[^1]: Boris Polyak, “Some methods of speeding up the convergence of iteration methods”, *USSR Computational Mathematics and Mathematical Physics* 4(5), 1964.
[^2]: Yurii Nesterov, *Introductory Lectures on Convex Optimization: A Basic Course*, 2004, Section 2.1.4. The bound is for methods whose steps stay in the span of past gradients, on problems with more dimensions than steps.
[^3]: [Rahul Kidambi, Praneeth Netrapalli, Prateek Jain, Sham Kakade, “On the insufficiency of existing momentum schemes for stochastic optimization”, ICLR 2018.](https://arxiv.org/abs/1803.05591)
[^4]: [Kun Yuan, Bicheng Ying, Ali H. Sayed, “On the influence of momentum acceleration on online learning”, JMLR 17(192), 2016.](https://jmlr.org/papers/v17/16-157.html)
[^5]: Yurii Nesterov, *Introductory Lectures on Convex Optimization: A Basic Course*, 2004, Section 2.1.4. The bound is for methods whose steps stay in the span of past gradients, on problems with more dimensions than steps.
[^6]: [Laurent Lessard, Benjamin Recht, Andrew Packard, “Analysis and design of optimization algorithms via integral quadratic constraints”, SIAM Journal on Optimization, 2016.](https://arxiv.org/abs/1408.3595)
[^7]: [Gabriel Goh, “Why Momentum Really Works”, Distill, 2017.](https://distill.pub/2017/momentum/)

<!-- MathJax -->
<script type="text/javascript"
  src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.3/MathJax.js?config=TeX-AMS_CHTML">
</script>
