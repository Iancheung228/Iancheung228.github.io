---
layout: post
title: "The Shape of a Step, Part 1: Why Gradient Descent Zigzags"
date: 2026-12-06
---


{% include shape-of-a-step-style.html %}
*This series starts with the most basic optimizer there is, plain gradient descent, and asks what goes wrong with it. Then it follows the fixes people developed, one at a time: momentum, Newton's method, sign descent, RMSProp, Adam, and finally Muon. Each answers a weakness of the one before; the goal is to see why each idea makes sense, not just what the update rule is.*

Part 1 starts at the beginning. We look at gradient descent, find its biggest weakness (one learning rate has to fit every direction, so in a narrow valley it zigzags), and see how far momentum and Newton's method go toward fixing it. Along the way we find that gradient descent and Newton differ in only one place: how each measures the size of a step. Part 2 follows that thread, and Parts 3 and 4 carry on through RMSProp and Adam to Muon.

---

## In this post, we will go over: {#in-this-post-we-will-go-over}

1. [The setup used throughout the series](#the-setup)
2. [Gradient descent, and the model of the loss it minimizes](#gradient-descent)
3. [Why one learning rate can't fit two curvatures](#one-learning-rate-two-curvatures)
4. [Momentum: a step with memory](#momentum)
5. [Newton: using the real curvature](#newton-using-the-real-curvature)
6. [What's left, and a first look at sign descent](#whats-left-and-a-first-look-at-sign-descent)

---

## 1. The setup <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#the-setup}

We have weights $$w \in \mathbb{R}^n$$ and a loss $$L(w)$$, and we want the weights that make $$L$$ as small as possible. We get there one step at a time, from $$w$$ to $$w + \Delta$$, so each step asks:

> Which step $$\Delta$$ makes $$L(w + \Delta)$$ as small as possible?

Every optimizer in the series answers it differently, and we compare them on one running example, a bowl with two weights:

$$
L(w_1, w_2) = \tfrac{1}{2}\left(w_1^2 + 100\, w_2^2\right) .
$$

Its minimizer is $$w^\ast = (0, 0)$$. We call $$w_2$$, the weight with the larger curvature (100 against 1), the **steep weight**, and $$w_1$$ the **flat weight**. Give each weight its own learning rate and gradient descent lands there in one step. Give them one shared learning rate, the best one there is, and it takes 346 steps to get 1000 times closer.

**This post is about that gap: where it comes from, and what it costs to close it.**

![Gradient descent zigzagging down a narrow valley](/assets/posts/shape-of-a-step/fig0_zigzag.svg)
*Gradient descent at its best learning rate, started at (6, 0.8) for visibility: after 60 steps it is still zigzagging in the steep weight w₂ and far from w\* along the flat weight w₁.*

<div class="box-definition" markdown="1">

**Notation**, the same in every part of the series.

- $$w \in \mathbb{R}^n$$: the $$n$$ weights. $$w^{(t)}$$ is the weights after $$t$$ steps; every run starts at $$w^{(0)} = (1, 1)$$ unless stated.
- $$L(w)$$: the loss, and $$w^\ast$$ its minimizer.
- $$g = \nabla L(w)$$: the gradient, one slope per weight.
- $$\Delta$$: the step, so $$w^{(t+1)} = w^{(t)} + \Delta^{(t)}$$. Its size $$\lVert \Delta \rVert$$ is its ordinary (Euclidean) length.
- $$\eta$$: the learning rate.
- $$H = \nabla^2 L(w)$$: the Hessian, the matrix of second derivatives. Its eigenvalues $$\lambda_i$$ are the loss's curvatures along its eigenvectors.
- **Bowl**: a quadratic loss whose curvatures are all positive. Ours has $$H = \mathrm{diag}(1, 100)$$ at every point.
- **$$k$$ times closer**: $$\lVert w^{(t)} - w^\ast \rVert \le \lVert w^{(0)} - w^\ast \rVert / k$$. A method's cost is the number of steps it needs to get 1000 times closer.

</div>

## 2. Gradient descent <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#gradient-descent}

Back to the question: which step $$\Delta$$ makes $$L(w + \Delta)$$ as small as possible? Answering it exactly would mean knowing $$L$$ everywhere, which is the whole problem again. What we can compute is local: at $$w$$, the loss, its gradient $$g$$, and, at a price, the Hessian $$H$$.

Gradient descent, Newton's method and sign descent all follow the same recipe: **build a simple model of the loss that is accurate near $$w$$, and take the step that minimizes the model.**

### A model of the loss

Taylor's theorem turns the local information into such a model: a polynomial in $$\Delta$$, built from derivatives at $$w$$, that gets more accurate the closer we stay to $$w$$:

$$
L(w + \Delta) \;=\; L(w) \;+\; \underbrace{g^\top \Delta}_{\text{slope}}
\;+\; \underbrace{\tfrac{1}{2}\,\Delta^\top H \Delta}_{\text{curvature}}
\;+\; \cdots
$$

The gradient says how fast the loss changes; the Hessian says how fast the *gradient* changes, which is how strongly the loss curves. For a quadratic loss like our bowl, the expansion is exact for any step: the Hessian is constant and every higher derivative is zero. A real network's loss is not quadratic, and the model can only be trusted near $$w$$.

Keep only the slope term and we get the linear **forecast** $$L(w) + g^\top \Delta$$. It has no minimum: it keeps going down as long as we walk against $$g$$, however far that takes us from where it can be trusted. So we add a **penalty** on the step's size, and minimize

$$
\min_{\Delta}\; \underbrace{g^\top \Delta}_{\text{forecast: go
downhill}} \;+\; \underbrace{\frac{1}{2\eta}\lVert \Delta
\rVert^2}_{\text{penalty: don't go far}} .
$$

The penalty grows with the square of the step's size, so it keeps us where the forecast can be trusted. $$\eta > 0$$ sets its strength: a small $$\eta$$ means a heavy penalty and short steps.

![Forecast plus penalty](/assets/posts/shape-of-a-step/fig1_forecast_penalty.svg)
*One weight. Gradient descent's step is the minimizer of forecast plus penalty, a quadratic in Δ; the forecast alone has no minimizer.*

<div class="box-derivation" markdown="1">

Set the derivative with respect to $$\Delta$$ to zero:

$$
\nabla_{\Delta}\Big(g^\top \Delta + \frac{1}{2\eta}\lVert \Delta \rVert^2\Big)
\;=\; g + \frac{1}{\eta}\,\Delta \;=\; 0
\qquad\Longrightarrow\qquad
\Delta = -\eta\, g .
$$

The objective is a quadratic in $$\Delta$$ with Hessian $$I/\eta$$, which is positive definite, so this stationary point is its minimizer.

</div>

<div class="box-algorithm" markdown="1">

**Gradient descent.** Repeat:

1. Compute the gradient $$g = \nabla L(w)$$.
2. Take the step $$\Delta = -\eta\, g$$, that is, $$w \leftarrow w - \eta\, g$$.

</div>

Notice the penalty's form: $$\tfrac{1}{2\eta}\lVert\Delta\rVert^2 = \tfrac{1}{2}\,\Delta^\top\big(\tfrac{1}{\eta} I\big)\Delta$$ is the Taylor curvature term with $$H$$ replaced by $$\tfrac{1}{\eta} I$$. **Gradient descent minimizes forecast plus penalty, and the penalty is itself a curvature term: it assumes the loss curves at $$1/\eta$$ in every direction.**

## 3. One learning rate, two curvatures <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#one-learning-rate-two-curvatures}

Where does the 346 come from? Let's run gradient descent on our bowl and watch each weight.

<div class="box-derivation box-example" markdown="1">

Plug each weight's slope into $$w \leftarrow w - \eta\, g$$ on its own:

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

Each weight follows its own course, and every step multiplies it by its own fixed **factor**, so after $$t$$ steps it is its starting value times $$(\text{factor})^t$$. For a weight with curvature $$\lambda$$:

$$
\text{factor} = 1-\eta\lambda ,
\qquad\qquad
\text{shrinks} \;\iff\; \lvert 1-\eta\lambda\rvert < 1 \;\iff\; 0 < \eta < \frac{2}{\lambda} .
$$

So a factor in $$(0, 1)$$ shrinks the weight steadily, a factor in $$(-1, 0)$$ shrinks it while flipping its sign every step (a zigzag), and a factor with absolute value above 1 blows it up.

One $$\eta$$ has to serve both weights. $$\eta = 1/100$$ suits the steep weight (factor 0, done in one step) but leaves the flat weight a factor of 0.99: it shrinks by only 1% per step. $$\eta = 1$$ suits the flat weight but gives the steep one a factor of $$-99$$, and it explodes. So the best $$\eta$$ is in between. Closer to 1/100, or to 1? Before reading on, try it on a gentler bowl.

<div class="box-exercise" markdown="1">

**A gentler bowl.** Take curvatures 1 and 4 instead: $$L = \tfrac{1}{2}(w_1^2 + 4\,w_2^2)$$. Sketch the absolute value of each factor against $$\eta$$, from 0 to 2.2. Each one is a V.

1. For which $$\eta$$ does each weight shrink toward zero?
2. Progress is limited by whichever weight shrinks least, so the best learning rate solves $$\min_{\eta}\, \max\left(\lvert 1-\eta\rvert,\, \lvert 1-4\eta\rvert\right)$$. Which $$\eta$$ solves it, and what is the resulting factor?
3. How many steps does it then take to get 1000 times closer?

<details markdown="1">
<summary><b>Answers</b></summary>

1. A weight with curvature $$\lambda$$ shrinks when $$0 < \eta < 2/\lambda$$. The flat weight allows $$\eta < 2$$, the steep one only $$\eta < 0.5$$. Both must shrink, so $$0 < \eta < 0.5$$.

2. The steep V hits zero at $$\eta = 0.25$$ and climbs back while the flat V is still slowly falling. Left of the crossing the flat V is the max and it is falling; right of it the steep V is the max and it is rising. So the max is smallest exactly where they cross:

   $$
   1 - \eta = 4\eta - 1 \quad\Longrightarrow\quad \eta^\ast = 0.4, \qquad
   \max\left(\lvert 1-\eta^\ast\rvert,\, \lvert 1-4\eta^\ast\rvert\right) =
   0.6 .
   $$

3. Solve $$0.6^t = 1/1000$$: $$t = \ln 1000/\ln(1/0.6) \approx 13.5$$, so **14 steps**.

</details>

</div>

The exercise's lesson holds for any bowl. Call the eigenvector of $$H$$ with the largest curvature the **steep direction** and the one with the smallest the **flat direction** (on our bowl, the $$w_2$$ and $$w_1$$ axes):

- The steep direction caps the learning rate. Its V is narrow: past $$\eta = 2/\lambda_{\max}$$ its factor's absolute value exceeds 1, and it blows up.
- The flat direction sets the wait. Its V is wide: under that cap its factor stays above $$1 - 2\lambda_{\min}/\lambda_{\max}$$, close to 1 when the curvatures are far apart.

![How fast can gradient descent go](/assets/posts/shape-of-a-step/fig2_v_curves.svg)
*The gentle bowl: the absolute value of each weight's factor against η. The two V's cross at η = 0.4, at 0.6.*

The best $$\eta$$ sits where the two V's cross, and how bad that is depends only on how different the curvatures are.

<div class="box-definition" markdown="1">

The **condition number** of a bowl is the ratio of its largest curvature to its smallest, $$\kappa = \lambda_{\max}(H)/\lambda_{\min}(H)$$. Ours has $$\kappa = 100$$.

</div>

<div class="box-derivation" markdown="1">

The best $$\eta$$ solves $$\min_{\eta}\, \max_i\, \lvert 1 - \eta\lambda_i\rvert$$. Since $$\lvert 1-\eta\lambda\rvert$$ is convex in $$\lambda$$, its maximum over $$[\lambda_{\min}, \lambda_{\max}]$$ is at an endpoint, so only the flat and steep directions matter. By the exercise's crossing argument, the max is smallest where their V's cross:

$$
1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1
\quad\Longrightarrow\quad
\eta^\ast = \frac{2}{\lambda_{\min}+\lambda_{\max}} ,
\qquad
1 - \eta^\ast\lambda_{\min}
\;=\; \frac{\kappa-1}{\kappa+1} .
$$

</div>

For our bowl, $$\kappa = 100$$: the best $$\eta$$ is $$2/101$$, the factor is $$99/101 \approx 0.980$$, and that is the 346 steps. Each step removes only about $$2/\kappa$$ of what's left, so the step count grows like $$\kappa$$.

Look at that best learning rate. $$2/101$$ is almost double the "natural" $$1/100$$ for the steep weight, and 1% below $$0.02$$, past which it explodes. Its factor is $$1 - 200/101 \approx -0.98$$: it overshoots 0 and flips sign every step, barely shrinking. **That is why gradient descent zigzags: its fastest setting holds the steep direction at the edge of blowing up, so that the flat direction can crawl a little faster.**

So the trouble is not which learning rate we pick but that there is only one. **One learning rate must serve the steep and flat directions at once, so gradient descent's cost grows like $$\kappa$$.**

---

## 4. Momentum: a step with memory <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#momentum}

Gradient descent uses only the newest gradient. Can the ones it has already seen help, without learning anything about the curvature? Look at the two factors at the best learning rate, $$+0.980$$ for the flat weight and $$-0.980$$ for the steep one:

- The steep weight's gradient flips sign every step: up, down, up, down. That's the zigzag.
- The flat weight's gradient points the same way every step. That's the slow progress along the valley.

So what if each step added up the last several gradients, instead of using only the newest one? That is **momentum**, Polyak's "heavy ball" method from 1964[^1]. It keeps a running sum $$v$$ of past gradients, multiplying the older ones by $$\beta$$ (between 0 and 1) every step, and steps along it:

<div class="box-algorithm" markdown="1">

**Momentum (heavy ball).** Start with $$v = 0$$. Repeat: compute $$g = \nabla L(w)$$, then update

$$
v \leftarrow \beta\, v + g, \qquad w \leftarrow w - \eta\, v .
$$

</div>

Unrolled, it does what §2 said: a gradient descent step plus a fraction $$\beta$$ of the previous step.

<div class="box-derivation" markdown="1">

With step numbers, $$v^{(t+1)} = \beta\, v^{(t)} + g^{(t)}$$ and $$w^{(t+1)} = w^{(t)} - \eta\, v^{(t+1)}$$. The second rule, one step earlier, says $$-\eta\, v^{(t)} = w^{(t)} - w^{(t-1)}$$, the previous step. So

$$
\begin{aligned}
w^{(t+1)} &= w^{(t)} - \eta\left(\beta\, v^{(t)} + g^{(t)}\right) \\
&= w^{(t)} \;\underbrace{-\;\eta\, g^{(t)}}_{\text{plain gradient
step}} \;+\; \underbrace{\beta\,\left(w^{(t)} -
w^{(t-1)}\right)}_{\text{a fraction of the last step}} .
\end{aligned}
$$

</div>

The running sum also filters gradients by how consistently they point one way: a gradient that keeps its sign builds $$v$$ up to $$g/(1-\beta)$$, and one that flips keeps it at $$g/(1+\beta)$$ in absolute value. So the first gets an **effective learning rate** $$\eta/(1-\beta)$$, and the second only $$\eta/(1+\beta)$$.

![Momentum as a filter](/assets/posts/shape-of-a-step/fig5_momentum_filter.svg)
*The running sum v ← βv + g, with β = 81/121 ≈ 0.67, fed a gradient of fixed magnitude that keeps its sign (flat weight) or flips sign (steep weight). The first builds v up to about 3 gradients; the second holds it near ±0.6.*

You might expect the zigzag to cancel, the path to smooth out, and the trip to get faster. Let's run it, with the settings derived in the Extra below ($$\beta = 81/121 \approx 0.67$$, $$\eta = 4/121 \approx 0.033$$).

![Gradient descent vs momentum paths](/assets/posts/shape-of-a-step/fig4_paths.svg)
*The first 56 steps of each, from the same start, at each method's best settings. Gradient descent is still crawling along the flat weight w₁; momentum has reached w\*, after swinging much harder in the steep weight w₂.*

Momentum gets 1000 times closer in 56 steps instead of 346. But look at the path. It isn't smoother at all. It swings **harder** across the valley before it settles. So what happened to the zigzag cancelling?

The filter wasn't spent on smoothing the path. It was spent on buying a bigger learning rate. Momentum's $$\eta = 0.033$$ would make plain gradient descent explode (its limit was 0.02). But the steep weight's gradient flips, so its effective learning rate is only $$\eta/(1+\beta) = 2/101$$, exactly gradient descent's best. It blows up when that exceeds $$2/\lambda$$, that is, when $$\eta\lambda > 2(1+\beta)$$, and the tuned $$\eta$$ sits about 1% inside that edge, just as gradient descent's did. The flat weight's gradient keeps its sign, so it gets $$\eta/(1-\beta) = 0.1$$, five times what gradient descent could afford.

The effective-learning-rate argument is approximate; the exact accounting, and why the cost then grows like $$\sqrt\kappa$$ instead of $$\kappa$$, is folded below.

<details class="extra-section" id="exactly-how-much-momentum-helps" markdown="1">
<summary><b>Extra: exactly how much momentum helps</b></summary>

The effective-learning-rate argument would give the flat weight a factor of $$1 - 0.1 = 0.9$$. The exact answer is better. With momentum each direction has two factors whose product is always $$\beta$$; at the tuned setting both have absolute value $$\sqrt\beta = 9/11 \approx 0.818$$, whatever the curvature, instead of gradient descent's worst 0.980. That is gradient descent's formula $$(\kappa-1)/(\kappa+1)$$ with $$\kappa$$ replaced by $$\sqrt\kappa$$ Here is why.

**Position and last step.** Without momentum, where a weight goes next depends only on where it is now. Its state is one number, its position, so each step multiplies it by one factor. With momentum it also matters how the weight was moving, its last step. Two numbers of state means **two** factors.

Take one direction, with coordinate $$x$$ (think $$w_1$$ or $$w_2$$) and curvature $$\lambda$$, so its gradient is $$\lambda x$$. Without momentum, each step multiplied $$x$$ by a fixed factor $$r$$. With momentum, we look for the same kind of solution, $$x^{(t)} = r^t$$, and ask which $$r$$ work.

<div class="box-derivation" markdown="1">

The gradient-plus-last-step form, in this one direction:

$$
x^{(t+1)} = \underbrace{x^{(t)} - \eta\lambda\, x^{(t)}}_{\text{gradient
step}} + \underbrace{\beta\,\left(x^{(t)} -
x^{(t-1)}\right)}_{\text{last step}}
\;=\; (1 + \beta - \eta\lambda)\, x^{(t)} \;-\; \beta\, x^{(t-1)} .
$$

Plug in $$x^{(t)} = r^t$$ and divide by $$r^{t-1}$$:

$$
r^2 - (1 + \beta - \eta\lambda)\, r + \beta = 0 .
$$

</div>

The two roots are the two factors. In general $$x^{(t)}$$ is a mix of $$r_1^t$$ and $$r_2^t$$, so the root with the larger absolute value sets how fast it shrinks.

**Here is the key fact.** The two roots of $$r^2 - Sr + P = 0$$ always multiply to $$P$$, and here $$P = \beta$$.

- If the roots are **real** and different, their product is $$\beta$$, so the larger one in absolute value exceeds $$\sqrt\beta$$. One root is always holding things back.
- If the discriminant is $$\le 0$$ (**complex** or repeated roots), both roots have absolute value exactly $$\sqrt{\beta}$$, **whatever the curvature $$\lambda$$**.

![Factors vs momentum roots](/assets/posts/shape-of-a-step/fig3_roots.svg)
*Each factor as a point in the complex plane; inside the unit circle means shrinking, and only the outermost point matters. Left: gradient descent's factors for every curvature from 1 to 100 spread along the line, and the worst sit at ±0.980. Right: with momentum, every curvature's two factors sit on one circle of radius √β ≈ 0.818.*

For a real $$x^{(t)}$$, a complex pair means the weight oscillates around 0 while shrinking by $$\sqrt\beta$$ per step. $$\beta$$ alone sets the shrinking; the curvature only sets how fast it oscillates.

So we want every direction's discriminant to be $$\le 0$$, with $$\beta$$ as small as possible, since every direction then shrinks at $$\sqrt\beta$$.

<div class="box-derivation" markdown="1">

The discriminant is $$\le 0$$ when $$(1+\beta-\eta\lambda)^2 \le 4\beta$$. That is a window of curvatures:

$$
(1-\sqrt\beta)^2 \;\le\; \eta\lambda \;\le\; (1+\sqrt\beta)^2 .
$$

We need the window to contain $$[\eta\lambda_{\min}, \eta\lambda_{\max}]$$. Its edge ratio $$\big((1+\sqrt\beta)/(1-\sqrt\beta)\big)^2$$ grows with $$\beta$$, so the smallest $$\beta$$ makes that ratio exactly $$\kappa$$, putting $$\lambda_{\min}$$ and $$\lambda_{\max}$$ on the two edges: $$\eta\lambda_{\min} = (1-\sqrt\beta)^2$$ and $$\eta\lambda_{\max} = (1+\sqrt\beta)^2$$. Adding the square roots of the two gives $$\sqrt\eta\,(\sqrt{\lambda_{\min}} + \sqrt{\lambda_{\max}}) = 2$$, so $$\eta = 4/(\sqrt{\lambda_{\max}}+\sqrt{\lambda_{\min}})^2$$. Dividing them gives $$\sqrt\kappa = (1+\sqrt\beta)/(1-\sqrt\beta)$$, so

$$
\underbrace{\sqrt{\beta} =
\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}}_{\text{momentum's factor
per step}}
\qquad\text{vs.}\qquad
\underbrace{\frac{\kappa-1}{\kappa+1}}_{\text{gradient descent's}}
$$

</div>

It's the same formula with $$\kappa$$ replaced by $$\sqrt\kappa$$. **Momentum behaves like gradient descent on a bowl whose condition number is $$\sqrt\kappa$$.** For our bowl $$\sqrt\kappa = 10$$, so the factor is $$9/11 \approx 0.818$$ instead of $$0.980$$: each step removes about 18% of what's left instead of 2%. The tuning gives $$\eta = 4/(10+1)^2 = 4/121$$ and $$\beta = 81/121$$. No method that only uses gradients can do fundamentally better on large problems like this[^2].

<details markdown="1">
<summary><b>Exercise and caveats: check the circle, why 56 and not 35, noise, and optimality</b></summary>

**Check the circle.** With $$\beta = 81/121$$ and $$\eta = 4/121$$, find the roots for $$\lambda = 1$$, $$\lambda = 100$$ and $$\lambda = 10$$.

- $$\lambda = 1$$: $$1 + \beta - \eta = 198/121$$, and the discriminant $$(198/121)^2 - 4\cdot 81/121$$ is exactly zero. That gives a repeated root at $$9/11 \approx 0.818$$.
- $$\lambda = 100$$: $$1+\beta-100\eta = -198/121$$, a repeated root at $$-0.818$$.
- $$\lambda = 10$$: $$1+\beta-10\eta = 162/121$$, and $$(162/121)^2 < 4\beta$$, so the roots are complex, each of absolute value $$\sqrt\beta \approx 0.818$$.

**Why 56 and not 35.** A factor of 0.818 per step alone predicts about 35 steps. But at the best tuning, the two extreme directions sit exactly on the window's edges, where the two roots meet. That's *critical damping*. A repeated root adds a factor that grows with $$t$$. Starting from rest, the steep direction follows exactly $$(1 + 20t/11)(-9/11)^t$$, and that growing factor costs about 20 extra steps.

**Too little, too much.** With $$\beta$$ too small, the extreme roots stay real and the flat direction still crawls. With $$\beta$$ too large, $$\sqrt\beta$$ creeps toward 1 and the oscillation takes a long time to die out.

**The tuning isn't free.** Both gradient descent's best $$\eta = 2/101$$ and momentum's settings use the flattest and steepest curvatures. Momentum's *update* knows nothing about curvature, but the best tuning does.

**Noise.** Everything here uses exact gradients. In stochastic gradient descent each gradient is a noisy mini-batch estimate, and the $$\sqrt\kappa$$ speed-up does not carry over in general[^3]. For small learning rates, momentum then behaves much like the stochastic method without momentum at a learning rate of $$\eta/(1-\beta)$$[^4].

**Optimality.** The $$\sqrt\kappa$$ lower bound holds for standard gradient-based methods on high-dimensional problems[^2]. (On a tiny 2-weight bowl, conjugate gradient finishes in 2 steps.) Heavy-ball momentum reaches that rate on quadratic bowls like ours, but can fail on other smooth, strongly convex losses[^5]. Nesterov's accelerated method is the one that reaches it in general.

</details>

</details>

Gabriel Goh's *Why Momentum Really Works*[^6] is a beautiful interactive treatment. **Memory gives the flat weight, whose gradient keeps its sign, a much bigger effective learning rate, while the steep weight stays at the edge.**

---

## 5. Newton: using the real curvature <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#newton-using-the-real-curvature}

Gradient descent kept the true gradient but replaced the curvature $$H$$ with $$\tfrac{1}{\eta} I$$. What if we keep the real curvature instead?

<div class="box-derivation" markdown="1">

Minimize the second-order Taylor model, curvature term included. On a bowl $$H$$ is positive definite, so the stationary point is the minimizer:

$$
\min_{\Delta}\; g^\top \Delta + \tfrac{1}{2}\,\Delta^\top H \Delta
\qquad\Longrightarrow\qquad
g + H\Delta = 0 \qquad\Longrightarrow\qquad \Delta = -H^{-1} g .
$$

</div>

<div class="box-algorithm" markdown="1">

**Newton's method.** Repeat:

1. Compute the gradient $$g = \nabla L(w)$$ and the Hessian $$H = \nabla^2 L(w)$$.
2. Take the step $$\Delta = -H^{-1} g$$, that is, $$w \leftarrow w - H^{-1} g$$.

</div>

On our bowl, $$H = \mathrm{diag}(1, 100)$$ and $$g = (w_1, 100\, w_2)$$, so

$$
H^{-1} g = \left(\tfrac{1}{1}\, w_1,\; \tfrac{1}{100} \cdot 100\,
w_2\right) = (w_1, w_2), \qquad w - H^{-1}g = (0, 0) .
$$

**One step**, from anywhere. That is no accident: on a quadratic, the second-order Taylor model *is* the loss. Every direction gets its own learning rate, $$1/\lambda_i$$, which one shared $$\eta$$ couldn't do, on any bowl at any $$\kappa$$. And a bowl is not a special case: near a minimizer $$w^\ast$$ where $$H(w^\ast)$$ is positive definite, Taylor's theorem makes $$L$$ close to the bowl with that Hessian.

The catch is cost. The Hessian of $$n$$ weights has $$n^2$$ entries: for a network with 100 million weights, that's $$10^{16}$$ numbers. The cheap version, which we'll call the **diagonal method**, keeps only the diagonal of $$H$$, so each weight $$w_i$$ gets its own learning rate $$1/H_{ii}$$. On our bowl $$H$$ is diagonal, so this is exact: one step.

Does the diagonal survive a tilt? Tilting the bowl means describing the same weights in rotated coordinates $$u = Rw$$, with $$R$$ a rotation. The Hessian becomes $$RHR^\top$$: same eigenvalues, so the same $$\kappa$$; only the eigenvectors rotate. (The loss is unchanged; only the coordinates change. In a network, weights whose inputs are correlated give $$H$$ off-diagonal entries, which is what a tilt looks like.) Rotated by 45°, our bowl has

$$
RHR^\top = \begin{pmatrix} 50.5 & -49.5 \\ -49.5 & 50.5 \end{pmatrix} .
$$

Gradient descent doesn't care: in $$u$$ the gradient is $$Rg$$, so its step is $$R(-\eta g)$$, the old step rotated, and the same holds for momentum. The diagonal method's numbers, 50.5 and 50.5, can no longer tell steep from flat, so it becomes gradient descent with $$\eta = 1/50.5 = 2/101$$: exactly gradient descent at its best. (Part 2 shows which optimizers notice a rotation; Part 4 comes back to it for weight matrices.) **Newton removes $$\kappa$$ from the cost by using the real curvature, at a cost of $$n^2$$ numbers; the diagonal method is cheap but breaks as soon as the bowl is tilted.**

---

## 6. What's left, and a first look at sign descent <a class="to-toc" href="#in-this-post-we-will-go-over">↑ Contents</a> {#whats-left-and-a-first-look-at-sign-descent}

Where does this leave us? Here are the four methods side by side.

|  | What it knows about curvature | Extra memory | Steps on our bowl |
| --- | --- | --- | --- |
| Gradient descent | one curvature, $$1/\eta$$, for every direction | none | 346 |
| Momentum | the same, plus the last step | 1 number per weight | 56 |
| Diagonal method (per-weight learning rates) | each weight's own curvature | 1 number per weight | 1, but 346 if the bowl is tilted 45° |
| Newton (the full Hessian) | everything | $$n^2$$ numbers | 1 |

Adam also uses per-weight learning rates, but their scale comes from gradient magnitudes, not curvatures (Parts 2 and 3).

Compare gradient descent's and Newton's models. Gradient descent minimizes the forecast plus $$\tfrac{1}{2\eta}\lVert\Delta\rVert^2$$, which measures the step by its ordinary length, the same in every direction. Newton minimizes the same forecast plus $$\tfrac{1}{2}\Delta^\top H\Delta$$, which measures it by $$\sqrt{\Delta^\top H \Delta}$$, a length stretched by the curvature in each direction. **Both minimize the same forecast plus a penalty on the step; the only difference is how the penalty measures the step's size.** A way of measuring a step's size is a **norm**; Part 2 is about that choice. Here is a first look at a different one.

<div class="box-algorithm" markdown="1">

**Sign descent.** Repeat:

1. Compute the gradient $$g = \nabla L(w)$$.
2. Update $$w \leftarrow w - \eta\,\mathrm{sign}(g)$$, with the sign taken entry by entry.

</div>

Sign descent throws away the magnitudes of the gradient's entries and moves every weight by the same amount, $$\eta$$. When $$H$$ is diagonal with positive curvatures, $$g_i = \lambda_i w_i$$ has the sign of $$w_i$$, so each weight simply moves toward 0 by $$\eta$$, whatever its curvature. A fixed $$\eta$$ would end up hopping around 0, so we halve it every step: $$\eta = 1/2, 1/4, 1/8, \dots$$. From any start with every $$\lvert w_i \rvert \le 1$$, this bisects each weight: $$\lvert w_i^{(t)} \rvert \le 2^{-t}$$, at any $$\kappa$$. The schedule uses the starting distance, not the curvature.[^7] Here is what that looks like, and what a tilt does to it.

![Sign descent and gradient descent on the diagonal and the tilted bowl](/assets/posts/shape-of-a-step/fig7_sign_tilt.svg)
*With H diagonal, sign descent (magenta) reaches w\* in a handful of steps while gradient descent (blue) zigzags; tilt the bowl 30° and sign descent falls behind gradient descent, whose progress is the same on both bowls. Right: the largest distance to w\* from each step on, on a log scale.*

Tilted, $$\mathrm{sign}(g)$$ is no longer $$\mathrm{sign}(w)$$, and the bisection argument fails. **When $$H$$ is diagonal, sign descent's cost does not depend on $$\kappa$$ at all; tilt the bowl and it becomes slower than gradient descent.**

When can throwing the magnitudes away help in general, and why does a tilt ruin it? That's where Part 2 begins.

[^1]: Boris Polyak, “Some methods of speeding up the convergence of iteration methods”, *USSR Computational Mathematics and Mathematical Physics* 4(5), 1964.
[^2]: Yurii Nesterov, *Introductory Lectures on Convex Optimization: A Basic Course*, 2004, Section 2.1.4. The bound is for methods whose steps stay in the span of past gradients, on problems with more dimensions than steps.
[^3]: [Rahul Kidambi, Praneeth Netrapalli, Prateek Jain, Sham Kakade, “On the insufficiency of existing momentum schemes for stochastic optimization”, ICLR 2018.](https://arxiv.org/abs/1803.05591)
[^4]: [Kun Yuan, Bicheng Ying, Ali H. Sayed, “On the influence of momentum acceleration on online learning”, JMLR 17(192), 2016.](https://jmlr.org/papers/v17/16-157.html)
[^5]: [Laurent Lessard, Benjamin Recht, Andrew Packard, “Analysis and design of optimization algorithms via integral quadratic constraints”, SIAM Journal on Optimization, 2016.](https://arxiv.org/abs/1408.3595)
[^6]: [Gabriel Goh, “Why Momentum Really Works”, Distill, 2017.](https://distill.pub/2017/momentum/)
[^7]: Counts: with the halving schedule, sign descent gets 1000 times closer in a median of 10 steps at both $$\kappa = 100$$ and $$\kappa = 10{,}000$$ (gradient descent: 346 and 34,539). Tilted 30°, the best schedule found needs about 380 (gradient descent: 346). At 45° it needs about 77; 45° is a special case, which Part 2's footnote explains. Protocol: the median over 200 random starting points of length 1 (seed 1). Step $$t$$ ($$t = 0, 1, \dots$$) uses the learning rate $$\eta_0\gamma^t$$; a run counts the steps until $$\lVert w^{(t)}\rVert$$ drops below $$1/1000$$ and stays there, and is capped at 3000 steps. The untilted counts use the halving schedule, $$\eta_0 = \gamma = 1/2$$. For the tilted bowls, one $$(\eta_0, \gamma)$$ per bowl comes from a coarse grid (36 log-spaced $$\eta_0$$ in $$[0.005, 2]$$; 48 values of $$\gamma$$ in $$[0.3, 0.9995]$$, with $$1-\gamma$$ log-spaced), refined at 30° ($$\eta_0 \in [0.03, 5]$$, $$\gamma \in [0.970, 0.990]$$; best $$\eta_0 \approx 0.62$$, $$\gamma \approx 0.98$$, median about 380), excluding schedules that fail on any start. Fairness: gradient descent gets its best fixed learning rate, $$2/101$$. A schedule tuned to the curvatures would help it too ($$\eta = 1/100$$ and then $$\eta = 1$$ lands in 2 steps), but that needs the curvatures, while sign descent's halving schedule is the same for every $$\kappa$$. Tilted, sign descent loses even with its best schedule.

<!-- MathJax -->
<script type="text/javascript"
  src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.3/MathJax.js?config=TeX-AMS_CHTML">
</script>
