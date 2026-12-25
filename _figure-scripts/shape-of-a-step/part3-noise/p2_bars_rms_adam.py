"""Part 2, inline bar charts: 30 consecutive steps of RMSProp and Adam on one noisy weight, s = 0.5.
Readings g ~ N(0.5, 1). v held at its settled value 0.5^2 + 1 = 1.25. Adam: m = 0.9 m + 0.1 g, warmed up 300 steps.
Steps in units of eta (positive = toward the minimizer). Prints SVG for both panels."""
import numpy as np
gb, sd, b1 = 0.5, 1.0, 0.9
den = np.sqrt(gb**2 + sd**2); avg = gb / den
def run(seed):
    r = np.random.default_rng(seed); g = gb + sd * r.standard_normal(330); m = 0; ms = []
    for x in g: m = b1 * m + (1 - b1) * x; ms.append(m)
    return g[300:] / den, np.array(ms[300:]) / den
best = None
for seed in range(400):
    a, b = run(seed)
    if a.max() > 2.55 or a.min() < -1.95: continue
    score = abs(a.mean() - avg) + abs(b.mean() - avg) + abs(a.std() - 1 / den) + abs(b.std() - 0.2) * 0.5
    if best is None or score < best[0]: best = (score, seed)
seed = best[1]; rms, adam = run(seed)
print(f"seed {seed}: rms mean {rms.mean():.3f} sd {rms.std():.3f} range {rms.min():.2f}..{rms.max():.2f} wrong {int((rms<0).sum())}; "
      f"adam mean {adam.mean():.3f} sd {adam.std():.3f} min {adam.min():.2f} wrong {int((adam<0).sum())}; target avg {avg:.3f}")
Y0, U = 122, 30  # zero line, pixels per unit
def panel(vals, title, sub, subcol, aria, foot):
    xs = [41 + 8.9 * i for i in range(30)]
    pos = "".join(f'<rect height="{v*U:.1f}" width="6" x="{x:.1f}" y="{Y0 - v*U:.1f}"></rect>' for x, v in zip(xs, vals) if v >= 0)
    neg = "".join(f'<rect height="{-v*U:.1f}" width="6" x="{x:.1f}" y="{Y0}"></rect>' for x, v in zip(xs, vals) if v < 0)
    grid = "".join(f'<line stroke="#ececec" x1="38" x2="307" y1="{Y0 - k*U}" y2="{Y0 - k*U}"></line>' for k in (-2, -1, 1, 2))
    labs = "".join(f'<text fill="#666" font-size="11" text-anchor="end" x="34" y="{Y0 - k*U + 4}">{t}</text>' for k, t in ((2, "+2"), (1, "+1"), (0, "0"), (-1, "−1"), (-2, "−2")))
    return f'''<svg aria-label="{aria}" role="img" style="display:block" viewBox="0 0 320 236" width="100%">
<text fill="#191919" font-size="13" font-weight="600" text-anchor="middle" x="172" y="16">{title}</text>
<text fill="{subcol}" font-size="12" text-anchor="middle" x="172" y="32">{sub}</text>
{grid}
{labs}
<g fill="#257de0">
{pos}
</g>
<g fill="#e24d8b">
{neg}
</g>
<line stroke="#999" x1="38" x2="307" y1="{Y0}" y2="{Y0}"></line>
<line stroke="#191919" stroke-dasharray="4 3" stroke-width="1.3" x1="38" x2="307" y1="{Y0 - avg*U:.1f}" y2="{Y0 - avg*U:.1f}"></line>
<text fill="#666" font-size="11" text-anchor="end" x="307" y="{Y0 + 2*U + 16}">steps →</text>
<line stroke="#191919" stroke-dasharray="4 3" stroke-width="1.3" x1="40" x2="60" y1="228" y2="228"></line><text fill="#666" font-size="11" x="65" y="232">{foot}</text>
</svg>'''.replace('\n\n', '\n')
nw = int((rms < 0).sum()); aw = int((adam < 0).sum())
open("/tmp/svg_rms.html", "w").write(panel(rms, "RMSProp: each step is one reading", f"{nw} of 30 steps go the wrong way", "#e24d8b",
     "Thirty RMSProp steps on a noisy weight", f"average step, {avg:.2f} of a full step"))
open("/tmp/svg_adam.html", "w").write(panel(adam, "Adam: each step is an average",
     "every step goes the right way" if aw == 0 else f"{aw} of 30 steps go the wrong way", "#257de0" if aw == 0 else "#e24d8b",
     "Thirty Adam steps on the same noisy weight", "average step, the same as RMSProp's"))
