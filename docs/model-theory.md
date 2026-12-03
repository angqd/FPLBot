# Team strength and xPts: the maths behind the model

This note explains the Poisson model that fits team strength in `fplbot/model/team_strength.py`, and how those fitted rates feed the expected-points model in `fplbot/model/xpts.py`.

## 1. The model

Goals are modelled as Poisson counts. The log of the expected goals is a sum of team effects:

$$
\log \lambda_{\text{home}} = \mu + h + \text{att}_H - \text{def}_A
\qquad
\log \lambda_{\text{away}} = \mu + \text{att}_A - \text{def}_H
$$

- $\text{att}$: how good a team is at scoring (higher is better).
- $\text{def}$: how leaky a team is (higher means it concedes more).
- $h$: home advantage.
- $\mu$: league baseline.

See `team_strength.py` lines 6–7 and 243–300.

## 2. Poisson basics

For a Poisson variable with mean $\lambda$:

$$
P(Y = y) = \frac{\lambda^y e^{-\lambda}}{y!}
$$

The mean and variance are both $\lambda$. The probability of zero goals is $e^{-\lambda}$, which is why the clean-sheet probability in `xpts.py` is $e^{-\lambda_{\text{opp}}}$.

## 3. Maximum likelihood estimation

The log-likelihood for one observation is

$$
\log L(\lambda) = y \log \lambda - \lambda - \log y!
$$

The $\log y!$ term doesn't depend on the parameters, so it can be dropped. Minimising the negative log-likelihood means minimising

$$
\sum_i \left( \lambda_i - y_i \log \lambda_i \right)
$$

This is the `nll` line in the code.

Let $\eta = \log \lambda$, so $\lambda = e^\eta$. The derivative of $e^\eta - y\eta$ with respect to $\eta$ is

$$
\frac{\partial}{\partial \eta}\left( e^\eta - y\eta \right) = \lambda - y
$$

Setting the sum of these to zero says the fitted means match the observed totals. The gradient in the code is the same quantity: `rh = w*(lh - yh)`.

The optimum is unique. Each term is convex in the parameters ($e^{\text{linear}}$ is convex, and $-y \cdot \text{linear}$ is linear), and the ridge penalty is convex too. So L-BFGS-B finds the single global minimum.

## 4. What differs from textbook Poisson

**Time decay.** Each match gets weight

$$
w = e^{-\xi \cdot \text{days ago}}, \qquad \xi = 0.0019 \text{ per day}
$$

This is a half-life of about one year.

**Ridge penalty as a prior.** The objective adds

$$
\frac{1}{2\sigma^2} \sum_t \left[ (\text{att}_t - p_{\text{att}})^2 + (\text{def}_t - p_{\text{def}})^2 \right], \qquad \sigma = 0.2
$$

Maximising likelihood times a Gaussian prior gives the MAP estimate, so this is a penalised MLE. The prior mean $p$ is 0 except for promoted clubs, which get a negative history-based prior. Early in a season the prior dominates. After about 38 matches the data mostly win.

**Non-integer targets.** The "goals" target $y$ is a blend of three sources, renormalised over whichever are present:

$$
y = \frac{0.3 \cdot \text{goals} + 0.35 \cdot \text{xG} + 0.35 \cdot \lambda_{\text{market}}}{\text{sum of weights present}}
$$

Because $y$ is not an integer, this is strictly a quasi-likelihood. The score equations still give consistent estimates of the mean if the mean model is correct.

## 5. How it feeds xPts

Given $\lambda$ for each side of a fixture:

- **Clean sheet:** $P(\text{CS}) = e^{-\lambda_{\text{opp}}}$.
- **Goals conceded (−1 per 2 goals):** $E[\lfloor G/2 \rfloor]$ with $G \sim \text{Poisson}(\lambda)$. The floor becomes a sum of tail probabilities:

$$
\lfloor X/n \rfloor = \sum_{j \ge 1} \mathbf{1}[X \ge jn]
$$

  See `xpts.py` lines 148–151.
- **Saves (1 point per 3):** the same trick, giving $E[\lfloor S/3 \rfloor]$.
