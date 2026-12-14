# Leith (1974): The Regression Correction to the Ensemble Mean

*Notes on "Theoretical Skill of Monte Carlo Forecasts", Monthly Weather Review 102, pp. 409–418, focusing on Sections 3–4 (pp. 412–414).*

## The answer

Yes, equation (2) is the correction. Leith's final forecast is the ensemble mean multiplied by a matrix $\mathbf B$:

$$
\hat{\mathbf u} = \mathbf B\,\bar{\mathbf u},
\qquad
\mathbf B = \mathbf W\left(\mathbf W + m^{-1}\boldsymbol\Delta\right)^{-1}
= \left(\mathbf I + m^{-1}\boldsymbol\Delta\mathbf W^{-1}\right)^{-1}
$$

Here $\bar{\mathbf u} = \frac{1}{m}\sum_{i=1}^m \mathbf u_i$ is the average of the $m$ ensemble members at the forecast time.

---

## Notation

Everything is an **anomaly from the climate mean**, so the climate mean is $\mathbf u = 0$.

Angle brackets $\langle\cdot\rangle$ mean an average over **many forecast cases (the climate)**, not over the members of a single ensemble.

| Symbol | Definition | Meaning |
|---|---|---|
| $\mathbf u_0$ | — | The true state (unknown) |
| $\mathbf u_i$ | — | Ensemble member $i$, for $i = 1, \dots, m$ |
| $\mathbf U$ | $\langle \mathbf u_0 \mathbf u_0^*\rangle$ | Climate covariance (total variance) |
| $\boldsymbol\Delta(t)$ | — | Error covariance, or how big the cloud of possible states is at time $t$. It starts at $\hat{\boldsymbol\Delta}$ (the analysis error) and grows toward $\mathbf U$. |
| $\mathbf W(t)$ | $\mathbf U - \boldsymbol\Delta(t)$ | The **predictable** part of the variance. It equals $\langle \mathbf u_i \mathbf u_0^*\rangle$ and also $\langle \mathbf u_i \mathbf u_j^*\rangle$ for $i \neq j$. It goes to $0$ as predictability is lost. |
| $m$ | — | Ensemble size |

---

## Step 1: The general regression trick (Section 3, p. 412)

Suppose you have some forecast $\tilde{\mathbf u}$ that isn't the best estimate. Use it as a **predictor** and find the matrix $\mathbf B$ that minimizes the mean-square error of $\mathbf B\tilde{\mathbf u}$. This is ordinary least-squares regression:

$$
\mathbf B = \langle \mathbf u_0 \tilde{\mathbf u}^*\rangle\,\langle \tilde{\mathbf u}\tilde{\mathbf u}^*\rangle^{-1}
$$

**Test for "already best":** an estimate is optimal when its error is uncorrelated with the estimate itself:

$$
\langle(\mathbf u_0 - \tilde{\mathbf u})\,\tilde{\mathbf u}^*\rangle = 0
$$

If it is, then $\mathbf B = \mathbf I$ and no correction is needed.

---

## Step 2: The ensemble mean fails that test (p. 414)

$$
\langle(\mathbf u_0 - \bar{\mathbf u})\,\bar{\mathbf u}^*\rangle
= \mathbf W - \left(\mathbf W + m^{-1}\boldsymbol\Delta\right)
= -m^{-1}\boldsymbol\Delta \neq 0
$$

The ensemble mean's error is **anti-correlated** with the ensemble mean, so a regression can improve it.

---

## Step 3: Plug in the two covariances

**Cross-covariance with the truth.** Each member covaries with the truth by $\mathbf W$, so:

$$
\langle \mathbf u_0 \bar{\mathbf u}^*\rangle = \mathbf W
$$

**Covariance of the ensemble mean.** Average over all $m^2$ pairs $(i, j)$:

- The $m$ diagonal pairs ($i = j$) each give $\mathbf U$.
- The $m(m-1)$ off-diagonal pairs ($i \neq j$) each give $\mathbf W$.

$$
\langle \bar{\mathbf u}\bar{\mathbf u}^*\rangle
= \frac{1}{m^2}\Big[m\mathbf U + m(m-1)\mathbf W\Big]
= \mathbf W + m^{-1}(\mathbf U - \mathbf W)
= \mathbf W + m^{-1}\boldsymbol\Delta
$$

**Combine** with Step 1:

$$
\boxed{\mathbf B = \mathbf W\left(\mathbf W + m^{-1}\boldsymbol\Delta\right)^{-1}}
\qquad\text{(Eq. 2)}
$$

---

## What it means: the scalar case

It's easiest to see for a single component, like one wavenumber $k$ in his turbulence model, where all the matrices are diagonal:

$$
B(k,t) = \frac{W}{W + \Delta/m}
= \frac{\text{predictable variance}}{\text{predictable variance} + \text{sampling noise in the mean}}
$$

So $B$ is a **shrinkage factor between 0 and 1** applied to the ensemble mean. It pulls the forecast toward climatology ($0$), like a Wiener filter or ridge regression.

| Situation | What happens | Interpretation |
|---|---|---|
| Early forecast | $\Delta$ is small, so $B \approx 1$ | Trust the ensemble mean |
| Late forecast | $W \to 0$, so $B \to 0$ | Forecast becomes climatology |
| Large ensemble | $m \to \infty$, so $B \to 1$ | The correction stops mattering |
| Small ensemble | Biggest effect, largest at $m = 1$ | Most useful for small ensembles |
| Small spatial scales | $W$ drops fastest, so these are damped most | This is the "optimal filter" remark at the end of Section 4 |

---

## Resulting error (Eq. 3)

**With regression:**

$$
\hat{\boldsymbol\Delta} = \langle(\mathbf u_0 - \mathbf B\bar{\mathbf u})(\mathbf u_0^* - \bar{\mathbf u}^*\mathbf B^*)\rangle = \mathbf U - \mathbf B\mathbf W
$$

**Without regression (Eq. 1), just the raw ensemble mean:**

$$
\bar{\boldsymbol\Delta} = (1 + m^{-1})\,\boldsymbol\Delta
$$

In the scalar case:

$$
\hat\Delta = U - \frac{W^2}{W + \Delta/m}
\qquad\text{vs.}\qquad
\bar\Delta = \left(1 + \tfrac{1}{m}\right)\Delta
$$

On p. 415 he computes both per wavenumber, then integrates over $k$ to get $\bar V(m,t)$ and $\hat V(m,t)$. These are the forecast errors with and without the regression step.

---

## The full procedure

1. Start from the best analysis $\hat{\mathbf u}(0)$ with error covariance $\hat{\boldsymbol\Delta}$.
2. Make $m$ initial states $\mathbf u_i(0) = \hat{\mathbf u}(0) + \mathbf r_i$, where $\mathbf r_i$ are random vectors with covariance $\hat{\boldsymbol\Delta}$.
3. Run every member forward with the model to time $t$.
4. Average the members: $\bar{\mathbf u}(t) = \frac{1}{m}\sum_i \mathbf u_i(t)$.
5. **Regression step:** report $\hat{\mathbf u}(t) = \mathbf B(t)\,\bar{\mathbf u}(t)$, with $\mathbf B = \mathbf W(\mathbf W + m^{-1}\boldsymbol\Delta)^{-1}$.

(Side note: to estimate the forecast spread, use the unbiased sample covariance $\mathbf D = \frac{1}{m-1}\sum_i (\mathbf u_i - \bar{\mathbf u})(\mathbf u_i - \bar{\mathbf u})^*$. Its expected value is $\boldsymbol\Delta$.)

---

## Subtlety: climate average vs. one ensemble's average

Leith uses two different kinds of average, and they're easy to mix up.

| Notation | Averages over | Describes |
|---|---|---|
| $\bar{\mathbf u}$ (overbar) | The $m$ members of **one** ensemble | Today's forecast |
| $\langle\cdot\rangle$ (brackets) | **Many forecast days**, each with its own truth $\mathbf u_0$, analysis, ensemble and $\bar{\mathbf u}$ | The system's track record |

### Why it matters

**$\boldsymbol\Delta(t)$ is a track-record number.** It's the typical error size at lead time $t$, averaged over all forecast days. It depends only on the lead time, not on today's weather. Leith says this directly on p. 413: $\boldsymbol\Delta(t)$ "is a measure of climate average cloud size growth; the aim of the Monte Carlo forecasting scheme is to give more detailed information in the form of an estimate of cloud size growth for each individual forecast ensemble."

**Today's ensemble has its own spread.** The sample covariance

$$
\mathbf D = \frac{1}{m-1}\sum_{i=1}^m (\mathbf u_i - \bar{\mathbf u})(\mathbf u_i^* - \bar{\mathbf u}^*)
$$

measures how spread out today's members are. Some days the flow is predictable and the members stay close together. Other days they fan out quickly. Over many days these average out to the track record: $\langle\mathbf D\rangle = \boldsymbol\Delta$. On any single day, $\mathbf D$ can be much larger or smaller than $\boldsymbol\Delta$.

**$\mathbf B$ is built only from track-record numbers.** $\mathbf B = \mathbf W(\mathbf W + m^{-1}\boldsymbol\Delta)^{-1}$ uses $\mathbf W(t)$ and $\boldsymbol\Delta(t)$, which are climate averages. So for a given lead time, the same $\mathbf B$ is applied every day, no matter how tight or wide today's ensemble is. It's a fixed shrinkage factor for each lead time (and each wavenumber).

### Example

Take a single variable at a 5-day lead with these values:

- Climate variance $U = 1$
- Average error $\Delta = 0.6$, so $W = 0.4$
- Ensemble size $m = 10$

Then

$$
B = \frac{0.4}{0.4 + 0.06} \approx 0.87
$$

Every 5-day forecast gets multiplied by $0.87$:

- On a day when the 10 members are tightly clustered, you'd intuitively trust $\bar u$ more and shrink it less. $B$ still shrinks it by $0.87$.
- On a day when the members are scattered everywhere, you'd want to shrink it a lot. $B$ still uses $0.87$.

### So "optimal" means optimal on average

The regression minimizes mean-square error **averaged over many forecasts**. It is not the best correction for any particular day.

The other statements in the paper work the same way:

- "$\bar{\mathbf u}$ is unbiased" means $\langle\mathbf u_0 - \bar{\mathbf u}\rangle = 0$ over many days. On any one day the error isn't zero.
- "The truth is statistically just another member" also holds only under the climate average.

A natural extension would be a flow-dependent $\mathbf B$ that uses today's $\mathbf D$ instead of $\boldsymbol\Delta$. Leith doesn't do that. On p. 414 he points out that $\mathbf D$ has its own sampling errors when $m$ is small, and leaves the practical side to experiments. Later ensemble post-processing methods do use the day's ensemble spread.

---

## Caveat

$\mathbf B$ depends only on **climate-average statistics** ($\mathbf W(t)$ and $\boldsymbol\Delta(t)$), not on the particular ensemble. Leith assumes these are already known from predictability studies. In practice you would estimate them, or estimate $\mathbf B$ directly, by regressing observations on many past ensemble-mean forecasts.
