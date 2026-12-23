# How AR-MPP predicts the next stay

A traveler searches for B, visits C, then checks a route to B. At departure from C, the search is already part of the history. The route query can update the same forecast once it occurs. Neither action guarantees a visit.

![Paper framework showing routine and action intensities, missing fields, training and prediction](../assets/framework.png)

For a candidate destination $j$, the model adds the contributions of active actions that name $j$ to its routine intensity.

$$
\lambda_j(t\mid\mathcal H_t) =
\underbrace{h_R(t-s_r\mid\mathbf{x}_r)\,p_R(j\mid\mathcal H_t)}_{\text{Mobility routines}}
+
\underbrace{\sum_{i\in\mathcal A_t}\alpha_i k_i(t-u_i)\,\mathbf{1}(q_i=j)}_{\text{Digital actions}}
$$

- **Destination.** A search can add B to the candidate set even if the traveler has never visited B.
- **Timing.** The routine clock starts at departure. Each action has its own clock, so the search and route check can carry different weights at the same instant.
- **Missing fields.** If the action type is unknown, the model averages contributions across possible types using their estimated probabilities.

Summing the destination rates gives the total rate of a new stay. Dividing each rate by that total gives the destination probabilities conditional on the start time.

## Reading the two clocks

| Term | Meaning in the example |
|---|---|
| $s_r$ | Departure from C |
| $h_R$ | Baseline rate for a new stay, using time since departure |
| $p_R$ | Routine share assigned to a candidate destination |
| $u_i$ | Time of the search or route query |
| $q_i$ | Destination named by that action |
| $\alpha_i$ | Total potential contribution of the action |
| $k_i$ | Lognormal delay density evaluated at the action’s age |

The banner sketches two action profiles for illustration. The animation uses model scores from the synthetic example. A destination remains eligible through prior visits or through an action naming it. NEW collects destinations outside both sets.

## Time and destination

For a given action history the probability of no new stay by time $t$ is

$$
S_r(t)=\exp\left[-\int_{s_r}^{t}\sum_j\lambda_j(v)\,dv\right].
$$

If a stay begins at that time, destination $j$ has conditional probability

$$
P(Y_r=j\mid T_r=t,\mathcal H_t)=\frac{\lambda_j(t)}{\sum_k\lambda_k(t)}.
$$

A real-time application can evaluate alternative future times. A probability over a whole horizon also needs to account for when the stay might occur and how future actions are handled.

## Learning from waiting intervals

Every interval contributes the negative integrated total rate up to its observed end. When a new stay is observed, its log destination intensity is added. A right-censored interval contributes only the waiting term. Shared coefficients map action features to magnitude and delay parameters.

## Incomplete actions

Two recorded actions contribute separately. For a single record with an unknown type, AR-MPP weights the possible type-specific contributions by their estimated probabilities. The same weights apply to integrated exposure.

[Code walkthrough](experiments.md#model-map) · [Results](results.md) · [Home](../README.md)
