---
title: "REINFORCE for categorical byte transitions"
lang: en
---

Can a model learn to predict the next byte by choosing among fixed
states, transition matrices, and readouts? **Yes: the REINFORCE
gradient can be estimated from one rollout and one reverse pass over
its rewards.** The gradient depends on which candidates were chosen
and on the rewards they could affect. Under teacher forcing we can
also sum out the readout draws exactly, leaving only the state path
to sample.

This is a proposal alongside the [online RRT trainer](../training.md).
It uses one matrix multiplication per input byte, categorical choices
from fixed banks, and a signed exact-match reward.

# Model and reward

Let $b_1,\ldots,b_{T+1}$ be an observed byte window, with $T\ge 1$.
After consuming $b_t$, the model predicts $b_{t+1}$. In particular,
the first prediction is for $b_2$, and the last is for $b_{T+1}$.
The target is never used in the state update that precedes its own
prediction. Use a column state in $(\mathbb Z/256\mathbb Z)^N$ and
three types of draws:

- **Initial state:** draw $I\sim p^{\mathrm{init}}=\operatorname{softmax}(\alpha)$
  once, and set $X_0=x^{(I)}$.
- **Transition:** for each byte $b$ there is a matrix bank
  $(M_{b,a})_a$ with probabilities $p_b=\operatorname{softmax}(\beta_b)$.
  Draw $A_t\sim p_{b_t}$ and set $X_t=M_{b_t,A_t}X_{t-1}$.
- **Readout:** draw $C_t\sim q=\operatorname{softmax}(\eta)$ and output
  $Y_t=V_{C_t}X_t$, where $V_c$ is a one-row matrix and the result is
  a byte. A larger readout matrix followed by a fixed byte decoder works
  the same way in the derivation.

All banks are nonempty. Each candidate has a real logit, and a
softmax converts the logits of that bank into probabilities
$p_j=e^{\theta_j}/\sum_k e^{\theta_k}$. The logits are the only
trainable parameters and stay fixed during a rollout. Each occurrence
uses a fresh draw from its bank, even when the same byte occurs twice.
Under **teacher forcing**, the next input is the observed $b_{t+1}$.
Neither the predicted byte nor its reward changes the next state update.

Give the predicted byte $+1$ if it matches the target and $-1$
otherwise. Let $\tau$ denote all the draws made in one rollout:

$$
r_t=2\mathbf 1_{\{Y_t=b_{t+1}\}}-1,\qquad
R(\tau)=\sum_{t=1}^T r_t,\qquad
J=\mathbb E[R(\tau)].
$$

The expectation is over the model's draws on a fixed window. To train
over a corpus, also average over windows sampled independently of the
logits. Maximizing $J$ is equivalent to maximizing the expected
number of correct bytes, since $J=2\sum_t\Pr(Y_t=b_{t+1})-T$. If the
optimizer minimizes a loss, use $-J$. The objective rewards accuracy:
two incorrect bytes earn the same score, regardless of how many bits
they share with the target. It does not train the model to match the
full distribution of possible next bytes.

![After consuming the observed byte, the model samples a readout and scores the next-byte prediction. The initial draw receives every reward, the transition at time t receives the suffix from t, and the readout receives only the current reward.](figures/categorical-byte-credit.svg)

# The categorical REINFORCE gradient

## From a single draw to a trajectory

For one categorical bank, write $\log p_a=\theta_a-\log\sum_k e^{\theta_k}$.
The score of draw $a$ is the derivative of this log probability:

$$
\frac{\partial\log p_a}{\partial\theta_j}
 =\mathbf 1_{\{j=a\}}-p_j,\qquad
\nabla_\theta\log p_a=e_a-p.
$$

Here $e_a$ is the one-hot vector for index $a$. The average of $e_a$
over the draw is $p$, so the score has mean zero conditional on the
history before the draw. Each score contributes only to the logits of
the bank used. The probability of a draw history
$\tau=(i,a_{1:T},c_{1:T})$ on the observed window is

$$
P(\tau)=p^{\mathrm{init}}_i\prod_{t=1}^T p_{b_t,a_t}\,q_{c_t}.
$$

With the draws fixed, the rewards do not depend on the logits.
Differentiating the finite sum over trajectories gives the
[likelihood-ratio identity](../report.md#differentiating-an-expected-reward):

$$
\nabla J
=\sum_\tau R(\tau)\nabla P(\tau)
=\mathbb E[R(\tau)\nabla\log P(\tau)].
$$

The logarithm turns the trajectory probability into a sum of log
probabilities. Thus we could multiply every score by the total
reward and average across trajectories. The derivative acts on the
probabilities of the draws, so we do not need derivatives of the
exact-match test or the modular matrix arithmetic.

## Give each draw the rewards it can affect

Define the suffix return $G_t=\sum_{s=t}^T r_s$. For a draw with score
$S$ and history $\mathcal H$ just before it, any earlier reward $r_s$
is fixed by $\mathcal H$. Its gradient term vanishes on average:

$$
\mathbb E[r_s S]
=\mathbb E[r_s\,\mathbb E[S\mid\mathcal H]]=0.
$$

This leaves all rewards for the initial draw, and rewards from $t$
onward for a transition draw. For a readout draw in teacher forcing
we can remove later rewards as well: condition on the initial and
transition choices and all the other readout draws. Then all rewards
except $r_t$ are fixed, and $C_t$ still has distribution $q$. This
last step relies on fresh draws and on there being no prediction
or reward feedback into the state.

The following three vectors are unbiased estimates of the gradient
in their respective logit banks:

$$
\begin{aligned}
\widehat g_{\alpha} &= G_1(e_I-p^{\mathrm{init}}),\\
\widehat g_{\beta_b} &= \sum_{t:\,b_t=b}G_t(e_{A_t}-p_b),\\
\widehat g_{\eta} &= \sum_{t=1}^T r_t(e_{C_t}-q).
\end{aligned}
$$

Average these estimates across sampled rollouts. If every return is
divided by $T$, the same formulas estimate the gradient of mean reward
per predicted byte on a fixed-length window.

## Baselines

A baseline $B(\mathcal H)$ can be subtracted from a draw's return
without bias by the same mean-zero identity. For a transition, the
baseline can use $X_{t-1}$ and the incoming byte $b_t$. For a
readout, it can use $X_t$, which is already available before the
readout is sampled. A running estimate fitted on previous rollouts is
another option. Using a teacher-forced readout's own realized reward
as its baseline would cancel its update entirely. If the gradient is
computed by differentiating a weighted sum of log probabilities, hold
both the return and the baseline fixed in that sum.

## One reverse pass, even with shared logits

Record the sampled indices and rewards. Compute the returns in one
reverse pass with $G_{T+1}=0$ and $G_t=r_t+G_{t+1}$. Repeated visits
to a bank share the same probability vector. For each transition
bank $b$, accumulate a weighted count $W_{b,j}$ by adding $G_t$ to
coordinate $A_t$ on each visit. Then

$$
\widehat g_{\beta_b,j}=W_{b,j}-p_{b,j}\sum_k W_{b,k}.
$$

For the readout bank, use weights $r_t$ instead; for the initial
bank there is only one draw. Each draw adds to one count coordinate,
and the dense subtraction is done once per bank. With $K$ total
logits, this is $O(T+K)$ bookkeeping time and $O(T+K)$ storage for
the trajectory records, probabilities, and counts. The rollout itself
still needs its categorical samples, $T$ state updates and $T$
readouts. The estimator avoids enumerating possible trajectories, but
long, noisy returns can still require many samples.

Sharing logits is different from drawing one matrix for each byte
and reusing it throughout a rollout. With reuse there is one score
per original draw, even if it is applied many times. The trajectory
probability must count the draw once and the reward credit must cover
its effects across all uses. For example, if a matrix is drawn before
the rollout for a particular byte $b$, rewards before the first
occurrence of $b$ are unaffected by that draw, but every reward from
its first use onward can depend on it. This is a different objective
from drawing afresh at each occurrence.

# Worked example: two visits to one byte bank

Take the observed window $(2,2,4)$ and a one-coordinate state.
The initial bank contains $1$ and $2$ with equal probabilities.
The bank for byte $2$ has scalar multipliers $1$ and $2$, also
with equal probabilities. Readouts multiply by $1$ and $2$ with
probabilities $(3/4,1/4)$. Index each bank in the order just given.

![The two visits share the byte-2 matrix bank. The shown rollout starts at 1, applies multipliers 2 and 1, reads with multipliers 1 and 2, and matches both targets. Its transition returns are 2 and 1.](figures/categorical-byte-worked-rollout.svg)

In the illustrated rollout the draws are $I=1$, $(A_1,A_2)=(2,1)$,
and $(C_1,C_2)=(1,2)$. Both rewards are $+1$, so $G_1=2$ and $G_2=1$.
The first transition adds $2$ to the count of its chosen candidate
and the second adds $1$ to the other, giving $W_2=(1,2)$.
For the readout, each candidate gets $+1$ once. The gradient samples
are therefore

$$
\begin{aligned}
\widehat g_\alpha &= 2\big[(1,0)-(1/2,1/2)\big]=(1,-1),\\
\widehat g_{\beta_2} &= (1,2)-3(1/2,1/2)=(-1/2,1/2),\\
\widehat g_\eta &= (1,1)-2(3/4,1/4)=(-1/2,1/2).
\end{aligned}
$$

All other transition banks get zero. This sample is only one of
$2\cdot 2^2\cdot 2^2=32$ draw histories, and has probability $3/128$.
Its gradient need not agree with the exact gradient even in sign.

## Check against the exact objective

Let $s=p^{\mathrm{init}}_2$, $m=p_{2,2}$, and $h=q_2$, the
probabilities of choosing the value $2$ in each bank.
Write $L_p(z)=1-p+pz$. Every factor of $2$ contributes one power of
$z$, so the probability of getting $2^k$ is the coefficient of
$z^k$ in the product of the corresponding $L_p$. There is no wraparound
in this example. Each step uses one readout factor, while the
transition factors accumulate:

$$
\begin{aligned}
H_1 &= [z^1]\,L_s(z)L_m(z)L_h(z)=7/16,\\
H_2 &= [z^2]\,L_s(z)L_m(z)^2L_h(z)=3/8,\\
J &= 2(H_1+H_2)-2=-3/8.
\end{aligned}
$$

Here $H_t$ is the probability of hitting the target at step $t$;
the numerical values use $(s,m,h)=(1/2,1/2,1/4)$. Differentiate the
coefficient expressions with respect to these probabilities, then
use $\partial p_2/\partial\theta_2=p_2(1-p_2)$ for a two-choice bank:

$$
\nabla_\alpha J=(0,0),\qquad
\nabla_{\beta_2}J=(-1/16,1/16),\qquad
\nabla_\eta J=(3/32,-3/32).
$$

These are also the probability-weighted averages of the REINFORCE
samples over all 32 histories. For instance, the sample above
favors the second readout, while the exact gradient favors the first.

# Average out a small readout bank

Given a sampled state $x$ at time $t$, let $\mathcal C_t(x)$ be the
set of readouts that emit the target $b_{t+1}$. The mean reward is
twice the softmax mass of this set minus one:

$$
\bar r_t(x)=\sum_c q_c r_t(c,x)
           =2\sum_{c\in\mathcal C_t(x)}q_c-1,\qquad
r_t(c,x)=2\mathbf 1_{\{V_cx=b_{t+1}\}}-1.
$$

In teacher forcing, one can sample just the initial state and
transitions. Evaluate every readout at $X_t$ and use $\bar r_t(X_t)$
instead of $r_t$ in the suffix returns for those draws. The readout
gradient contribution is also available exactly conditional on $X_t$.
Summing the single-draw scores against $q$ gives

$$
\frac{\partial\bar r_t(x)}{\partial\eta_c}
  =\sum_d q_d r_t(d,x)(\mathbf 1_{\{d=c\}}-q_c)
  =q_c\bigl(r_t(c,x)-\bar r_t(x)\bigr).
$$

For example, if $q=(1/4,1/2,1/4)$ and only the middle readout
matches, the conditional mean reward is zero and its logit gradient
is $(-1/4,1/2,-1/4)$. If all readouts miss, the reward is $-1$
for each of them and this state's readout gradient is exactly zero.
Changing the readout logits alone cannot produce an output absent
from the bank at that state.

This estimator is the conditional expectation of the original
gradient sample given the initial and transition draws. By the law of
total variance, this removes the variance due to the readout draws
without changing the mean. It still varies with the sampled state
path, and it costs one test per candidate per step. See the
[conditional readout note](conditional-readout.md) for a related
calculation with Bernoulli coefficients.

## Why a mean matrix is insufficient

Exact matching asks for probability mass at the target. For example,
let $x=1$ and choose between scalar readouts $1$ and $3$ with equal
probabilities. The mean output is $2$, but the probability of emitting
$2$ is zero. Scoring the mean output against target $2$ would give
$+1$ when the true mean reward is $-1$. The same issue applies to
averaging hidden states before scoring them. The
[random matrix products note](random-matrix-products-on-groups.md)
distinguishes means of products from calculations on the full
distribution.

# Exact evaluation over states

If the reachable state set is small, a backward recursion gives the
exact objective. Let $F_t(x)$ be the expected remaining reward just
before consuming $b_t$ with state $x$. With $F_{T+1}(x)=0$,

$$
F_t(x)=\sum_a p_{b_t,a}
 \bigl[\bar r_t(M_{b_t,a}x)+F_{t+1}(M_{b_t,a}x)\bigr],
\qquad
J=\sum_i p^{\mathrm{init}}_i F_1(x^{(i)}).
$$

This recursion merges paths that reach the same state at the same
time, because their future distribution is then identical.
Equivalently, propagate the state distribution forward. Let $d_0$
be the probability mass from the initial bank, adding together
probabilities when candidates are equal. For each byte $b$, a
row-stochastic matrix tracks the mass sent from each state $x$ to $y$:

$$
K_b(x,y)=\sum_{a:\,M_{b,a}x=y}p_{b,a},\qquad
d_t=d_{t-1}K_{b_t},\qquad
J=\sum_{t=1}^T\sum_x d_t(x)\bar r_t(x).
$$

Here a product of means *does* work in a larger space: $K_b$ averages
the candidate matrices' deterministic **state transitions**, so the
product propagates a probability distribution rather than a mean
state. Either the forward calculation or the backward recursion can
be differentiated for the exact gradient. For example, define
$Q_t(x,a)=\bar r_t(M_{b_t,a}x)+F_{t+1}(M_{b_t,a}x)$. Averaging the
transition score conditional on the incoming state gives

$$
\frac{\partial J}{\partial\beta_{b,j}}
 =p_{b,j}\sum_{t:\,b_t=b}\sum_x
 d_{t-1}(x)\bigl[Q_t(x,j)-F_t(x)\bigr].
$$

This sums contributions from every fresh visit to byte $b$,
including when $b$ repeats. If a bank's random choice is instead
reused, the current state alone need not determine what comes next;
condition on the reused choices or include them in the state.
Only reachable states need to be visited, but there can be as many
as $256^N$. This is why exact evaluation can be much more expensive
than a sampled rollout.

# Generating without observed inputs

To generate bytes, start with a seed byte $B_1$ and feed each
prediction back: $B_{t+1}=Y_t$. The current byte $B_t$ selects
the transition bank. Generation itself needs no targets or rewards.

If training also uses these self-fed rollouts, for instance by
scoring their outputs against a fixed reference at each position,
the objective changes. The readout at $t$ now determines the next
input and can affect later rewards. The trajectory probability has
the same form as before with $b_t$ replaced by $B_t(\tau)$: a fixed
draw history determines which banks were visited. Weight each
readout score by $G_t$ instead of $r_t$, and accumulate transition
scores in the banks actually visited. Past rewards still have
zero expected product with the current score.

## Example: two wrong bytes with different futures

Start at $X_0=1$ with seed byte $2$. Let the bank for byte $2$
multiply the state by $1$ and the bank for byte $1$ multiply it
by $4$. The two readouts multiply by $1$ or $2$, with probabilities
$q_1$ and $q_2=1-q_1$. Score the first two predictions against
targets $(3,4)$.

![Both first predictions miss target 3. Feeding back 1 selects a matrix that moves the state to 4, from which the first readout can match the second target. Feeding back 2 leaves the state at 1, where neither readout can match it.](figures/categorical-byte-feedback.svg)

The first reward is always $-1$. A hit at the second step occurs
exactly when both readout draws choose multiplier $1$, so
$J=-2+2q_1^2$. At equal logits, the exact readout gradient is
$(1/2,-1/2)$. The two draws each supply half this gradient. Using
the immediate reward alone for the first draw would give it zero
expected credit, missing its effect on the second prediction.

To average readouts exactly in self-fed training, each candidate
must be weighted by both its immediate reward *and* the value of
continuing with the byte it emits. If that continuation value is
computed by dynamic programming, the state before a transition
must include the incoming byte as well as the hidden vector.
