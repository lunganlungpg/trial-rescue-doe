# Methods

## Information that is left

Plot $i$ carries treatment $t(i)$ in block $b(i)$ and has the weight $w_i$: 1 for an intact plot, 0 for a lost one, and a value in between if only part of it can be measured. Let $n_b$ be the vector of the weights per treatment in block $b$. After eliminating the blocks, the treatments have the information matrix

$$C = \sum_b \left( \operatorname{diag}(n_b) - \frac{n_b n_b^\top}{\mathbf 1^\top n_b + 1/\rho} \right),$$

in units of the plot variance. $\rho$ is the variance between blocks divided by the variance within blocks. The default $\rho = \infty$ uses only comparisons within blocks. A finite $\rho$ also uses the block means.

**Rank loss.** Two treatments are linked if they share a block in which both have living plots. The connected groups of this graph are the sets of treatments that can still be compared. With $g$ groups the rank of $C$ is $v - g$ instead of $v - 1$. A treatment without any plot is a group of its own.

**Precision.** Within a group, $\operatorname{var}(\hat\tau_i - \hat\tau_j) = G_{ii} + G_{jj} - 2G_{ij}$ with $G = C^+$. Efficiency is the average variance of the intact trial divided by the average variance now. It is reported as 0 if any comparison is lost.

## Are the losses informative?

The numbers of losses per treatment are compared with their distribution when the treatments are permuted within blocks, as in the original randomisation. The statistic is $\sum_t d_t^2/n_t$ for $d_t$ losses in $n_t$ plots. The p value is valid for any pattern in space, because the plots stay where they are. If whole blocks are lost, the statistic hardly varies and the test says nothing, which is correct.

## Repairs

All searches minimise the average variance $\frac{2}{v(v-1)}\left(v\operatorname{tr}G - \mathbf 1^\top G\mathbf 1\right)$ with $G = (C + \varepsilon I)^{-1}$ and $\varepsilon = 10^{-5}$. The small ridge replaces infinite variances by very large ones, so the search first reconnects the trial and then improves its precision. Final numbers are computed without it.

**Sowing again.** Every lost plot that can still be reached may receive any treatment. Plots are added one by one, each time the best pair of block and treatment. Then every choice is taken back and made again as long as this helps.

**Bridging trial.** Its blocks add their own terms to $C$. Starts are greedy and random, followed by exchanges.

**The least that is needed.** A block with $k$ plots contains at most $k$ groups and lowers their number by at most $k-1$. So $g$ groups need at least

$$b = \left\lceil \frac{g-1}{k-1} \right\rceil \text{ blocks and } g - 1 + b \text{ plots.}$$

`smallest_bridge` reaches this bound in the test, and goes on until the wanted precision is restored.

**More samples.** If a plot is measured by $m$ samples, and $\lambda$ is the variance between samples divided by the variance between plots, its weight is proportional to $1/(1+\lambda/m)$. One more sample in plot $i$ lowers the average variance by about

$$\frac{2}{v(v-1)} \left( v\Vert G d_i\Vert^2 - (\mathbf 1^\top G d_i)^2 \right) \Delta w_i, \qquad d_i = e_{t(i)} - \bar n_{b(i)},$$

where $\bar n_b$ holds the shares of the treatments in the block. Samples go one by one to the plot with the largest value, and single samples are moved while this helps.

## The study

Trials are laid out at random: 8 varieties in 4 complete blocks, and 24 varieties in 3 replicates with blocks of 4, where pairs that would meet twice are avoided by exchanges. Between 15 and 30 % of the plots are lost in four ways: scattered; a patch, the plots nearest to a random point; a strip along the columns through all replicates; or related to the variety, where each variety has a random weakness. "Sown again as planned" puts the original varieties back on four lost plots chosen at random. All numbers are in `results/study.csv`.

## Checks

- $C$ against its definition as a Schur complement, for random weights and for random blocks by generalised least squares.
- Complete blocks: the textbook variance $2/r$, and Yates' formula $2/r + v/(r(r-1)(v-1))$ after one lost plot.
- The variance of a difference in 40 000 simulated damaged trials.
- Two plots sown again: at most 3 % from the best of all pairs of plots and varieties. One bridging block: exactly the best of all blocks.
- The loss test keeps its level when the losses are random.
