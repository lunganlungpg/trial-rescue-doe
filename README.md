![trial-rescue-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/trial-rescue-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/trial-rescue-doe/actions/workflows/tests.yml)

Flood, birds or a sprayer have destroyed part of a block trial in the middle of the season. This package says which comparisons are lost, how precise the others still are, and what the cheapest repair is: which plots to sow again and with what, or how small an extra bridging trial can be.

**[Damage a trial in the browser](https://lunganlungpg.github.io/trial-rescue-doe/)** · [Maths](docs/methods.md)

![A damaged trial that falls into groups, and what repairs are worth](assets/rescue.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/trial-rescue-doe
cd trial-rescue-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/ (about 7 minutes)
```

```python
import numpy as np
import trialrescue as R

rng = np.random.default_rng(1)
trial = R.read_csv("examples/damaged.csv")  # treatment, block, alive (0, 1 or a share)
print(R.diagnose(trial))  # groups, lost comparisons, weakest pair, error degrees of freedom
print(R.loss_test(trial, rng))  # small: the losses depend on the varieties, beware of bias

fix = R.resow(trial, plots=4)  # which lost plots to sow again, and with what
print(fix.actions, fix.after.efficiency)

blocks, together, names = R.smallest_bridge(trial, size=4, rng=rng, goal=0.7)
print(blocks, names)  # the smallest extra trial that restores 70 % of the planned precision
```

## What came out

**How bad is it, and what do four plots help?** 24 varieties in 3 replicates with blocks of 4, 200 damaged trials for each line. "Connected" means that all comparisons can still be made within blocks. Precision is the median, relative to the intact trial; 0 means that comparisons are lost.

| 25 % lost as | Connected | Precision | 4 plots sown again as planned | 4 plots sown again, best choice | One new block of 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| flooded patch | 99 % | 65 % | 68 % | **73 %** | 72 % |
| scattered plots | 69 % | 44 % | 57 % | **63 %** | 58 % |
| strip across all replicates | 54 % | 49 % | 58 % | **70 %** | 65 % |
| weak varieties die first | 2 % | 0 % | 0 % | **58 %** | 51 % |

- **The shape of the damage matters more than its size.** A flooded patch takes whole blocks and leaves the others intact. The same number of plots in a strip through all replicates cuts the trial into pieces half of the time.
- **Four well-chosen plots reconnect almost any trial.** After a loss of 25 % they made all comparisons possible in at least 99 % of the cases. Putting the original varieties back on four random plots managed this in 30 to 100 %.
- **In complete blocks there is little to optimise.** For 8 varieties in 4 complete blocks the best choice was at most 3 points better than sowing as planned, except when weak varieties die first.
- **Ask why the plots died.** If weak varieties die first, the survivors are a biased sample and no design repairs that. The permutation test noticed this in 86 % of the trials with 24 varieties and in 55 % of those with 8 (25 % lost), with false alarms in at most 4 % of the trials with random losses.

**More samples from the surviving plots help less than one hopes.** 24 varieties, 25 % scattered losses, and all 72 planned samples taken from the 54 survivors:

| Variance between samples ÷ variance between plots | All samples on the survivors | Best distribution instead of an equal one |
| ---: | ---: | ---: |
| 0.5 | +9.1 % precision | +0.3 % |
| 2 | +20.0 % | +1.3 % |
| 8 | +28.6 % | +2.7 % |

The samples are worth taking, but it hardly matters which plots get the extra ones. Samples also cannot restore a lost comparison.

```mermaid
flowchart TD
  A[Damaged trial] --> B{Losses related to varieties?}
  B -->|yes| W[Survivors are biased: report it]
  B --> C{All varieties connected?}
  C -->|no| D[Repair is needed]
  C -->|yes, but weak| D
  D --> E[Early enough: sow lost plots again]
  D --> F[Too late: small bridging trial]
  D --> G[Many samples per plot: move them to the survivors]
```

## Limits

- Plots that are sown again later are treated like the others. If they lag behind, give them their own block in the analysis, which costs some precision.
- The bridging trial is assumed to rank the varieties like the original one. Another season adds an interaction that this package does not know.
- The default uses comparisons within blocks only. `ratio` adds the information between blocks if you know the variance ratio. Then "lost" comparisons are possible again, but imprecise.
- Rows and columns, spatial trends and factorial treatments are not covered.
- The searches are exchange algorithms. In the tests they are within 3 % of the best of all choices, and on average within 0.5 %.

## References

- Eccleston, J. A. and Hedayat, A. (1974). On the theory of connected designs: characterization and optimality. *Annals of Statistics* 2, 1238–1255.
- John, J. A. and Williams, E. R. (1995). *Cyclic and Computer Generated Designs*. Chapman & Hall.
- Yates, F. (1933). The analysis of replicated experiments when the field results are incomplete. *Empire Journal of Experimental Agriculture* 1, 129–142.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
