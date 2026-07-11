# Actionable TabGLANCE Experiment Explanation

## 1. Experimental configuration

The experiment was run on the Adult dataset with the following main configuration:

- Number of affected instances: `13,503`
- Initial clusters: `100`
- Final clusters: `4`
- Local counterfactuals per search: `10`
- `max_iter = 250`
- `latent_weight = 0.5`
- `seed = 42`
- Runtime: approximately `7 minutes`

Three global-action selection strategies were compared:

1. `max-eff`: prioritizes the action with the highest effectiveness.
2. `actionable-cost-aware`: balances effectiveness, cost, and actionability violations.
3. `actionable-filter-cost-threshold`: prioritizes valid candidates and then considers effectiveness and cost.

## 2. Main results

| Method | Global effectiveness | Mean recourse cost | Actionability violation rate | Average violations per action |
|---|---:|---:|---:|---:|
| TabGLANCE `max-eff` | 96.61% | 12.10 | 100% | 2.25 |
| Actionable `cost-aware` | 94.12% | 12.31 | 100% | 2.00 |
| Actionable `filter` | 96.10% | 12.92 | 100% | 2.00 |

### Plain-language interpretation

The program completed successfully and selected four global actions for the four final clusters. These actions changed the model prediction for approximately 94–97% of the affected instances, so their prediction-changing effectiveness was high.

The two Actionable strategies reduced the average number of violations from `2.25` to `2.00` per action. They also avoided selecting `marital.status`, which appeared in the actions selected by the `max-eff` strategy.

However, all three methods still have an actionability violation rate of `100%`. This means that every selected global action changes at least one feature that is not allowed to change. The current result should therefore be described as **actionability-aware selection** or **less-violating selection**, rather than fully actionable recourse.

## 3. Why is the result not fully actionable?

### Plain-language explanation

Imagine that TabCF creates a menu of possible actions. Actionable TabGLANCE is then asked to select an item that contains no forbidden ingredients.

The problem is that every item on the menu contains at least two forbidden ingredients. The selector can therefore choose only the “least invalid” option; it cannot select a fully valid one.

For example, TabCF may propose:

```text
age +20
hours.per.week +15
native.country -> Other
education -> Bachelors
```

This action may change the predicted income from `<=50K` to `>50K`. However, a person cannot immediately increase their age by 20 years or change their country of origin. The action is therefore still invalid.

### Evidence from the candidate pools

| Cluster | Total candidates | Valid candidates | Minimum violations |
|---|---:|---:|---:|
| 30 | 230 | 0 | 2 |
| 46 | 270 | 0 | 2 |
| 64 | 200 | 0 | 2 |
| 90 | 300 | 0 | 2 |

`valid_candidate_count = 0` does not mean that TabCF failed to generate candidates. It generated between 200 and 300 candidates for each cluster, but none satisfied:

```text
violation_count = 0
```

The two hard features found among the violations in every cluster were:

- `age`
- `native.country`

Some candidates also changed:

- `marital.status`
- `relationship`
- `sex`

### Technical explanation

The current pipeline is:

```text
TabCF generates candidates without actionability constraints
                             |
                             v
Candidate pools contain actions that change age/native.country
                             |
                             v
The actionability module evaluates and selects candidates
                             |
                             v
No candidate has violation_count = 0
                             |
                             v
Selection falls back to the least-violating candidate
```

Actionability is currently applied mainly during **selection**, after TabCF has generated the candidate pool. TabCF/VAE optimizes prediction changes and reconstructs all features, but it is not yet required to freeze immutable or non-actionable features.

Consequently, changing the selection strategy cannot produce fully valid actions when the input candidate pool contains no fully valid candidate.

Increasing `max_iter`, generating more candidates, or changing `latent_weight` does not directly solve this structural problem. Those settings may expand the search, but they do not prevent TabCF from modifying forbidden features.

## 4. Meaning of the current result

The result is not a failed experiment. It demonstrates an important research finding:

> Adding actionability only to global-action selection is insufficient when the candidate generator does not produce valid candidates.

The Actionable selection strategies reduced the violation severity:

```text
2.25 -> 2.00 violations/action
```

However, they did not achieve the final objective:

```text
Valid candidates: 0
Actionability violation rate: 100%
```

At this stage, the method should be described as **actionability-aware TabGLANCE selection**, not as a system that already provides fully actionable recourse.

## 5. Recommended next improvements

### 5.1. Plain-language version

#### Step 1 — Repair the existing candidates

For each candidate generated by TabCF, remove changes to forbidden features.

Example:

```text
Original candidate:
age +20
hours.per.week +15
native.country -> Other
education -> Bachelors

Repaired candidate:
age: unchanged
hours.per.week +15
native.country: unchanged
education -> Bachelors
```

Then evaluate the repaired action with the black-box model:

- Keep it if the prediction still changes to the desired class.
- Discard it if the prediction no longer changes.

This should be the first improvement because it reuses the current candidate pools and does not require retraining the VAE.

#### Step 2 — If repair is insufficient

Modify TabCF so that it is allowed to change only actionable features such as:

- `education`
- `occupation`
- `workclass`
- `hours.per.week`

It should not be allowed to change:

- `age`
- `sex`
- `race`
- `native.country`
- `marital.status`
- `relationship`

#### Step 3 — Run a comparative experiment

At least three versions should be compared:

1. Original TabGLANCE.
2. Current Actionable selection.
3. Actionable generation/repair combined with Actionable selection.

Recommended evaluation metrics include:

- Global effectiveness.
- Mean recourse cost.
- Actionability violation rate.
- Valid-candidate rate.
- Valid recourse coverage: the proportion of people receiving an action that is both valid and effective.
- Average violations per action.
- Number of clusters containing at least one valid candidate.

### 5.2. Technical version

#### Approach A — Candidate repair

For every candidate action:

1. Identify hard-invalid features.
2. Set numerical deltas for hard features to `0`.
3. Set categorical actions for hard features to no-op.
4. Apply the repaired action to the cluster instances.
5. Re-run the black-box prediction.
6. Recompute effectiveness, cost, and violation count.
7. Keep only candidates with `violation_count == 0` and sufficient effectiveness.

Pseudo-code:

```python
repaired_action = action.copy()

for feature in hard_invalid_features:
    repaired_action[feature] = no_change

effectiveness = evaluate(repaired_action, cluster, model)

if violation_count(repaired_action) == 0 and effectiveness >= threshold:
    valid_pool.append(repaired_action)
```

#### Approach B — Constrained TabCF generation

If repair substantially reduces effectiveness, actionability constraints should be introduced into the candidate generator:

- Create a mask for immutable and non-actionable features.
- Project hard features back to their original values after decoding.
- Optimize only actionable or semi-actionable features.
- Add a penalty for actionability violations.
- Validate the prediction after projection.

Example:

```python
decoded_cf = decoder(z)
decoded_cf[immutable_features] = original[immutable_features]

loss = prediction_loss + proximity_loss + actionability_penalty
```

#### Approach C — Define actionability protocols

Two separate protocols should be reported:

- **Strict protocol:** fully freeze `age`, `sex`, `race`, `native.country`, `marital.status`, and `relationship`.
- **Relaxed protocol:** allow selected semi-actionable features to change under directional and range constraints.

Example feature-level constraints:

- `age`: unchanged for immediate recourse; non-decreasing for long-term recourse.
- `education`: may only increase along a valid education ordering.
- `hours.per.week`: must remain within a realistic range.
- `capital.gain` and `capital.loss`: changes should be bounded.
- `sex`, `race`, and `native.country`: always unchanged.

Constraints should not be relaxed solely to improve reported numbers. Each protocol must be explicitly defined and reported as a separate experiment.

## 6. Recommended implementation order

```text
1. Repair the current candidates
2. Re-evaluate effectiveness and cost
3. Measure the valid-candidate rate after repair
4. If the valid pool remains too small, implement constrained TabCF
5. Compare baseline, selection-only, and constrained/repair variants
6. Only then tune max_iter, alpha, beta, gamma, and tau
```

There is no need to increase `max_iter` to `5000` yet. The main issue is that the candidate generator does not enforce actionability constraints, rather than an insufficient search duration.

