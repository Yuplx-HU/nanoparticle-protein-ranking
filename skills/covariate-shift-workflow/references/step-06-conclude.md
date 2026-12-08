---
required_skills: [bioai-skill-runtime, covariate-shift]
---

# Step 6 — Conclude & decide [HUMAN]

Turns the four reports and three figures into a go/no-go decision on sample
collection, and which features the model may use cross-group.

## Task

Present the severity, drivers, learning curve, and sample-size verdict, then
obtain the human's decision on data-collection strategy and the cross-group
feature allow-list.

## Input

Reports from Steps 1, 2, 4, 5 and the figures from Steps 2, 3, 4.

## Output

A written decision (collect more of the same / collect decoupling data / switch
target). No files written.

## Questions the agent MUST ask

1. "The domain discriminator separates groups at <group_accuracy> (baseline
   <majority_baseline>) with shift_ratio <shift_ratio>, and the learning-curve
   log-slope is <log_n_slope> — do you accept this is structural covariate
   shift rather than a sample-size problem?"
2. "The sample-size estimate says <verdict>. Do you want to (a) stop collecting
   more of the same distribution, (b) collect within-group feature-variation
   data to decouple the top drivers <top features> from the group, or (c)
   switch to a group-robust target?"
3. "Which features — only the clean ones (<clean features>) — may the model use
   cross-group?"