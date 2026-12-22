# Enantiomer pairs with conformer ensembles (MC3)

3797 pairs of mirror images over 51 targets, each target fitted on its own. A member of a pair is its stored conformation and up to 10 more (mean 11.0 conformations per member; 0 members have the stored one only). The second member is the reflection of every conformation of the first, so its handedness channels are the exact negatives (largest relative sum of the two: 0.0e+00). Only the handedness block of the model changes between the rows; the two-point kernel is that of the stored conformation.

## Share of pairs whose better enantiomer is named, scaffolds held out

| Handedness block | Columns | Pairs that differ by at least one log unit: share named, % | 95 % interval, % | Named of pairs | All pairs: share named, % | Difference to the first row, points (98.3 % interval) |
|---|---|---|---|---|---|---|
| centres, one conformation | 25 | 59.1 | 56.3 to 61.9 | 676.5 of 1144 | 53.8 |  |
| centres, ensemble mean | 25 | 59.0 | 56.1 to 61.8 | 674.5 of 1144 | 54.1 | -0.2 (-0.5 to +0.0) |
| shape, one conformation | 20 | 55.2 | 52.3 to 58.0 | 631 of 1144 | 51.2 |  |
| shape, ensemble mean | 20 | 56.1 | 53.2 to 59.0 | 642 of 1144 | 51.7 | -3.0 (-7.3 to +1.5) |
| centres (one conformation) and shape (ensemble mean) | 45 | 61.5 | 58.7 to 64.3 | 704 of 1144 | 54.9 | +2.4 (-0.9 to +5.6) |
| centres and shape, both of one conformation | 45 | 60.2 | 57.4 to 63.0 | 689 of 1144 | 53.7 |  |
| no handedness channels | 0 | 50.0 | 47.1 to 52.9 | 572 of 1144 | 50.0 |  |

## Share of pairs whose better enantiomer is named, pairs held out

| Handedness block | Columns | Pairs that differ by at least one log unit: share named, % | 95 % interval, % | Named of pairs | All pairs: share named, % | Difference to the first row, points (98.3 % interval) |
|---|---|---|---|---|---|---|
| centres, one conformation | 25 | 60.5 | 57.7 to 63.3 | 692.5 of 1144 | 55.2 |  |
| centres, ensemble mean | 25 | 60.5 | 57.7 to 63.3 | 692.5 of 1144 | 55.4 | +0.0 (-0.3 to +0.3) |
| shape, one conformation | 20 | 55.6 | 52.7 to 58.5 | 636 of 1144 | 51.4 |  |
| shape, ensemble mean | 20 | 59.2 | 56.3 to 62.0 | 677 of 1144 | 54.0 | -1.4 (-5.7 to +3.1) |
| centres (one conformation) and shape (ensemble mean) | 45 | 64.9 | 62.1 to 67.7 | 743 of 1144 | 56.2 | +4.4 (+1.1 to +7.8) |
| centres and shape, both of one conformation | 45 | 63.8 | 61.0 to 66.5 | 730 of 1144 | 55.8 |  |
| no handedness channels | 0 | 50.0 | 47.1 to 52.9 | 572 of 1144 | 50.0 |  |

## Added after the first run: does the gain come from the ensemble?

The first run showed a gain of the side-by-side variant. It could come from the shape channels themselves and not from the ensemble. These comparisons were not part of the reading rule. Difference of the share among the pairs that differ by at least one log unit, in points, with a 95 % interval.

| Comparison | Scaffolds held out | Pairs held out |
|---|---|---|
| Side by side: ensemble shape minus one-conformation shape | +1.3 (-1.8 to +4.5) | +1.1 (-1.9 to +4.3) |
| Shape alone: ensemble minus one conformation | +1.0 (-2.7 to +4.8) | +3.6 (+0.0 to +7.3) |
| Side by side with one-conformation shape minus the control | +1.1 (-1.7 to +3.8) | +3.3 (+0.4 to +6.1) |

## How much the channels of one molecule change with the conformation

Median cosine between the channels of one first member, over all pairs. 1 means that the conformation changes nothing.

| Channels | Two single new conformations | Means of two halves of the ensemble (five conformations each) |
|---|---|---|
| centres | 1.000 | 1.000 |
| shape | 0.080 | 0.393 |

## The reading rule

Conformer ensembles do not add to the naming of the better enantiomer with whole scaffolds held out, and add with whole pairs held out.

## The expectations written before the run

1. the control reproduces the stored result (676.5 of 1144 stored): held
2. the centre channels as an ensemble mean are within one point of the control, and two conformations agree above 0.95: held
3. the shape channels of one conformation are at chance: did not hold
4. the shape channels as an ensemble mean are at chance: did not hold
5. two single conformations agree poorly in the shape channels (below 0.5), and the halves of an ensemble agree better: held
6. centres and shape side by side are not above the control: held
7. without a handedness block exactly 50.0 % in every target: held
8. the verdict is the same with whole pairs held out: did not hold

Run time 45 minutes.
