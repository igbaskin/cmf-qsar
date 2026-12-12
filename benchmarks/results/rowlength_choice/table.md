# Keep the row length or divide it out: the ridge grid to 100, and the choice made by cross-validation (tutorial 36)

Every case is one series, description, target and design of `run_rowlength.py`, on its samples and folds, with the ridge grid widened from 1e-6-1 to 1e-8-100. q2 is the cross-validated coefficient of determination. The differences have a 95 % bootstrap interval; "inside" means the interval includes zero.

## q2 of the three arms

| Series | Description | Target | Design | Divided out | Kept | Chosen inside the training part | Share of folds that chose kept | Divided out, grid to 1 | Kept, grid to 1 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| lithium | site profile (M5) | site energy | - | -1.994 | -5.304 | -1.994 | 0 % | +0.484 | -0.863 |
| sac | site profile (M5) | dE_H | random | +0.441 | +0.445 | +0.425 | 10 % | +0.441 | +0.445 |
| sac | site profile (M5) | dE_O | random | +0.810 | +0.824 | +0.825 | 20 % | +0.818 | +0.824 |
| sac | site profile (M5) | dE_OH | random | +0.897 | +0.890 | +0.897 | 0 % | +0.906 | +0.896 |
| sac | site profile (M5) | dE_OOH | random | +0.715 | +0.695 | +0.706 | 20 % | +0.715 | +0.695 |
| sac | site profile (M5) | dE_H | metal-out | +0.250 | +0.290 | +0.250 | 0 % | +0.250 | +0.286 |
| sac | site profile (M5) | dE_O | metal-out | +0.543 | +0.436 | +0.543 | 0 % | +0.543 | +0.436 |
| sac | site profile (M5) | dE_OH | metal-out | +0.845 | +0.761 | +0.843 | 4 % | +0.850 | +0.766 |
| sac | site profile (M5) | dE_OOH | metal-out | +0.615 | +0.552 | +0.615 | 46 % | +0.615 | +0.552 |
| sac | site profile (M5) | dE_H | motif-out | +0.345 | +0.217 | +0.183 | 80 % | +0.345 | +0.217 |
| sac | site profile (M5) | dE_O | motif-out | +0.833 | +0.811 | +0.829 | 20 % | +0.833 | +0.811 |
| sac | site profile (M5) | dE_OH | motif-out | +0.819 | +0.758 | +0.819 | 0 % | +0.832 | +0.807 |
| sac | site profile (M5) | dE_OOH | motif-out | +0.647 | +0.570 | +0.601 | 40 % | +0.647 | +0.570 |
| hops | counts about the midpoint | barrier | - | +0.541 | +0.557 | +0.531 | 80 % | +0.541 | +0.557 |
| hops | the two end sites (M5) | barrier | - | +0.107 | +0.099 | +0.104 | 60 % | +0.114 | +0.106 |
| hops | the hop environment (BT7) | barrier | - | +0.572 | +0.716 | +0.716 | 100 % | +0.572 | +0.716 |
| molecules | whole-molecule autocorrelation | log K | - | +0.477 | +0.435 | +0.477 | 0 % | +0.477 | +0.435 |

## The differences

| Series | Description | Target | Design | Length against the target (Pearson) | Kept minus divided | Chosen minus divided | Chosen minus kept |
|---|---|---|---|---|---|---|---|
| lithium | site profile (M5) | site energy | - | -0.25 to +0.48 | -3.310 [+nan, +nan] | +0.000 [+nan, +nan] | +3.310 [+nan, +nan] |
| sac | site profile (M5) | dE_H | random | +0.12 to +0.14 | +0.004 [-0.056, +0.072] | -0.016 [-0.037, -0.002] | -0.021 [-0.088, +0.037] |
| sac | site profile (M5) | dE_O | random | -0.32 to -0.28 | +0.014 [-0.015, +0.044] | +0.015 [-0.001, +0.035] | +0.001 [-0.023, +0.025] |
| sac | site profile (M5) | dE_OH | random | -0.52 to -0.47 | -0.007 [-0.030, +0.014] | +0.000 [+0.000, +0.000] | +0.007 [-0.014, +0.030] |
| sac | site profile (M5) | dE_OOH | random | -0.54 to -0.50 | -0.021 [-0.058, +0.016] | -0.009 [-0.034, +0.013] | +0.012 [-0.014, +0.043] |
| sac | site profile (M5) | dE_H | metal-out | +0.12 to +0.14 | +0.040 [-0.051, +0.138] | +0.000 [+0.000, +0.000] | -0.040 [-0.138, +0.051] |
| sac | site profile (M5) | dE_O | metal-out | -0.32 to -0.28 | -0.107 [-0.183, -0.046] | +0.000 [+0.000, +0.000] | +0.107 [+0.046, +0.183] |
| sac | site profile (M5) | dE_OH | metal-out | -0.52 to -0.47 | -0.084 [-0.172, -0.017] | -0.002 [-0.007, +0.001] | +0.082 [+0.016, +0.169] |
| sac | site profile (M5) | dE_OOH | metal-out | -0.54 to -0.50 | -0.063 [-0.146, +0.008] | -0.000 [-0.017, +0.014] | +0.063 [-0.009, +0.145] |
| sac | site profile (M5) | dE_H | motif-out | +0.12 to +0.14 | -0.128 [-0.321, +0.028] | -0.162 [-0.349, -0.010] | -0.033 [-0.067, -0.005] |
| sac | site profile (M5) | dE_O | motif-out | -0.32 to -0.28 | -0.022 [-0.060, +0.015] | -0.004 [-0.013, +0.004] | +0.018 [-0.017, +0.056] |
| sac | site profile (M5) | dE_OH | motif-out | -0.52 to -0.47 | -0.061 [-0.128, -0.005] | +0.000 [+0.000, +0.000] | +0.061 [+0.005, +0.128] |
| sac | site profile (M5) | dE_OOH | motif-out | -0.54 to -0.50 | -0.077 [-0.144, -0.015] | -0.046 [-0.080, -0.017] | +0.031 [-0.023, +0.091] |
| hops | counts about the midpoint | barrier | - | +0.19 to +0.19 | +0.017 [-0.030, +0.055] | -0.010 [-0.051, +0.026] | -0.026 [-0.046, -0.008] |
| hops | the two end sites (M5) | barrier | - | +0.08 to +0.08 | -0.008 [-0.036, +0.013] | -0.003 [-0.021, +0.013] | +0.005 [-0.011, +0.026] |
| hops | the hop environment (BT7) | barrier | - | +0.60 to +0.60 | +0.144 [+0.096, +0.198] | +0.144 [+0.096, +0.198] | +0.000 [+0.000, +0.000] |
| molecules | whole-molecule autocorrelation | log K | - | +0.11 to +0.12 | -0.043 [-0.073, -0.015] | +0.000 [+0.000, +0.000] | +0.043 [+0.015, +0.073] |

## The two ways to decide

A case is decided where the interval of kept minus divided excludes zero: 6 of 17 cases. The one-number rule keeps the length where the largest absolute correlation over the settings is at least 0.5. It names the better arm in 3 of the 6 decided cases. The choice inside the training part is worse than the better fixed arm, beyond its interval, in 1 of them.

| Series | Description | Target | Design | Better fixed arm | The rule says | Rule right | Chosen inside the training part, against the better arm |
|---|---|---|---|---|---|---|---|
| sac | site profile (M5) | dE_O | metal-out | the length divided out | the length divided out | yes | +0.000 [+0.000, +0.000] |
| sac | site profile (M5) | dE_OH | metal-out | the length divided out | the length kept | no | -0.002 [-0.007, +0.001] |
| sac | site profile (M5) | dE_OH | motif-out | the length divided out | the length kept | no | +0.000 [+0.000, +0.000] |
| sac | site profile (M5) | dE_OOH | motif-out | the length divided out | the length kept | no | -0.046 [-0.080, -0.017] |
| hops | the hop environment (BT7) | barrier | - | the length kept | the length kept | yes | +0.000 [+0.000, +0.000] |
| molecules | whole-molecule autocorrelation | log K | - | the length divided out | the length divided out | yes | +0.000 [+0.000, +0.000] |

## What each way to decide loses

The loss is the q2 of the better of the two fixed arms (known only afterwards) minus the q2 the way to decide reaches, case by case. The lithium series is left out.

| Group of cases | Way to decide | Cases | Mean loss in q2 | Largest loss | Cases that lose more than 0.02 |
|---|---|---:|---:|---:|---:|
| all cases | always divide (the default) | 16 | 0.0137 | 0.144 | 2 |
| all cases | always keep | 16 | 0.0388 | 0.128 | 9 |
| all cases | the rule at a correlation of 0.5 | 16 | 0.0243 | 0.084 | 6 |
| all cases | chosen inside the training part | 16 | 0.0195 | 0.162 | 5 |
| sac (139 catalysts) | always divide (the default) | 12 | 0.0049 | 0.040 | 1 |
| sac (139 catalysts) | always keep | 12 | 0.0475 | 0.128 | 8 |
| sac (139 catalysts) | the rule at a correlation of 0.5 | 12 | 0.0310 | 0.084 | 6 |
| sac (139 catalysts) | chosen inside the training part | 12 | 0.0236 | 0.162 | 4 |
| hops and molecules (1,162 to 1,801 samples) | always divide (the default) | 4 | 0.0401 | 0.144 | 1 |
| hops and molecules (1,162 to 1,801 samples) | always keep | 4 | 0.0128 | 0.043 | 1 |
| hops and molecules (1,162 to 1,801 samples) | the rule at a correlation of 0.5 | 4 | 0.0041 | 0.017 | 0 |
| hops and molecules (1,162 to 1,801 samples) | chosen inside the training part | 4 | 0.0074 | 0.026 | 1 |

## The ridge at the edges of the grid

Outer folds whose chosen ridge is the lowest (1e-8) or the highest (100) of the grid.

| Series | Description | Target | Design | Divided out: low / high | Kept: low / high | Chosen: low / high | Folds |
|---|---|---|---|---|---|---|---:|
| lithium | site profile (M5) | site energy | - | 1 / 0 | 1 / 0 | 1 / 0 | 3 |
| sac | site profile (M5) | dE_H | random | 0 / 0 | 0 / 0 | 0 / 0 | 10 |
| sac | site profile (M5) | dE_O | random | 1 / 0 | 0 / 0 | 1 / 0 | 10 |
| sac | site profile (M5) | dE_OH | random | 1 / 0 | 0 / 0 | 1 / 0 | 10 |
| sac | site profile (M5) | dE_OOH | random | 0 / 0 | 0 / 0 | 0 / 0 | 10 |
| sac | site profile (M5) | dE_H | metal-out | 0 / 0 | 0 / 1 | 0 / 0 | 27 |
| sac | site profile (M5) | dE_O | metal-out | 0 / 0 | 0 / 0 | 0 / 0 | 27 |
| sac | site profile (M5) | dE_OH | metal-out | 0 / 0 | 1 / 0 | 0 / 0 | 27 |
| sac | site profile (M5) | dE_OOH | metal-out | 0 / 0 | 0 / 0 | 0 / 0 | 26 |
| sac | site profile (M5) | dE_H | motif-out | 0 / 0 | 0 / 0 | 0 / 0 | 5 |
| sac | site profile (M5) | dE_O | motif-out | 0 / 0 | 0 / 0 | 0 / 0 | 5 |
| sac | site profile (M5) | dE_OH | motif-out | 1 / 0 | 1 / 0 | 1 / 0 | 5 |
| sac | site profile (M5) | dE_OOH | motif-out | 0 / 0 | 0 / 0 | 0 / 0 | 5 |
| hops | counts about the midpoint | barrier | - | 0 / 0 | 0 / 0 | 0 / 0 | 10 |
| hops | the two end sites (M5) | barrier | - | 0 / 0 | 0 / 0 | 0 / 0 | 10 |
| hops | the hop environment (BT7) | barrier | - | 0 / 0 | 0 / 0 | 0 / 0 | 10 |
| molecules | whole-molecule autocorrelation | log K | - | 0 / 0 | 0 / 0 | 0 / 0 | 10 |
