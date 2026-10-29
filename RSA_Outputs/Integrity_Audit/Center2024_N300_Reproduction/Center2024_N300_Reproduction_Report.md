# Independent reproduction of Center et al. (2024) real-world N300

## Locked analysis definition

- Participants: S6--S39 (N = 34), including S19.
- ROI: LMFr + RMFr (validated at ERP channels 11 and 12).
- Requested window: 250--400 ms; sampled ERP points actually used: 252--400 ms (38 points at 250 Hz).
- Bin mapping: GA 1:360; GD 361:720; BA 721:1080; BD 1081:1440. Rejected bins were omitted, never zero-filled.

## Reproduction results

| Test | This run | Published full-sample reference | Difference / assessment |
|---|---|---|---|
| Attended good--bad | M=0.648 uV; t(33)=4.336; p(one-sided)=0.000064; dz=0.744 | t(33)=4.71; dz=.81; BF=1040 | dt=-0.374; ddz=-0.066 |
| Distracted good--bad | M=0.569 uV; t(33)=2.262; p(one-sided)=0.015192; dz=0.388 | t(33)=2.20; dz=.38; BF=2.35 | dt=0.062; ddz=0.008 |
| Attention difference | M=0.080 uV; t(33)=0.271; p(two-sided)=0.787998; dz=0.046 | t(33)=1.10; dz=.19; BF=.24 | dt=-0.829; ddz=-0.144 |
| TOST, dz bounds +/- 0.3 | p_lower=0.025760; p_upper=0.074421; p_TOST=0.074421; inconclusive for equivalence within +/- dz 0.3 | Paper specified SESOI dz=.3; no numerical TOST result reported in the main text | Exact implementation reported here |

## Condition means

- Good-attended: M = -5.894 uV, SE = 0.372 uV, median accepted bins = 179.0.
- Bad-attended: M = -6.542 uV, SE = 0.412 uV, median accepted bins = 180.0.
- Good-distracted: M = -6.198 uV, SE = 0.327 uV, median accepted bins = 179.5.
- Bad-distracted: M = -6.767 uV, SE = 0.315 uV, median accepted bins = 179.0.

Published means (uV): GA -5.89, BA -6.56, GD -6.40, BD -6.82.

## Interpretation safeguards

This script uses the current stimulus-specific ERPsets, not the original OSF participant-amplitude file. Any numerical mismatch therefore localizes to preprocessing/epoch rejection, ERP averaging, or the present ERPset provenance; it is not corrected by changing the original N300 specification. Bayes factors are quoted from the publication for comparison but are not recomputed here because the original R BayesFactor settings/data file are not available in this repository.
