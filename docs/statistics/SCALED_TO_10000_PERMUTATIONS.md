# SCALED TO 10,000 PERMUTATIONS - Publication Mode

**Date:** November 9, 2025
**Changes:** Scaled from 1000 to 10,000 permutations for final publication

---

## CHANGES MADE

### 1. NUM_PERMUTATIONS: 1000 → 10000
- **Line 28:** Changed from 1000 (testing) to 10,000 (publication)
- **P-value resolution:** 0.001 → 0.0001
- **Publication standard:** Yes (10,000 is field standard)

### 2. Progress Reporting: Every 100 → Every 1000
- **Line 484:** Changed `mod(perm, 100)` to `mod(perm, 1000)`
- **Reason:** Reduce console spam (100 updates → 10 updates)
- **Still informative:** 10% intervals (0%, 10%, 20%, ..., 100%)

### 3. Updated Status Messages
- **Line 34:** "TESTING MODE" → "*** PUBLICATION MODE ***"
- **Line 35:** Added runtime estimate: "~2-2.5 hours"
- **Line 424:** Updated message to indicate publication mode

---

## EXPECTED RUNTIME

### Breakdown:
1. **RSA Computation:** ~0 minutes (cached!) ✅
2. **Observed t-statistics:** ~5 seconds (vectorized) ✅
3. **10,000 Permutations:** ~120-150 minutes
   - Each permutation: ~0.7-0.9 seconds
   - Optimized: Vectorized t-stats, parallel-ready
4. **Cluster identification:** ~1 minute
5. **Visualization:** ~30 seconds

**Total:** ~2-2.5 hours (with RSA cache)

---

## WHAT TO EXPECT

### During Execution:

```
=================================================================
CLUSTER-BASED PERMUTATION TEST CONFIGURATION
=================================================================
Number of permutations: 10000 *** PUBLICATION MODE ***
Expected runtime: ~2-2.5 hours (RSA cached, optimized permutations)
...
=================================================================

========================================
LOADING CACHED RSA VALUES
========================================
Found cached file: RSA_timecourse_data_cache.mat
Loaded RSA data: 34 participants × 49 layers × 4 conditions × 175 timepoints
...

>>> Processing condition: good_attended
  Step 1/5: Computing observed t-statistics...
  Step 2/5: Identifying observed clusters (p < 0.050)...
  Found 1 clusters in observed data
  Largest cluster: 12847.23 t-sum, 1234 pixels
  Step 3/5: Running 10000 permutations (PUBLICATION MODE - estimated ~2-2.5 hours)...
    Completed 1000/10000 permutations (10.0%)
    Completed 2000/10000 permutations (20.0%)
    Completed 3000/10000 permutations (30.0%)
    ...
    Completed 10000/10000 permutations (100.0%)
  Permutation complete in 125.3 minutes (2.1 hours)
  Step 4/5: Calculating cluster p-values...
  Step 5/5: Saving results...
  Significant clusters (p < 0.050): 1/1

>>> Processing condition: good_distracted
...
```

---

## P-VALUE PRECISION

### 1000 Permutations (Old):
- **Smallest p-value:** 0.001 (1/1000)
- **Resolution:** 0.001
- **Reported as:** p=0.0000 actually means p<0.001

### 10,000 Permutations (New):
- **Smallest p-value:** 0.0001 (1/10000)
- **Resolution:** 0.0001
- **More accurate:** p=0.0003 vs p<0.001

**Example improvement:**
```
Old (1000 perm):  Cluster 1: p=0.000 (means p<0.001)
New (10000 perm): Cluster 1: p=0.0000 (means p<0.0001)
                  or         p=0.0003 (actual count/10000)
```

---

## EXPECTED RESULTS CHANGES

### P-values will be more precise:

**Before (1000 permutations):**
```
Good Attended:    Cluster 1: p=0.0000 (0/1000)
Good Distracted:  Cluster 1: p=0.0000 (0/1000)
                  Cluster 2: p=0.0110 (11/1000)
                  Cluster 3: p=0.0100 (10/1000)
Bad Attended:     Cluster 1: p=0.0030 (3/1000)
                  Cluster 2: p=0.0200 (20/1000)
Bad Distracted:   Cluster 1: p=0.0000 (0/1000)
                  Cluster 2: p=0.0300 (30/1000)
```

**After (10,000 permutations) - Expected:**
```
Good Attended:    Cluster 1: p=0.0000 (0/10000) or p=0.0001-0.0003
Good Distracted:  Cluster 1: p=0.0000 (0/10000) or p=0.0001-0.0002
                  Cluster 2: p=0.0105 (~105/10000)
                  Cluster 3: p=0.0098 (~98/10000)
Bad Attended:     Cluster 1: p=0.0028 (~28/10000)
                  Cluster 2: p=0.0195 (~195/10000)
Bad Distracted:   Cluster 1: p=0.0000 (0/10000) or p=0.0001-0.0002
                  Cluster 2: p=0.0305 (~305/10000)
```

**Key changes:**
- ✅ More precise p-values (4 decimal places)
- ✅ Some clusters may cross p=0.05 threshold (e.g., 0.0049 → 0.0051)
- ✅ Generally expect same clusters remain significant
- ✅ Better for reporting in manuscript

---

## MANUSCRIPT REPORTING

### Old (1000 permutations):
> "Cluster-based permutation testing (1,000 permutations) revealed..."

❌ Reviewers may ask: "Why only 1000? Standard is 10,000."

### New (10,000 permutations):
> "Cluster-based permutation testing (10,000 permutations) revealed..."

✅ Standard in field, no questions asked.

### Reporting p-values:

**Exact p-values:**
> "...a significant cluster (p=0.0105, permutation test)..."

**Very small p-values:**
> "...a highly significant cluster (p<0.001, permutation test)..."

**Or be precise:**
> "...a highly significant cluster (p=0.0002, permutation test)..."

---

## FILES THAT WILL BE UPDATED

**All saved in:** `RSA_Results/ResNet50-Timecourse-ClusterPermutation/`

1. `cluster_permutation_results.mat` - MATLAB results file
2. `cluster_permutation_summary.txt` - Text summary
3. `cluster_permutation_good_attended.png` - Individual figures (×4)
4. `cluster_permutation_combined_all_conditions.png` - Combined figure
5. `.fig` files for editing

**Note:** Old 1000-permutation results will be OVERWRITTEN!

**Recommendation:** Backup current results if you want to keep them:
```matlab
% Before running:
copyfile('RSA_Results/ResNet50-Timecourse-ClusterPermutation', ...
         'RSA_Results/ResNet50-Timecourse-ClusterPermutation-1000perm-backup')
```

---

## CHECKLIST BEFORE RUNNING

✅ **RSA cache exists:** `RSA_timecourse_data_cache.mat` (saves 30-40 min)
✅ **Disk space:** ~500 MB free for results
✅ **Time available:** 2-3 hours uninterrupted
✅ **Parallel pool:** Will start automatically if available
✅ **Backup old results:** Optional, if you want to keep 1000-perm version

---

## HOW TO RUN

```matlab
% In MATLAB:
>> Timecourse_RSA_ResNet50_ClusterPermutation

% Then wait ~2-2.5 hours
% Monitor progress:
%   - Updates every 1000 permutations (10% intervals)
%   - 4 conditions total
%   - Total: ~2-2.5 hours
```

---

## VALIDATION

After completion, verify:

1. **Check p-values are more precise:**
   - Open: `cluster_permutation_summary.txt`
   - Look for 4-decimal precision (e.g., p=0.0105 not p=0.0110)

2. **Check null distribution size:**
   - Load: `cluster_permutation_results.mat`
   - Check: `length(cluster_results.good_attended.null_distribution) == 10000`

3. **Compare with 1000-perm results:**
   - Expect same clusters remain significant
   - P-values slightly different but similar
   - No major changes to interpretation

---

## READY TO GO! 🚀

**Status:** Script configured for 10,000 permutations (publication mode)
**Estimated time:** ~2-2.5 hours
**Output:** Publication-quality results with p-value resolution of 0.0001

**To start:**
```matlab
>> Timecourse_RSA_ResNet50_ClusterPermutation
```

**Good luck!** ☕☕☕ (Time for coffee/lunch while it runs!)
