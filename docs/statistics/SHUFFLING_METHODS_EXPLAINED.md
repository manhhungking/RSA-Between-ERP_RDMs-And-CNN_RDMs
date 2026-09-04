# Cluster-Based Permutation Testing: Shuffling Methods Explained

## 📚 **What is Permutation Testing?**

**Goal:** Test if observed effect is greater than expected by chance

**Method:**
1. Calculate observed statistic (e.g., t-value, cluster mass)
2. Create null distribution by **shuffling data many times** (10,000 iterations)
3. Compare observed statistic to null distribution
4. P-value = proportion of null values ≥ observed value

---

## 🔀 **Three Main Shuffling Methods for RSA**

### **Method 1: SIGN-FLIP (Used in Our Code)** ⭐ RECOMMENDED

#### **How it works:**
```matlab
% For each participant, randomly multiply RSA values by +1 or -1
sign_flips = (rand(num_participants, 1) > 0.5) * 2 - 1;  % Random +1 or -1
shuffled_data = rsa_data .* sign_flips;
```

#### **Example:**
```
Original RSA values for 5 participants:
  [0.008, 0.012, -0.003, 0.015, 0.007]

Permutation 1: sign_flips = [+1, -1, +1, -1, +1]
  Shuffled: [0.008, -0.012, -0.003, -0.015, 0.007]

Permutation 2: sign_flips = [-1, +1, -1, +1, +1]
  Shuffled: [-0.008, 0.012, 0.003, 0.015, 0.007]
```

#### **Why this works:**
- **Null hypothesis:** Mean RSA across participants = 0
- **Under H0:** Positive and negative deviations equally likely
- **Sign-flip:** Preserves within-participant variability but breaks consistent positive relationship
- **Result:** If observed mean is significantly > 0, it's unlikely to occur by random sign flips

#### **Advantages:**
✅ Appropriate for **one-sample tests** (RSA > 0)
✅ Preserves within-participant structure
✅ Standard method in EEG/MEG literature (Maris & Oostenveld 2007)
✅ Simple to implement and understand

#### **When to use:**
- Testing if RSA correlation is significantly > 0
- One-sample t-tests
- No condition comparison

---

### **Method 2: CONDITION PERMUTATION**

#### **How it works:**
```matlab
% Randomly swap labels between conditions (e.g., attended ↔ distracted)
for participant = 1:num_participants
    if rand > 0.5
        % Swap conditions
        temp = rsa_attended(participant);
        rsa_attended(participant) = rsa_distracted(participant);
        rsa_distracted(participant) = temp;
    end
end
```

#### **Example:**
```
Participant 1:
  attended = 0.015, distracted = 0.008

Permutation 1: swap
  attended = 0.008, distracted = 0.015

Permutation 2: don't swap
  attended = 0.015, distracted = 0.008
```

#### **Why this works:**
- **Null hypothesis:** No difference between attended and distracted
- **Under H0:** Labels are arbitrary - swapping doesn't matter
- **Condition swap:** Creates null distribution of differences under H0
- **Result:** If observed difference is large, unlikely to occur by random swapping

#### **When to use:**
- Comparing two conditions (attended vs distracted)
- Two-sample t-tests
- Interaction effects

---

### **Method 3: PARTICIPANT PERMUTATION**

#### **How it works:**
```matlab
% Randomly shuffle participant IDs
shuffled_indices = randperm(num_participants);
shuffled_data = rsa_data(shuffled_indices, :, :);
```

#### **Example:**
```
Original order:
  Participant 1 → Layer 25 → RSA = 0.015
  Participant 2 → Layer 25 → RSA = 0.012
  Participant 3 → Layer 25 → RSA = 0.008

Permutation: shuffle IDs [3, 1, 2]
  Participant 3 → Layer 25 → RSA = 0.008
  Participant 1 → Layer 25 → RSA = 0.015
  Participant 2 → Layer 25 → RSA = 0.012
```

#### **Why this works:**
- **Null hypothesis:** No consistent layer-specific effect across participants
- **Under H0:** Participant-layer pairings are arbitrary
- **Shuffling IDs:** Breaks participant-specific patterns
- **Result:** If consistent effect across participants, unlikely by random shuffling

#### **When to use:**
- Testing for consistent effects across participants
- Between-subjects designs
- Less common in within-subjects RSA

---

## 🎯 **Which Method for Our RSA Analysis?**

### **Our Research Question:**
"Is CNN-EEG similarity significantly greater than zero?"

### **Our Design:**
- **One-sample test:** RSA correlation > 0?
- **Within-subjects:** Each participant has RSA value for each layer/time
- **No condition comparison** (testing each condition separately)

### **ANSWER: Use SIGN-FLIP** ✅

**Why:**
1. Testing against zero (not comparing conditions)
2. One-sample t-test: H0: μ = 0, H1: μ > 0
3. Standard approach in RSA literature
4. Preserves participant variability

---

## 📊 **Step-by-Step: What Happens in Permutation Test**

### **Observed Data:**
```
34 participants × 49 layers × 175 timepoints = RSA values

Example at layer 25, time 200ms:
Participant 1: 0.015
Participant 2: 0.012
Participant 3: -0.003
...
Participant 34: 0.008

Observed t-statistic: t = 3.45 (p = 0.001)
```

### **Permutation 1:**
```
Sign flips: [+1, -1, +1, ..., -1]

Shuffled values:
Participant 1: +0.015 (kept)
Participant 2: -0.012 (flipped)
Participant 3: -0.003 (kept)
...
Participant 34: -0.008 (flipped)

Shuffled t-statistic: t = 0.85
```

### **Permutation 2:**
```
Sign flips: [-1, +1, -1, ..., +1]

Shuffled values:
Participant 1: -0.015 (flipped)
Participant 2: +0.012 (kept)
Participant 3: +0.003 (flipped)
...
Participant 34: +0.008 (kept)

Shuffled t-statistic: t = -1.23
```

### **After 10,000 permutations:**
```
Null distribution of t-statistics:
  [-2.5, -1.8, -1.2, 0.3, 0.7, 1.1, 1.5, 2.1, ...]

Observed t = 3.45

P-value = # of null t-values ≥ 3.45 / 10,000
        = 12 / 10,000
        = 0.0012

→ Significant!
```

---

## 🔬 **Cluster-Based Extension**

### **Why Cluster-Based?**

**Problem:** We have 49 layers × 175 timepoints = **8,575 pixels**
- Multiple comparisons problem!
- FDR correction very conservative

**Solution:** Test **clusters** instead of individual pixels
- Account for spatial-temporal contiguity
- More powerful for extended effects

### **Cluster Statistic:**
```
Instead of testing each pixel:
  "Is layer 25, time 200ms significant?"

Test entire clusters:
  "Is this contiguous region (layers 20-30, time 150-250ms) significant?"

Cluster mass = sum of all t-values in cluster
```

### **Permutation for Clusters:**
```matlab
% For each permutation:
1. Sign-flip participant data
2. Calculate t-statistics at all pixels
3. Threshold at p < 0.05 (uncorrected)
4. Find clusters
5. Record MAXIMUM cluster mass

% After 10,000 permutations:
6. Compare observed clusters to null distribution of max masses
7. Cluster p-value = proportion of null max ≥ observed cluster mass
```

---

## 📈 **Advantages of Cluster Permutation**

### **vs FDR:**
✅ Accounts for spatial-temporal structure
✅ More powerful for extended effects
✅ Controls family-wise error at cluster level
✅ No assumptions about independence

### **Trade-offs:**
❌ Computationally expensive (~2-4 hours)
❌ Can miss small focal effects
❌ Threshold-dependent (initial p < 0.05 choice)
❌ More complex to implement

---

## 🎓 **References**

**Maris, E., & Oostenveld, R. (2007).** Nonparametric statistical testing of EEG- and MEG-data. *Journal of Neuroscience Methods*, 164(1), 177-190.

**Nichols, T. E., & Holmes, A. P. (2002).** Nonparametric permutation tests for functional neuroimaging: a primer with examples. *Human Brain Mapping*, 15(1), 1-25.

**Kriegeskorte, N., Mur, M., & Bandettini, P. A. (2008).** Representational similarity analysis-connecting the branches of systems neuroscience. *Frontiers in Systems Neuroscience*, 2, 4.

---

## 💡 **Summary for Supervisor**

**Question:** "How do you shuffle the data?"

**Answer:**

"We use **random sign-flipping** (Maris & Oostenveld 2007), the standard approach for cluster-based permutation testing in EEG/MEG:

1. **For each permutation:** Randomly multiply each participant's RSA values by +1 or -1
2. **Under null hypothesis** (mean RSA = 0), positive and negative deviations are equally likely
3. **Sign-flipping** preserves within-participant structure while breaking the consistent positive relationship across participants
4. **After 10,000 permutations:** We get a null distribution of cluster masses
5. **Cluster p-value:** Proportion of null max cluster mass ≥ observed cluster mass

This controls family-wise error rate at the cluster level, accounting for the spatial-temporal structure in our time-course RSA data."

---

## ⚡ **Quick Implementation Checklist**

To run cluster permutation test:

- [x] Load RSA data (34 participants × 49 layers × 4 conditions × 175 timepoints)
- [x] Choose number of permutations (10,000 standard)
- [x] Set initial threshold (p < 0.05 uncorrected)
- [x] Enable parallel computing (speedup ~8-16x)
- [x] Run permutation loop with sign-flipping
- [x] Calculate cluster-level p-values
- [x] Visualize significant clusters
- [x] Compare with FDR results

**Estimated runtime:** 2-4 hours with parallel computing on modern CPU

**Output:** Cluster-level significance (p < 0.05), accounting for multiple comparisons across entire time-layer space
