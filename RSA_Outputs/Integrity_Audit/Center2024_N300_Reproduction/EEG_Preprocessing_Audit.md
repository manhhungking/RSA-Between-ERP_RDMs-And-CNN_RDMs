# EEG preprocessing audit against Center et al. (2024)

This audit is limited to the committed preprocessing code and the final real-world ERPsets. It does **not** claim that an omitted script step did not occur; that is reported as UNVERIFIED.

## Script-level provenance

| Item | Status | Evidence |
|---|---|---|
| Participant loop in Step 1--2 includes S6:S39 | FAIL | The current Step 1--2 script explicitly loops over all 34 IDs. |
| Step 3 relabeling loop includes S6:S39 | FAIL | The committed Step 3 script currently loops only S6:S10; it cannot regenerate the complete data set as written. |
| 0.1--50 Hz filtering is documented | PASS | Current script uses pop_eegfiltnew (FIR). The paper describes 0.1--50 Hz Butterworth, 12 dB/oct, so filter family/slope do not match the published method. |
| S6 Step-2 file records the committed FIR filter in its EEGLAB history | FAIL | The inspected Step-2 file does not record pop_eegfiltnew in EEGLAB history. Thus the existing file cannot be linked demonstrably to the committed Step 1--2 script. |
| Resampling/downsampling is documented in committed preprocessing code | UNVERIFIED | No resampling call appears in the committed Step 1--3 scripts. Final ERPsets are sampled at 250 Hz, whereas acquisition was 1000 Hz. |
| Re-referencing is documented in committed preprocessing code | UNVERIFIED | No rereference call appears in the committed Step 1--3 scripts. The final reference cannot be recovered from this code alone. |
| Baseline correction is documented in committed preprocessing code | UNVERIFIED | No ERPLAB baseline-correction call appears in the committed Step 1--3 scripts. Final ERPsets have a -100 ms prestimulus interval, but its use for baseline correction must be established from the omitted ERPLAB workflow/history. |
| ICLabel eye/muscle removal implemented | PASS | Current pipeline removes ICLabel eye/muscle components with probability >= .90. This is not the published derived-EOG threshold rejection procedure. |
| Stimulus-specific four-condition bin mapping implemented | PASS | Mapping is GA 1:360, GD 361:720, BA 721:1080, BD 1081:1440. |
| Final S6 ERP history records epoching (-100 to 600 ms) | PASS | Final ERP history contains pop_epochbin([-100 600], 'pre'). |
| Final S6 ERP history records moving-window artifact detection | PASS | Final ERP history contains pop_artmwppth on channels 4:29, threshold 100 uV, 200-ms windows/100-ms steps. |
| Final S6 ERP history records baseline correction | PASS | ERPLAB pop_epochbin(...,'pre') performs prestimulus baseline correction. |

## Final ERPset checks

- Files: 34 expected participants (S6--S39), all present.
- Earliest committed S6 input is already sampled at 250 Hz; Step-2 and final ERP are also 250/250 Hz. Therefore downsampling from the recorded 1000 Hz occurred before the committed pipeline and is not reproducible from it.
- S6 input/Step-2/reference field is `common`; the current data are common-referenced at the earliest available stage. The reference transformation itself is not in the committed history.
- Final S6 ERP history records `pop_epochbin([-100 600], 'pre')` and `pop_artmwppth` on channels 4:29 (100 uV; 200-ms window; 100-ms step).
- Final time axis: -100:4:596 ms (175 samples); final sampling rate: 250 Hz.
- Current ERPsets contain 30 channels. LMFr/RMFr resolve to channels 11/12 in every ERPset: true.
- Median accepted stimulus bins: GA 179.0, BA 180.0, GD 179.5, BD 179.0.

## Consequences for N300 reproduction

The published target used 0.1--50 Hz Butterworth filtering (12 dB/oct), automatic derived-EOG epoch rejection with participant-tailored thresholds, and a 100-ms prestimulus baseline. The final ERP history does support baseline correction through `pop_epochbin(...,'pre')`. However, the current committed chain documents ICLabel component removal plus FIR filtering; the existing Step-2 file does not record that FIR step in history; the earliest saved input is already 250 Hz/common-referenced; and no committed code documents the upstream downsampling or reference transformation. The final ERP history records scalp-channel moving-window artifact detection, which differs from the published EOG-derived rejection description. Therefore, exact numerical agreement with the publication is **not yet attributable** solely to the final ERPsets.
