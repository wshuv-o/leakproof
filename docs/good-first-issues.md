# Good first issues

Small, well-scoped tasks for new contributors. Each should come with a planted-leak test and a
clean-split test.

1. **pandas convenience:** let `audit(df, target="y", groups="subject")` take column names from a
   DataFrame instead of arrays (keep pandas optional).
2. **Hyperparameter-search check:** detect `GridSearchCV` / `RandomizedSearchCV` objects whose
   `cv` splitter leaks groups (inspect `search.cv` and run the group-overlap check on it).
3. **MNE `Epochs` adapter:** `leakproof.from_mne(epochs, subject=...)` that builds `X`, `y`,
   `times` (from `epochs.events` and `tmin/tmax`) and `recordings` automatically.
4. **Oversampling before split:** detect SMOTE-style synthetic rows (points lying on segments
   between two training points of the same class) that appear in a test fold.
5. **HTML report:** `report.to_html()` with a small table and the evidence numbers, for
   notebooks and CI artifacts.
6. **Session-wise demo:** extend `examples/eeg_bnci2014_001.py` with the evaluation ("E")
   sessions and a cross-session protocol (train on T, test on E) next to the existing three.
